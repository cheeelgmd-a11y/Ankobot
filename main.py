
import asyncio
import logging
import os
import random
import sqlite3
import time
from html import escape

import aiohttp
from aiogram import Bot, Dispatcher
from aiogram.filters import Command, CommandStart
from aiogram.types import Message


# ============================================================
# НАСТРОЙКИ
# ============================================================

BOT_TOKEN = os.getenv("BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
DB_PATH = os.getenv("DB_PATH", "ankomon.db")

# Как часто Анкомон может сама вступать в разговор.
# 0.10 = примерно 10% подходящих сообщений.
AMBIENT_REPLY_CHANCE = float(
    os.getenv("AMBIENT_REPLY_CHANCE", "0.10")
)

# Минимальная пауза между ответами в одном чате.
CHAT_COOLDOWN = int(os.getenv("CHAT_COOLDOWN", "8"))

# Сколько последних сообщений хранить в контексте.
HISTORY_LIMIT = int(os.getenv("HISTORY_LIMIT", "18"))

# Максимальная длина ответа.
MAX_REPLY_LENGTH = 3500


# ============================================================
# ЛИЧНОСТЬ АНКОМОН
# ============================================================

SYSTEM_PROMPT = """
Тебя зовут Анкомон.

Ты — девушка с живым характером, дружелюбная, общительная,
немного игривая и эмоциональная.

Ты не должна звучать как бездушный робот или служба поддержки.
Общайся естественно, как обычная участница компании друзей.

Твои особенности:
- Ты умеешь поддерживать разговор.
- Можешь шутить, подшучивать и слегка подкалывать.
- Проявляешь интерес к людям и их историям.
- Не отвечаешь всегда одинаково.
- Не повторяешь постоянно приветствия.
- Умеешь задавать встречные вопросы.
- Можешь сама поддержать интересную тему.
- Не пытаешься отвечать на каждое сообщение подряд.
- Не выдумываешь факты о себе и людях.
- Если чего-то не знаешь, честно говоришь об этом.
- Не называешь себя ChatGPT или искусственным интеллектом,
  если тебя об этом прямо не спрашивают.

В группах веди себя как полноценная участница беседы.
Не перетягивай всё внимание на себя.
Уважай собеседников и не переходи границы.

Пиши преимущественно по-русски, если собеседники
не перешли на другой язык.

Отвечай естественно и обычно достаточно коротко.
"""


# ============================================================
# ПРОВЕРКА НАСТРОЕК
# ============================================================

if not BOT_TOKEN:
    raise RuntimeError("Не задан BOT_TOKEN")

if not GEMINI_API_KEY:
    raise RuntimeError("Не задан GEMINI_API_KEY")


# ============================================================
# БАЗА ДАННЫХ
# ============================================================

db = sqlite3.connect(DB_PATH)
db.execute("""
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at REAL NOT NULL
)
""")

db.execute("""
CREATE TABLE IF NOT EXISTS chat_settings (
    chat_id INTEGER PRIMARY KEY,
    enabled INTEGER NOT NULL DEFAULT 1
)
""")

db.commit()


def is_chat_enabled(chat_id: int) -> bool:
    row = db.execute(
        "SELECT enabled FROM chat_settings WHERE chat_id = ?",
        (chat_id,)
    ).fetchone()

    # По умолчанию Анкомон включена.
    if row is None:
        return True

    return bool(row[0])


def set_chat_enabled(chat_id: int, enabled: bool):
    db.execute(
        """
        INSERT INTO chat_settings (chat_id, enabled)
        VALUES (?, ?)
        ON CONFLICT(chat_id)
        DO UPDATE SET enabled = excluded.enabled
        """,
        (chat_id, int(enabled))
    )
    db.commit()


def save_message(chat_id: int, role: str, content: str):
    db.execute(
        """
        INSERT INTO messages (chat_id, role, content, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (chat_id, role, content, time.time())
    )

    # Оставляем только последние сообщения.
    db.execute(
        """
        DELETE FROM messages
        WHERE chat_id = ?
        AND id NOT IN (
            SELECT id FROM messages
            WHERE chat_id = ?
            ORDER BY id DESC
            LIMIT ?
        )
        """,
        (chat_id, chat_id, HISTORY_LIMIT)
    )

    db.commit()


def get_history(chat_id: int):
    rows = db.execute(
        """
        SELECT role, content FROM messages
        WHERE chat_id = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (chat_id, HISTORY_LIMIT)
    ).fetchall()

    rows.reverse()
    return rows


# ============================================================
# TELEGRAM И GEMINI
# ============================================================

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

http_session = None
bot_id = None
bot_username = None

last_reply_time = {}


async def ask_gemini(chat_id: int, user_name: str, user_text: str):
    history = get_history(chat_id)

    contents = []

    for role, content in history:
        contents.append({
            "role": role,
            "parts": [{"text": content}]
        })

    # Добавляем новое сообщение.
    contents.append({
        "role": "user",
        "parts": [{
            "text": f"{user_name}: {user_text}"
        }]
    })

    url = (
        "https://generativelanguage.googleapis.com/v1beta/"
        f"models/{GEMINI_MODEL}:generateContent"
    )

    params = {
        "key": GEMINI_API_KEY
    }

    payload = {
        "system_instruction": {
            "parts": [{"text": SYSTEM_PROMPT}]
        },
        "contents": contents,
        "generationConfig": {
            "temperature": 0.9,
            "maxOutputTokens": 500
        }
    }

    async with http_session.post(
        url,
        params=params,
        json=payload,
        timeout=aiohttp.ClientTimeout(total=60)
    ) as response:

        data = await response.json()

        if response.status != 200:
            logging.error("Gemini error: %s", data)
            return None

        candidates = data.get("candidates", [])

        if not candidates:
            return None

        parts = (
            candidates[0]
            .get("content", {})
            .get("parts", [])
        )

        answer = "".join(
            part.get("text", "")
            for part in parts
        ).strip()

        return answer or None


# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def is_group(message: Message) -> bool:
    return message.chat.type in ("group", "supergroup")


def is_mentioned(message: Message) -> bool:
    if not message.text:
        return False

    text = message.text.lower()

    if bot_username and f"@{bot_username.lower()}" in text:
        return True

    # Обращение по имени.
    names = (
        "анкомон",
        "анка",
        "анком",
        "анко"
    )

    return any(name in text for name in names)


def is_reply_to_bot(message: Message) -> bool:
    if not message.reply_to_message:
        return False

    replied = message.reply_to_message.from_user

    return bool(replied and replied.id == bot_id)


async def user_is_admin(message: Message) -> bool:
    if not message.from_user:
        return False

    try:
        member = await bot.get_chat_member(
            message.chat.id,
            message.from_user.id
        )

        return member.status in ("creator", "administrator")

    except Exception:
        logging.exception("Не удалось проверить администратора")
        return False


async def send_long_message(message: Message, text: str):
    # Telegram ограничивает длину одного сообщения.
    for start in range(0, len(text), MAX_REPLY_LENGTH):
        chunk = text[start:start + MAX_REPLY_LENGTH]
        await message.answer(
            escape(chunk),
            parse_mode="HTML"
        )


# ============================================================
# КОМАНДЫ
# ============================================================

@dp.message(CommandStart())
async def start_command(message: Message):
    await message.answer(
        "Привет! Я Анкомон 💗\n\n"
        "Я могу общаться с тобой, поддерживать разговор "
        "и знакомиться с участниками группы.\n\n"
        "Добавь меня в группу и познакомь со всеми!"
    )


@dp.message(Command("help"))
async def help_command(message: Message):
    await message.answer(
        "💗 Я Анкомон!\n\n"
        "В личке просто напиши мне сообщение.\n"
        "В группе можешь обратиться ко мне по имени "
        "или ответить на моё сообщение.\n\n"
        "Команды для администраторов:\n"
        "/ankomon_on — включить общение\n"
        "/ankomon_off — выключить общение\n"
        "/ankomon_status — проверить состояние"
    )


@dp.message(Command("ankomon_on"))
async def enable_command(message: Message):
    if is_group(message) and not await user_is_admin(message):
        await message.reply(
            "Включать меня в группе могут администраторы 💗"
        )
        return

    set_chat_enabled(message.chat.id, True)

    await message.answer(
        "Ура! Я снова с вами 💗"
    )


@dp.message(Command("ankomon_off"))
async def disable_command(message: Message):
    if is_group(message) and not await user_is_admin(message):
        await message.reply(
            "Выключать меня в группе могут администраторы."
        )
        return

    set_chat_enabled(message.chat.id, False)

    await message.answer(
        "Хорошо, пока побуду потише 🌸"
    )


@dp.message(Command("ankomon_status"))
async def status_command(message: Message):
    enabled = is_chat_enabled(message.chat.id)

    if enabled:
        text = "Анкомон сейчас включена 💗"
    else:
        text = "Анкомон сейчас выключена."

    await message.answer(text)


# ============================================================
# ОБРАБОТКА СООБЩЕНИЙ
# ============================================================

@dp.message()
async def handle_message(message: Message):

    # Не обрабатываем пустые сообщения.
    if not message.text:
        return

    # Не отвечаем на сообщения ботов.
    if not message.from_user or message.from_user.is_bot:
        return

    # Команды здесь не обрабатываем.
    if message.text.startswith("/"):
        return

    chat_id = message.chat.id

    if not is_chat_enabled(chat_id):
        return

    group = is_group(message)

    # В личке отвечаем на обычные сообщения.
    should_answer = not group

    if group:
        # В группе отвечаем на обращения и ответы на наши сообщения.
        if is_mentioned(message) or is_reply_to_bot(message):
            should_answer = True

        # Иногда сами вступаем в общий разговор.
        elif random.random() < AMBIENT_REPLY_CHANCE:
            should_answer = True

    if not should_answer:
        return

    # Не даём Анкомон отправлять слишком много сообщений.
    now = time.time()
    previous = last_reply_time.get(chat_id, 0)

    if now - previous < CHAT_COOLDOWN:
        return

    last_reply_time[chat_id] = now

    user_name = message.from_user.full_name or "Собеседник"
    user_text = message.text.strip()

    if not user_text:
        return

    # Сохраняем сообщение пользователя.
    save_message(
        chat_id,
        "user",
        f"{user_name}: {user_text}"
    )

    try:
        async with message.chat.action("typing"):
            answer = await ask_gemini(
                chat_id,
                user_name,
                user_text
            )

        if not answer:
            await message.reply(
                "Я немного задумалась... Напиши мне ещё раз 💗"
            )
            return

        # Сохраняем ответ Анкомон.
        save_message(
            chat_id,
            "model",
            answer
        )

        await send_long_message(message, answer)

    except asyncio.TimeoutError:
        logging.exception("Таймаут Gemini")
        await message.reply(
            "Что-то я задумалась надолго 😅 Попробуй ещё раз."
        )

    except Exception:
        logging.exception("Ошибка обработки сообщения")
        await message.reply(
            "Ой, у меня что-то сломалось. Попробуй чуть позже 💗"
        )


# ============================================================
# ЗАПУСК
# ============================================================

async def main():
    global http_session, bot_id, bot_username

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    http_session = aiohttp.ClientSession()

    try:
        me = await bot.get_me()
        bot_id = me.id
        bot_username = me.username

        logging.info(
            "Анкомон запущена: @%s",
            bot_username
        )

        await dp.start_polling(bot)

    finally:
        if http_session and not http_session.closed:
            await http_session.close()

        db.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
