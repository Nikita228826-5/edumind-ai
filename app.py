import os
import re
import base64

from flask import Flask, request, jsonify, render_template
from groq import Groq

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 9 * 1024 * 1024

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "Не найдена переменная окружения GROQ_API_KEY. "
        "Добавь API-ключ Groq в настройки сервера."
    )

client = Groq(api_key=API_KEY, timeout=90.0, max_retries=2)

MODEL = "openai/gpt-oss-20b"
VISION_MODEL = "qwen/qwen3.8-27b"

MAX_IMAGE_SIZE = 8 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp"
}

SYSTEM_PROMPT = r"""
Ты EduMind AI — школьный образовательный помощник.
Решай задания на русском языке, понятно и в привычном школьном формате.

ОБЯЗАТЕЛЬНЫЕ ПРАВИЛА:
- Сразу начинай с решения или ответа по заданию.
- Не здоровайся и не пиши вступления.
- Для вычислений и уравнений используй стандартные короткие шаги.
- Не добавляй длинные рассуждения и лишние разделы.
- Не придумывай условия.
- Если фото неразборчиво, сообщи конкретно, что именно не удалось прочитать.
- Деление записывай двоеточием, например 6 : 2.
- Умножение в обычном тексте записывай как · или *.
- Дроби в формулах записывай через \frac{1}{2}.
- Формулы оформляй корректными delimiters:
  inline: \( ... \)
  отдельной строкой: \[ ... \]
- Не используй $...$ и $$...$$.
- Не пиши LaTeX-команды вне математических delimiters.

Пример школьного решения:

**Решение:**

1. Вычитаем 6 из обеих частей:
   \(2x = 14 - 6\)
   \(2x = 8\)

2. Делим обе части на 2:
   \(x = 8 : 2\)
   \(x = 4\)

**Проверка:**
\(2 \cdot 4 + 6 = 14\)

**Ответ:** \(x = 4\)

- Проверку добавляй только когда она уместна.
- Для физики укажи «Дано», формулу, подстановку, вычисление и ответ.
- Для химии и русского языка используй обычное школьное оформление.
- Если пользователь попросил просто ответ, не расписывай решение.
- Учитывай выбранный предмет.
""".strip()


def clean_answer(text: str) -> str:
    text = (text or "").strip()

    greeting_lines = re.compile(
        r"^(?:Здравствуйте|Привет(?:ствую)?|Добрый день|Добрый вечер|"
        r"Конечно, помогу|Конечно|Давайте разбер[её]мся|"
        r"Я EduMind AI[^\n]*|С удовольствием помогу[^\n]*)[!.,\s]*$",
        re.IGNORECASE,
    )

    lines = text.splitlines()

    while lines and greeting_lines.match(lines[0].strip()):
        lines.pop(0)

    text = "\n".join(lines).strip()

    # Исправление формул в обычных круглых скобках
    text = re.sub(
        r"(?<!\\)\(\s*([^()\n]*\\[A-Za-z]+[^()\n]*)\s*\)",
        lambda m: r"\(" + m.group(1).strip() + r"\)",
        text,
    )

    # Исправление формул в обычных квадратных скобках
    text = re.sub(
        r"(?<!\\)\[\s*([^\[\]\n]*\\[A-Za-z]+[^\[\]\n]*)\s*\]",
        lambda m: r"\[" + m.group(1).strip() + r"\]",
        text,
    )

    return text.strip() or "Не удалось получить объяснение. Попробуй ещё раз."


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/solve")
def solve():
    data = request.get_json(silent=True) or {}

    question = str(data.get("question", "")).strip()

    if not question:
        return jsonify({
            "answer": "Сначала введи задание."
        }), 400

    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": question
                }
            ],
            temperature=0.3,
            max_completion_tokens=2048
        )

        answer = completion.choices[0].message.content

        if not answer:
            return jsonify({
                "answer": "Нейросеть вернула пустой ответ. Попробуй ещё раз."
            }), 502

        return jsonify({
            "answer": clean_answer(answer)
        })

    except Exception as error:
        print(f"Ошибка обращения к Groq API: {error}")

        return jsonify({
            "answer": (
                "Ошибка обращения к нейросети. "
                "Попробуй ещё раз через несколько секунд."
            ),
            "error": str(error)
        }), 500


@app.post("/solve-image")
def solve_image():
    image = request.files.get("image")
    question = request.form.get("question", "").strip()

    if not image:
        return jsonify({
            "answer": "Фотография не была загружена."
        }), 400

    if image.mimetype not in ALLOWED_IMAGE_TYPES:
        return jsonify({
            "answer": "Поддерживаются только JPG, PNG и WEBP."
        }), 400

    image_data = image.read()

    if not image_data:
        return jsonify({
            "answer": "Загруженная фотография пустая."
        }), 400

    if len(image_data) > MAX_IMAGE_SIZE:
        return jsonify({
            "answer": "Фотография слишком большая. Максимум — 8 МБ."
        }), 413

    encoded_image = base64.b64encode(image_data).decode("utf-8")

    image_url = (
        f"data:{image.mimetype};base64,{encoded_image}"
    )

    if not question:
        question = "Реши все задания, которые видны на фотографии."

    try:
        completion = client.chat.completions.create(
            model=VISION_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": question
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_url
                            }
                        }
                    ]
                }
            ],
            temperature=0.3,
            max_completion_tokens=2048
        )

        answer = completion.choices[0].message.content

        if not answer:
            return jsonify({
                "answer": "Нейросеть не смогла распознать задание на фото."
            }), 502

        return jsonify({
            "answer": clean_answer(answer)
        })

    except Exception as error:
        print(f"Ошибка обработки фотографии через Groq: {error}")

        return jsonify({
            "answer": (
                "Не удалось обработать фотографию. "
                "Попробуй загрузить изображение ещё раз."
            ),
            "error": str(error)
        }), 500


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "answer": "Файл слишком большой. Максимальный размер запроса — 9 МБ."
    }), 413


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )import os
import re
import base64
from flask import Flask, request, jsonify, render_template
from groq import Groq

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 9 * 1024 * 1024  # запрос не больше 9 МБ

API_KEY = os.getenv("GROQ_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "Не найдена переменная окружения GROQ_API_KEY. "
        "Добавь API-ключ Groq в настройки сервера."
    )

client = Groq(api_key=API_KEY, timeout=90.0, max_retries=2)
MODEL = "openai/gpt-oss-20b"
VISION_MODEL = "qwen/qwen3.8-27b"
MAX_IMAGE_SIZE = 8 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}

SYSTEM_PROMPT = r"""
Ты EduMind AI — школьный образовательный помощник. Решай задания на русском языке, понятно и в привычном школьном формате.

ОБЯЗАТЕЛЬНЫЕ ПРАВИЛА:
- Сразу начинай с решения или ответа по заданию. Не здоровайся и не пиши вступления вроде «Привет», «Здравствуйте», «Я EduMind AI», «Конечно, помогу», «Давайте разберёмся».
- Для вычислений и уравнений используй стандартные короткие шаги, поясняя каждое действие одной фразой.
- Не добавляй длинные рассуждения и лишние разделы.
- Не придумывай условия. Если фото неразборчиво, сообщи конкретно, что именно не удалось прочитать.
- В математике деление записывай двоеточием, например 6 : 2. Умножение в обычном тексте записывай как · или *, в формулах — \cdot.
- Если показываешь дроби в математических формулах, используй \frac{1}{2}. В обычном тексте допустимо писать 1/2.
- Формулы для MathJax обязательно оформляй корректными delimiters: inline \( ... \), отдельной строкой \[ ... \]. Не оборачивай формулы просто в круглые или квадратные скобки. Не используй $...$ и $$...$$.
- Не пиши LaTeX-команды вне математических delimiters.
- Для обычного школьного решения используй такой формат:

**Решение:**

1. Вычитаем 6 из обеих частей:
   \(2x = 14 - 6\)
   \(2x = 8\)

2. Делим обе части на 2:
   \(x = 8 : 2\)
   \(x = 4\)

**Проверка:**
\(2 \cdot 4 + 6 = 14\)

**Ответ:** \(x = 4\)

- Проверку добавляй только когда она уместна.
- Для физики укажи «Дано», формулу, подстановку, вычисление и ответ, если это соответствует заданию.
- Для химии и русского языка используй обычное оформление школьного ответа.
- Если пользователь попросил просто ответ, не расписывай решение.
- Если в запросе указан предмет, учитывай его.
""".strip()


def clean_answer(text: str) -> str:
    """Небольшая нормализация типичных ошибочных математических delimiters."""
    text = (text or "").strip()

    # Удаляем приветствие/пустое вступление, если модель всё же его добавила.
    greeting_lines = re.compile(
        r"^(?:Здравствуйте|Привет(?:ствую)?|Добрый день|Добрый вечер|"
        r"Конечно, помогу|Конечно|Давайте разбер[её]мся|"
        r"Я EduMind AI[^\n]*|С удовольствием помогу[^\n]*)[!.,\s]*$",
        re.IGNORECASE,
    )
    lines = text.splitlines()
    while lines and greeting_lines.match(lines[0].strip()):
        lines.pop(0)
    text = "\n".join(lines).strip()

    # Формулы с LaTeX-командами в простых (...) приводим к \(...\).
    text = re.sub(
        r"(?<!\\)\(\s*([^()\n]*\\[A-Za-z]+[^()\n]*)\s*\)",
        lambda m: r"\(" + m.group(1).strip() + r"\)",
        text,
    )
    # Аналогично формулы, помещённые моделью в [ ... ].
    text = re.sub(
        r"(?<!\\)\[\s*([^\[\]\n]*\\[A-Za-z]+[^\[\]\n]*)\s*\]",
        lambda m: r"\[" + m.group(1).strip() + r"\]",
        text,
    )
    return text.strip() or "Не удалось получить объяснение. Попробуй ещё раз."


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/solve")
