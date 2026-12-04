
import os
import re
import base64
from flask import Flask, request, jsonify, render_template
from groq import Groq

app = Flask(__name__)

# Максимальный размер запроса — 9 МБ
app.config["MAX_CONTENT_LENGTH"] = 9 * 1024 * 1024

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "Не найдена переменная окружения GROQ_API_KEY. "
        "Добавь API-ключ Groq в настройки сервера."
    )

client = Groq(
    api_key=API_KEY,
    timeout=90.0,
    max_retries=2
)

MODEL = "openai/gpt-oss-20b"
VISION_MODEL = "qwen/qwen3.8-27b"

MAX_IMAGE_SIZE = 8 * 1024 * 1024

ALLOWED_IMAGE_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp"
}


# =========================================================
# СИСТЕМНАЯ ИНСТРУКЦИЯ EDU MIND AI
# =========================================================

SYSTEM_PROMPT = """
Ты EduMind AI — школьный образовательный помощник.

Решай задания на русском языке, понятно и в привычном школьном формате.

ОСНОВНЫЕ ПРАВИЛА:

- Сразу начинай с решения или ответа.
- Не здоровайся и не пиши вступления.
- Не говори, что ты искусственный интеллект.
- Объясняй простым школьным языком.
- Решай задания пошагово.
- Каждый шаг должен быть коротким и понятным.
- Не добавляй длинные рассуждения и лишние разделы.
- Не придумывай условия задания.
- Если условие непонятно, попроси уточнение.
- Если на фото текст неразборчив, сообщи об этом.
- Если пользователь просит только ответ, выдай только ответ.
- В конце решения обязательно пиши «Ответ:».

МАТЕМАТИЧЕСКОЕ ОФОРМЛЕНИЕ:

- Пиши математические выражения обычным текстом.
- Не оборачивай формулы в лишние круглые скобки.
- Не используй LaTeX-команды.
- Не используй команды \\frac, \\sqrt, \\left, \\right, \\operatorname.
- Не используй символы $ и $$.
- Не используй HTML-теги.
- Не выводи формулы как программный код.
- Не пиши формулы в виде ( y = ... ).
- Используй стандартную школьную запись.

ДРОБИ И ДЕЛЕНИЕ:

- Дроби записывай через обычную косую черту: 1/2, 3/4, -5/7.
- Деление записывай через двоеточие: 6:2, 8:4.
- Не используй знак ÷.
- Умножение записывай через · или *.
- Степени записывай обычными символами: x², x³, 7⁰.
- Корни записывай символом √: √4, √(2 lg x).
- Кубический корень записывай как ∛8.
- Число пи записывай символом π.
- Логарифмы записывай понятно: lg 100, log₃ 9, log₂ 8.
- Тригонометрические функции записывай так: sin x, cos x, tg x, ctg x.

СТАНДАРТНЫЙ ФОРМАТ РЕШЕНИЯ:

Решение:

1. Кратко объясни первое действие.
   Покажи вычисление.

2. Кратко объясни второе действие.
   Покажи вычисление.

Ответ: ...

ПРИМЕР:

Дано: 2x + 6 = 14

Решение:

1. Вычитаем 6 из обеих частей:
   2x = 14 - 6
   2x = 8

2. Делим обе части на 2:
   x = 8:2
   x = 4

Проверка:
2 · 4 + 6 = 14

Ответ: x = 4

ДЛЯ ВЫЧИСЛЕНИЯ ФУНКЦИЙ:

1. Подставь заданное значение аргумента.
2. Вычисли необходимые функции.
3. Выполни вычисления по порядку.
4. Запиши конечный результат.

ДЛЯ ФИЗИКИ:

Если это уместно, используй формат:
Дано:
Найти:
Решение:
Ответ:

ДЛЯ ХИМИИ И РУССКОГО ЯЗЫКА:

Используй привычное школьное оформление.
Не применяй математический формат там, где он не нужен.

ВАЖНО:

Отвечай естественно, как хороший школьный учитель.
Не перегружай решение текстом.
Соблюдай стандартное школьное оформление.
"""


# =========================================================
# ОБРАБОТКА ОТВЕТА
# =========================================================

def clean_answer(text: str) -> str:
    """
    Убирает распространённые LaTeX-команды,
    если модель всё-таки использовала их.
    """

    if not text:
        return "Не удалось получить объяснение. Попробуй ещё раз."

    text = text.strip()

    # Убираем распространённые математические delimiters
    text = text.replace("\\(", "")
    text = text.replace("\\)", "")
    text = text.replace("\\[", "")
    text = text.replace("\\]", "")
    text = text.replace("$$", "")
    text = text.replace("$", "")

    # Убираем LaTeX-команды
    text = text.replace("\\cdot", "·")
    text = text.replace("\\times", "·")
    text = text.replace("\\div", ":")
    text = text.replace("\\pi", "π")
    text = text.replace("\\lg", "lg")
    text = text.replace("\\log", "log")
    text = text.replace("\\sin", "sin")
    text = text.replace("\\cos", "cos")
    text = text.replace("\\tan", "tg")
    text = text.replace("\\tg", "tg")
    text = text.replace("\\ctg", "ctg")
    text = text.replace("\\cot", "ctg")

    # Преобразуем дроби вида \frac{1}{2} в 1/2
    text = re.sub(
        r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}",
        r"\1/\2",
        text
    )

    # Преобразуем корни
    text = re.sub(
        r"\\sqrt\s*\{([^{}]+)\}",
        r"√(\1)",
        text
    )

    text = re.sub(
        r"\\sqrt\s*([0-9a-zA-Z]+)",
        r"√(\1)",
        text
    )

    # Убираем лишние команды оформления
    text = text.replace("\\text", "")
    text = text.replace("\\mathrm", "")
    text = text.replace("\\operatorname", "")

    # Убираем оставшиеся фигурные скобки
    text = text.replace("{", "")
    text = text.replace("}", "")

    # Исправляем лишние пробелы
    text = re.sub(r" {2,}", " ", text)

    return text.strip() or "Не удалось получить объяснение. Попробуй ещё раз."


# =========================================================
# ГЛАВНАЯ СТРАНИЦА
# =========================================================

@app.get("/")
def home():
    return render_template("index.html")


# =========================================================
# РЕШЕНИЕ ТЕКСТОВЫХ ЗАДАНИЙ
# =========================================================

@app.post("/solve")
def solve():

    try:
        data = request.get_json(silent=True) or {}

        question = data.get("question", "").strip()

        if not question:
            return jsonify({
                "answer": "Пожалуйста, напиши задание."
            }), 400

        response = client.chat.completions.create(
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
            max_completion_tokens=1200
        )

        answer = response.choices[0].message.content

        if not answer:
            return jsonify({
                "answer": "Модель вернула пустой ответ. Попробуй ещё раз."
            }), 502

        answer = clean_answer(answer)

        return jsonify({
            "answer": answer
        })

    except Exception as e:
        print("Ошибка /solve:", repr(e))

        return jsonify({
            "answer": (
                "Не удалось получить ответ от нейросети. "
                "Попробуй ещё раз позже."
            ),
            "error": str(e)
        }), 500


# =========================================================
# РЕШЕНИЕ ЗАДАНИЙ ПО ФОТО
# =========================================================

@app.post("/solve-image")
def solve_image():

    try:
        image = request.files.get("image")

        question = request.form.get("question", "").strip()

        if not image:
            return jsonify({
                "answer": "Изображение не найдено. Загрузи фото задания."
            }), 400

        if image.mimetype not in ALLOWED_IMAGE_TYPES:
            return jsonify({
                "answer": "Поддерживаются только JPG, PNG и WEBP."
            }), 400

        image_data = image.read()

        if not image_data:
            return jsonify({
                "answer": "Загруженное изображение пустое."
            }), 400

        if len(image_data) > MAX_IMAGE_SIZE:
            return jsonify({
                "answer": "Размер изображения превышает 8 МБ."
            }), 413

        encoded_image = base64.b64encode(image_data).decode("utf-8")

        image_url = (
            f"data:{image.mimetype};base64,{encoded_image}"
        )

        user_prompt = (
            "Реши задание на изображении. "
            "Сначала внимательно прочитай условие. "
            "Используй школьное оформление, "
            "пошаговое решение и обычную математическую запись."
        )

        if question:
            user_prompt += "\nДополнительное указание пользователя: " + question

        response = client.chat.completions.create(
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
                            "text": user_prompt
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
            max_completion_tokens=2000
        )

        answer = response.choices[0].message.content

        if not answer:
            return jsonify({
                "answer": "Модель вернула пустой ответ. Попробуй ещё раз."
            }), 502

        answer = clean_answer(answer)

        return jsonify({
            "answer": answer
        })

    except Exception as e:
        print("Ошибка /solve-image:", repr(e))

        return jsonify({
            "answer": (
                "Не удалось обработать изображение. "
                "Попробуй загрузить фото ещё раз."
            ),
            "error": str(e)
        }), 500


# =========================================================
# ОБРАБОТКА СЛИШКОМ БОЛЬШИХ ЗАПРОСОВ
# =========================================================

@app.errorhandler(413)
def request_too_large(error):

    return jsonify({
        "answer": "Файл слишком большой. Максимальный размер — 8 МБ."
    }), 413


# =========================================================
# ЗАПУСК
# =========================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
