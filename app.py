import os
import html
import base64

from flask import Flask, request, jsonify, render_template
from groq import Groq

app = Flask(__name__)

# Максимальный размер запроса с учетом multipart-данных
app.config["MAX_CONTENT_LENGTH"] = 9 * 1024 * 1024

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "Не найдена переменная окружения GROQ_API_KEY. "
        "Добавь API-ключ Groq в настройки сервера."
    )

client = Groq(api_key=API_KEY)

# Модель для обычных текстовых заданий
MODEL = "openai/gpt-oss-20b"

# Модель для анализа фотографий
VISION_MODEL = "qwen/qwen3.8-27b"

MAX_IMAGE_SIZE = 8 * 1024 * 1024

ALLOWED_IMAGE_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp"
}

SYSTEM_PROMPT = r"""
Ты — EduMind AI, профессиональный школьный учитель
и образовательный помощник.

Объясняй задания на русском языке.
Решай правильно, последовательно и в стандартном школьном формате.

ОБЯЗАТЕЛЬНЫЕ ПРАВИЛА:

1. Решай задание по шагам.
2. Каждый математический переход показывай отдельно.
3. Не используй странные разговорные выражения.
4. Используй стандартные школьные формулировки.
5. Для математических формул используй LaTeX, который отображается через MathJax.
6. Формулы внутри текста записывай так:
   \( 2x + 6 = 14 \)

7. Отдельные математические строки записывай так:
   \[ 2x + 6 = 14 \]

8. Дроби оформляй через команду \frac:
   \( \frac{1}{2} \)

9. Степени оформляй так:
   \( x^2 \)

10. Корни оформляй так:
    \( \sqrt{25} = 5 \)

11. Для деления используй двоеточие:
    \( 8 : 2 = 4 \)

12. Для умножения используй знак:
    \( 2 \cdot 4 = 8 \)

13. Не помещай математические формулы в блоки кода.
14. Не используй символы $ и $$ как delimiters.
15. Не пиши HTML-код.
16. Не добавляй лишние декоративные символы.
17. В конце решения обязательно указывай Ответ.

Пример оформления:

**Решение:**

\[
2x + 6 = 14
\]

Вычтем 6 из обеих частей уравнения:

\[
2x = 14 - 6
\]

\[
2x = 8
\]

Разделим обе части уравнения на 2:

\[
x = 8 : 2
\]

\[
x = 4
\]

**Проверка:**

\[
2 \cdot 4 + 6 = 8 + 6 = 14
\]

Равенство верно.

**Ответ:**

\[
x = 4
\]
"""


def get_ai_answer(question):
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
        temperature=0.2,
        max_tokens=3000,
        timeout=60
    )

    answer = response.choices[0].message.content or ""
    answer = html.unescape(answer).strip()

    if not answer:
        answer = "Нейросеть вернула пустой ответ."

    return answer


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/solve", methods=["POST"])
def solve():
    try:
        data = request.get_json(silent=True) or {}
        question = data.get("question", "").strip()

        if not question:
            return jsonify({
                "answer": "Сначала введи задание."
            }), 400

        answer = get_ai_answer(question)

        return jsonify({
            "answer": answer
        })

    except Exception as error:
        print("Ошибка при обращении к Groq:", repr(error))

        return jsonify({
            "answer": (
                "Не удалось получить ответ от нейросети. "
                "Попробуй ещё раз.\n\n"
                f"Ошибка: {str(error)}"
            )
        }), 500


@app.route("/solve-image", methods=["POST"])
def solve_image():
    try:
        image = request.files.get("image")

        if not image or not image.filename:
            return jsonify({
                "answer": "Сначала загрузи фотографию задания."
            }), 400

        if image.mimetype not in ALLOWED_IMAGE_TYPES:
            return jsonify({
                "answer": (
                    "Неподдерживаемый формат фотографии. "
                    "Используй JPG, PNG или WEBP."
                )
            }), 400

        image_bytes = image.read(MAX_IMAGE_SIZE + 1)

        if not image_bytes:
            return jsonify({
                "answer": "Загруженная фотография пустая."
            }), 400

        if len(image_bytes) > MAX_IMAGE_SIZE:
            return jsonify({
                "answer": (
                    "Фотография слишком большая. "
                    "Максимальный размер — 8 МБ."
                )
            }), 400

        # Кодируем фотографию в Base64
        encoded_image = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        image_data_url = (
            f"data:{image.mimetype};base64,{encoded_image}"
        )

        question = request.form.get("question", "").strip()

        if question:
            user_instruction = (
                "Ты EduMind AI — школьный учитель. "
                "Изучи фотографию задания, распознай текст, "
                "формулы и условия. Реши задание по шагам "
                "в стандартном школьном формате. "
                "Объясняй на русском языке. "
                "Используй правила форматирования из системной инструкции.\n\n"
                "Дополнительное пожелание ученика:\n"
                + question
            )
        else:
            user_instruction = (
                "Ты EduMind AI — школьный учитель. "
                "Внимательно изучи фотографию, распознай задание "
                "и реши его по шагам в стандартном школьном формате. "
                "Объясняй на русском языке. "
                "Если на фото несколько заданий, реши их по порядку. "
                "Если текст на фото невозможно прочитать, сообщи об этом. "
                "Используй правила форматирования из системной инструкции."
            )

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
                            "text": user_instruction
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_data_url
                            }
                        }
                    ]
                }
            ],
            temperature=0.2,
            max_tokens=3000,
            timeout=90
        )

        answer = response.choices[0].message.content or ""
        answer = html.unescape(answer).strip()

        if not answer:
            answer = "Нейросеть вернула пустой ответ."

        return jsonify({
            "answer": answer
        })

    except Exception as error:
        print("Ошибка при решении задания по фото:", repr(error))

        return jsonify({
            "answer": (
                "Не удалось обработать фотографию. "
                "Попробуй загрузить её ещё раз.\n\n"
                f"Ошибка: {str(error)}"
            )
        }), 500


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "answer": (
            "Файл слишком большой. "
            "Максимальный размер фотографии — 8 МБ."
        )
    }), 413


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
