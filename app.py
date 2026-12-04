
import os
import base64

from flask import Flask, render_template, request, jsonify
from groq import Groq

app = Flask(__name__)

# Максимальный размер загружаемого изображения — 8 МБ
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024


@app.route("/")
def home():
    return render_template("index.html")


# ==========================================
# ОБЩИЕ ИНСТРУКЦИИ EDU MIND AI
# ==========================================

SYSTEM_PROMPT = """
Ты EduMind AI — образовательный помощник.

Твоя задача — помогать ученикам разных классов
решать примеры и понимать задания.

Правила объяснения:
- Объясняй простыми словами.
- Не пиши лишних вступлений.
- Разбирай решение по шагам.
- Объясняй, зачем выполняется каждое действие.
- Не делай длинных текстов.
- Используй стандартное школьное оформление.
- Дроби записывай так: 1/2.
- Деление записывай через двоеточие: 6 : 2.
- Умножение записывай через знак * или ·.
- В конце обязательно указывай ответ.
- Если уместно, делай короткую проверку.
- Учитывай уровень школьника.
- Не придумывай условие задания.
- Если условие непонятно, попроси уточнение.

Пример стиля:

Дано: 2x + 6 = 14

1. Вычитаем 6 из обеих частей:
2x = 14 - 6
2x = 8

2. Делим на 2:
x = 8 : 2
x = 4

Проверка:
2 * 4 + 6 = 14

Ответ: x = 4

Пиши примерно в таком стиле.
"""


# ==========================================
# РЕШЕНИЕ ОБЫЧНЫХ ТЕКСТОВЫХ ЗАДАНИЙ
# ==========================================

@app.route("/solve", methods=["POST"])
def solve():
    try:
        data = request.get_json(silent=True) or {}
        question = data.get("question", "").strip()

        if not question:
            return jsonify({
                "answer": "Напиши пример или задание."
            }), 400

        api_key = os.environ.get("GROQ_API_KEY")

        if not api_key:
            return jsonify({
                "answer": "Ошибка: API-ключ нейросети не настроен."
            }), 500

        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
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
            answer = "Не удалось получить объяснение. Попробуй ещё раз."

        return jsonify({
            "answer": answer
        })

    except Exception as error:
        print("Ошибка EduMind AI:", str(error))

        return jsonify({
            "answer": "Не удалось обработать задание. Попробуй ещё раз."
        }), 500


# ==========================================
# РАСПОЗНАВАНИЕ И РЕШЕНИЕ ЗАДАНИЙ ПО ФОТО
# ==========================================

@app.route("/solve-image", methods=["POST"])
def solve_image():
    try:
        api_key = os.environ.get("GROQ_API_KEY")

        if not api_key:
            return jsonify({
                "answer": "Ошибка: API-ключ нейросети не настроен."
            }), 500

        # Получаем фотографию из запроса
        image = request.files.get("image")

        if not image:
            return jsonify({
                "answer": "Ты не загрузил фотографию."
            }), 400

        if not image.filename:
            return jsonify({
                "answer": "Выбери изображение."
            }), 400

        # Проверяем тип изображения
        allowed_types = [
            "image/jpeg",
            "image/png",
            "image/webp"
        ]

        mime_type = image.mimetype

        if mime_type not in allowed_types:
            return jsonify({
                "answer": "Поддерживаются только JPG, PNG и WEBP изображения."
            }), 400

        # Читаем изображение
        image_bytes = image.read()

        if not image_bytes:
            return jsonify({
                "answer": "Фотография пустая или не удалось её прочитать."
            }), 400

        # Кодируем изображение в Base64
        base64_image = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        # Получаем дополнительный вопрос пользователя, если он есть
        extra_question = request.form.get(
            "question",
            ""
        ).strip()

        if extra_question:
            user_prompt = f"""
Посмотри на фотографию задания.

Распознай условие и реши его пошагово.

Дополнительное пожелание ученика:
{extra_question}

Если текст на фотографии плохо виден,
не придумывай его. Попроси ученика загрузить более чёткое фото.
"""
        else:
            user_prompt = """
Посмотри на фотографию задания.

1. Распознай текст, числа, формулы и условие.
2. Если на фото несколько заданий, постарайся определить,
   какое задание нужно решить.
3. Если задание одно, реши его.
4. Объясни решение простыми словами и по шагам.
5. В конце напиши ответ.

Если условие невозможно прочитать,
попроси загрузить более чёткую фотографию.

Не придумывай отсутствующие числа или условия.
"""

        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="qwen/qwen3.8-27b",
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
                                "url": (
                                    f"data:{mime_type};base64,"
                                    f"{base64_image}"
                                )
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
            answer = "Не удалось распознать задание на фотографии."

        return jsonify({
            "answer": answer
        })

    except Exception as error:
        print("Ошибка распознавания фотографии:", str(error))

        return jsonify({
            "answer": (
                "Не удалось обработать фотографию. "
                "Попробуй загрузить её ещё раз."
            )
        }), 500


# ==========================================
# ОБРАБОТКА СЛИШКОМ БОЛЬШИХ ФАЙЛОВ
# ==========================================

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "answer": "Фотография слишком большая. Максимальный размер — 8 МБ."
    }), 413


# ==========================================
# ЗАПУСК СЕРВЕРА
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)
