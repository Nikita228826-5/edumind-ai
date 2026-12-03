
import os
from flask import Flask, render_template, request, jsonify
from groq import Groq

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")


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
                    "content": """
Ты EduMind AI — образовательный помощник.

Твоя задача — помогать ученикам разных классов
решать примеры и понимать задания.

Правила объяснения:
- Объясняй простыми словами.
- Не пиши лишних вступлений.
- Разбирай решение по шагам.
- Объясняй, зачем выполняется каждое действие.
- Не делай длинных текстов.
- Используй математические формулы.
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


if __name__ == "__main__":
    app.run(debug=True)
