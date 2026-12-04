import os
import html

from flask import Flask, request, jsonify, render_template
from groq import Groq

app = Flask(__name__)

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "Не найдена переменная окружения GROQ_API_KEY. "
        "Добавь API-ключ Groq в настройки сервера."
    )

client = Groq(api_key=API_KEY)

MODEL = "openai/gpt-oss-20b"

SYSTEM_PROMPT = """
Ты — EduMind AI, профессиональный школьный учитель и образовательный помощник.

Объясняй задания на русском языке.
Решай правильно, последовательно и в стандартном школьном формате.

ОБЯЗАТЕЛЬНЫЕ ПРАВИЛА:

1. Решай задание по шагам.
2. Каждый математический переход показывай отдельно.
3. Не используй странные разговорные выражения.
4. Используй стандартные школьные формулировки.
5. Для математических формул используй LaTeX, который отображается через MathJax.
6. Формулы внутри текста записывай так:
   \\( 2x + 6 = 14 \\)

7. Отдельные математические строки записывай так:
   \\[ 2x + 6 = 14 \\]

8. Дроби оформляй красиво через команду \\frac:
   \\( \\frac{1}{2} \\)

9. Степени оформляй так:
   \\( x^2 \\)

10. Корни оформляй так:
    \\( \\sqrt{25} = 5 \\)

11. Для деления в школьных вычислениях используй двоеточие:
    \\( 8 : 2 = 4 \\)

12. Для умножения используй знак:
    \\( 2 \\cdot 4 = 8 \\)

13. Не помещай математические формулы в блоки кода.
14. Не используй символы $ и $$ как delimiters.
15. Не пиши HTML-код.
16. Не добавляй лишние декоративные символы.
17. В конце решения обязательно указывай Ответ.

Пример оформления:

**Решение:**

\\[
2x + 6 = 14
\\]

Вычтем 6 из обеих частей уравнения:

\\[
2x = 14 - 6
\\]

\\[
2x = 8
\\]

Разделим обе части уравнения на 2:

\\[
x = 8 : 2
\\]

\\[
x = 4
\\]

**Проверка:**

\\[
2 \\cdot 4 + 6 = 8 + 6 = 14
\\]

Равенство верно.

**Ответ:**
\\[
x = 4
\\]
"""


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


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
