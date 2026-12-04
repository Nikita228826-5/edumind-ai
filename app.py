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
def solve():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()[:12000]
    if not question:
        return jsonify(answer="Напиши задание или загрузи фотографию."), 400

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            temperature=0.2,
            max_tokens=1800,
        )
        answer = clean_answer(response.choices[0].message.content or "")
        return jsonify(answer=answer)
    except Exception as exc:
        print("Ошибка EduMind AI /solve:", repr(exc))
        return jsonify(answer="Не удалось обработать задание через Groq. Попробуй ещё раз."), 502


@app.post("/solve-image")
def solve_image():
    question = str(request.form.get("question", "")).strip()[:12000]
    image_file = request.files.get("image")

    if not image_file:
        return jsonify(answer="Фотография не была загружена."), 400
    if image_file.mimetype not in ALLOWED_IMAGE_TYPES:
        return jsonify(answer="Поддерживаются только JPG, PNG и WEBP."), 400

    image_bytes = image_file.read(MAX_IMAGE_SIZE + 1)
    if not image_bytes:
        return jsonify(answer="Загружен пустой файл."), 400
    if len(image_bytes) > MAX_IMAGE_SIZE:
        return jsonify(answer="Фотография слишком большая. Максимум — 8 МБ."), 413

    encoded_image = base64.b64encode(image_bytes).decode("ascii")
    image_data_url = f"data:{image_file.mimetype};base64,{encoded_image}"
    user_text = question or (
        "Прочитай задание на фотографии и реши его. Если заданий несколько, "
        "разбери каждое по порядку. Если текст неразборчив, не угадывай."
    )

    try:
        response = client.chat.completions.create(
            model=VISION_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": image_data_url},
                        },
                    ],
                },
            ],
            temperature=0.2,
            max_tokens=1800,
        )
        answer = clean_answer(response.choices[0].message.content or "")
        return jsonify(answer=answer)
    except Exception as exc:
        print("Ошибка EduMind AI /solve-image:", repr(exc))
        return jsonify(answer="Не удалось распознать или решить задание на фото. Попробуй более чёткое фото."), 502


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify(answer="Файл слишком большой. Максимальный размер фотографии — 8 МБ."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
