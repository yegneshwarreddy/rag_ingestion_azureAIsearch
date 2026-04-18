def normalize_elements(elements):
    normalized = []

    buffer = ""

    for el in elements:
        text = el.text.strip() if el.text else ""

        # Skip garbage
        if len(text) < 3:
            continue

        # Merge consecutive titles
        if el.category == "Title":
            buffer += " " + text
            continue
        else:
            if buffer:
                normalized.append({
                    "type": "Title",
                    "content": buffer.strip(),
                    "page": el.metadata.page_number
                })
                buffer = ""

        normalized.append({
            "type": el.category,
            "content": text,
            "page": el.metadata.page_number
        })

    return normalized