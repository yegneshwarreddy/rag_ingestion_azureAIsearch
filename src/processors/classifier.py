def classify_elements(elements):
    structured = {
        "text": [],
        "tables": [],
        "images": []
    }

    for el in elements:
        t = el["type"]

        if t == "Table":
            structured["tables"].append(el)
        elif t == "Image":
            structured["images"].append(el)
        else:
            structured["text"].append(el)

    print(f"[CLASSIFIER]")
    print(f"Text: {len(structured['text'])}")
    print(f"Tables: {len(structured['tables'])}")
    print(f"Images: {len(structured['images'])}")

    return structured