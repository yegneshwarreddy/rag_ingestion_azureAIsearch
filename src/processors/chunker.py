# src/processors/chunker.py

def merge_elements(text_elements, table_elements):
    merged = []

    # Add text elements
    for el in text_elements:
        merged.append({
            "type": el["type"],
            "content": el["content"],
            "page": el["page"]
        })

    # Add table elements
    for table in table_elements:
        merged.append({
            "type": "table",
            "content": " ".join(table["content"]),
            "page": table["page"]
        })

    # Sort by page
    merged.sort(key=lambda x: x["page"])

    return merged


def chunk_elements(elements, chunk_size=500, overlap=100):
    chunks = []
    current_chunk = ""
    current_page = None

    for el in elements:
        text = str(el["content"])

        if len(text) < 20:
            continue

        if text.lower().count("table of contents") > 1:
            continue

        if current_page is not None and el["page"] != current_page:
            if current_chunk:
                chunks.append({
                    "content": current_chunk.strip(),
                    "page": current_page
                })
                current_chunk = ""

        current_page = el["page"]

        if len(current_chunk) + len(text) < chunk_size:
            current_chunk += " " + text
        else:
            chunks.append({
                "content": current_chunk.strip(),
                "page": current_page
            })

            current_chunk = current_chunk[-overlap:] + " " + text

    if current_chunk:
        chunks.append({
            "content": current_chunk.strip(),
            "page": current_page
        })

    return chunks