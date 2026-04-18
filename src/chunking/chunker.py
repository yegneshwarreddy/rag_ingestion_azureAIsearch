# src/processors/chunker.py

def merge_elements(text_elements, table_elements):
    merged = []

    # ✅ Add text elements
    for el in text_elements:
        merged.append({
            "type": el["type"],
            "content": el["content"],
            "page": el["page"]
        })

    # ✅ Add table elements (convert rows → single text)
    for table in table_elements:
        merged.append({
            "type": "table",
            "content": " ".join(table["content"]),  # important
            "page": table["page"]
        })

    # ✅ Sort by page (critical for flow)
    merged.sort(key=lambda x: x["page"])

    return merged

def chunk_elements(elements, chunk_size=500, overlap=100):
    chunks = []
    current_chunk = ""
    current_page = None

    for el in elements:
        text = str(el["content"]).strip()

        if not text:
            continue

        # 🔥 If title → start new chunk
        if el.get("type") == "Title":
            if current_chunk:
                chunks.append({
                    "content": current_chunk.strip(),
                    "page": current_page
                })
                current_chunk = ""

        # Page change → flush
        if current_page is not None and el["page"] != current_page:
            if current_chunk:
                chunks.append({
                    "content": current_chunk.strip(),
                    "page": current_page
                })
                current_chunk = ""

        current_page = el["page"]

        # Add content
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