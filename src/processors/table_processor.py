def process_tables(tables):
    processed = []

    for table in tables:
        content = table.get("content")
        rows = []

        if isinstance(content, str):
            lines = content.split("\n")

            for line in lines:
                line = line.strip()

                # Skip empty / separators
                if not line or "---" in line:
                    continue

                cells = [c.strip() for c in line.split("|") if c.strip()]

                # ❌ Skip numeric-only rows
                if all(c.replace('.', '').isdigit() for c in cells):
                    continue

                # ❌ Skip tiny junk rows
                if len(" ".join(cells)) < 5:
                    continue

                if len(cells) >= 2:
                    rows.append(f"{cells[0]} refers to {cells[1]}")
                elif len(cells) == 1:
                    rows.append(cells[0])

        # ❌ Skip empty tables
        if not rows:
            continue

        processed.append({
            "type": "table",
            "content": rows,
            "page": table.get("page"),
            "source": table.get("source", "")
        })

    print(f"[TABLE PROCESSOR] Processed {len(processed)} tables")

    return processed