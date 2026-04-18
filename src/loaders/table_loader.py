import camelot

def extract_tables(pdf_path):
    tables = camelot.read_pdf(pdf_path, pages="all", flavor="stream")

    extracted_tables = []

    for i, table in enumerate(tables):
        df = table.df

        # ❌ Skip garbage tables
        if df.shape[0] < 2 or df.shape[1] < 2:
            continue

        # ❌ Skip if mostly empty
        if df.isna().sum().sum() > (df.size * 0.5):
            continue

        table_text = df.to_markdown(index=False)

        extracted_tables.append({
            "type": "table",
            "content": table_text,
            "page": table.page,
            "table_id": f"{pdf_path}_table_{i}"
        })

    print(f"[CAMELOT] Extracted {len(extracted_tables)} tables")

    return extracted_tables