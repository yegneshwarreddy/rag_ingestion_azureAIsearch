from unstructured.partition.pdf import partition_pdf

def load_pdf(file_path):
    elements = partition_pdf(
        filename=file_path,
        strategy="hi_res",
        infer_table_structure=True,
        extract_images_in_pdf=True
    )

    print(f"[LOADER] Total elements extracted: {len(elements)}")

    return elements