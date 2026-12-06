from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    documents: list[dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[dict]:
    """Split ingested files into overlapping chunks with metadata."""
    default_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    doc_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2200,
        chunk_overlap=300,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )

    chunks: list[dict] = []
    for doc in documents:
        raw_text = doc.get("text")
        if raw_text is None:
            raw_text = doc.get("content", "")
        text = raw_text if isinstance(raw_text, str) else str(raw_text)
        if not text.strip():
            continue

        ext = doc.get("ext", "").lower()
        file_path = doc.get("file_path", "unknown")
        is_doc = (
            ext in {".md", ".markdown", ".rst", ".txt"}
            or "readme" in file_path.lower()
        )
        splitter = doc_splitter if is_doc else default_splitter

        parts = splitter.split_text(text)
        for idx, part in enumerate(parts):
            chunks.append(
                {
                    "id": f"{file_path}::chunk_{idx}",
                    "text": part,
                    "metadata": {
                        "file_path": file_path,
                        "ext": ext,
                        "chunk_index": idx,
                    },
                }
            )
    return chunks


def chunk_files(
    documents: list[dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[dict]:
    """Entry point expected by src.main for chunking ingested files."""
    return chunk_documents(
        documents=documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )