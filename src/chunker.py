from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

EXTENSION_TO_LANGUAGE: dict[str, Language] = {
    ".py": Language.PYTHON,
    ".js": Language.JS,
    ".jsx": Language.JS,
    ".ts": Language.TS,
    ".tsx": Language.TS,
    ".java": Language.JAVA,
    ".go": Language.GO,
    ".rs": Language.RUST,
    ".cpp": Language.CPP,
    ".c": Language.C,
    ".cs": Language.CSHARP,
    ".rb": Language.RUBY,
    ".php": Language.PHP,
    ".md": Language.MARKDOWN,
    ".html": Language.HTML,
}


def chunk_files(
    files: list[dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[dict]:
    """Split repository files into overlapping chunks with file context and metadata."""
    chunks: list[dict] = []
    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    for file_item in files:
        file_path = file_item["file_path"]
        ext = file_item["ext"]
        content = file_item["content"]

        lang = EXTENSION_TO_LANGUAGE.get(ext)
        if lang is not None:
            splitter = RecursiveCharacterTextSplitter.from_language(
                language=lang,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        else:
            splitter = fallback_splitter

        pieces = splitter.split_text(content)
        for idx, piece in enumerate(pieces):
            chunks.append(
                {
                    "id": f"{file_path}::chunk_{idx}",
                    "text": f"File: {file_path}\n\n{piece}",
                    "metadata": {
                        "file_path": file_path,
                        "ext": ext,
                        "chunk_index": idx,
                    },
                }
            )

    return chunks