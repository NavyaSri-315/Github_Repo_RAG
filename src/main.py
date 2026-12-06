from .chunker import chunk_files
from .generator import generate_answer
from .ingest import cleanup_temp_repo, clone_repo, load_repo_files, repo_id_from_url
from .retriever import index_chunks, is_repo_indexed, retrieve_chunks


def ensure_repo_indexed(
    repo_url: str,
    chroma_path: str = "./chroma_db",
    temp_base: str = "./temp_repos",
) -> str:
    """Ensure the repository is indexed in ChromaDB and return its collection name."""
    collection_name = repo_id_from_url(repo_url)

    if is_repo_indexed(collection_name=collection_name, chroma_path=chroma_path):
        print(f"[Index] Reusing existing index ({collection_name}).")
        return collection_name

    temp_dir = None
    try:
        print(f"[1/4] Shallow-cloning {repo_url}...")
        temp_dir = clone_repo(repo_url=repo_url, temp_base=temp_base)

        print("[2/4] Filtering repository files...")
        files = load_repo_files(temp_dir)
        print(f"      Kept {len(files)} readable files.")

        print("[3/4] Chunking code and docs...")
        chunks = chunk_files(files)
        print(f"      Created {len(chunks)} chunks.")

        print("[4/4] Storing embeddings in local ChromaDB...")
        count = index_chunks(
            collection_name=collection_name,
            chunks=chunks,
            chroma_path=chroma_path,
        )
        print(f"      Indexed {count} chunks into '{collection_name}'.")
        return collection_name
    finally:
        cleanup_temp_repo(temp_dir)
        print("[Cleanup] Temporary repo folder removed.")


def answer_repo_question(
    repo_url: str,
    question: str,
    n_results: int = 5,
    chroma_path: str = "./chroma_db",
) -> str:
    """Index if needed, retrieve relevant chunks, and generate a grounded Groq answer."""
    collection_name = ensure_repo_indexed(repo_url=repo_url, chroma_path=chroma_path)
    matches = retrieve_chunks(
        collection_name=collection_name,
        question=question,
        n_results=n_results,
        chroma_path=chroma_path,
    )
    return generate_answer(question=question, matches=matches)


def run_cli() -> None:
    """Simple interactive CLI loop for testing in VS Code."""
    repo_url = input("Enter GitHub repository URL: ").strip()
    if not repo_url:
        print("No repository URL provided. Exiting.")
        return

    # Index once upfront so subsequent questions feel fast
    ensure_repo_indexed(repo_url)

    while True:
        question = input("\nAsk a question about the repo (or type 'exit'): ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not question:
            continue

        print("\nRetrieving context and querying Groq...\n")
        matches = retrieve_chunks(
            collection_name=repo_id_from_url(repo_url),
            question=question,
            n_results=5,
        )
        answer = generate_answer(question=question, matches=matches)
        print(answer)


if __name__ == "__main__":
    run_cli()