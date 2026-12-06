import os
from pathlib import Path
from dotenv import load_dotenv

from .chunker import chunk_files
from .generator import generate_answer
from .ingest import cleanup_temp_repo, clone_repo, load_repo_files, repo_id_from_url
from .retriever import index_chunks, is_repo_indexed, retrieve_chunks

INDEX_DB_PATH = "./rag_index.db"
TEMP_REPOS_DIR = "./temp_repos"


def run_cli() -> None:
    load_dotenv()

    if not os.getenv("GROQ_API_KEY"):
        print("[Warning] GROQ_API_KEY is not set in .env or environment variables.")

    repo_url = input("Enter GitHub repository URL: ").strip()
    if not repo_url:
        print("No repository URL provided. Exiting.")
        return

    collection_name = repo_id_from_url(repo_url)
    repo_dir: Path | None = None

    try:
        if is_repo_indexed(collection_name, chroma_path=INDEX_DB_PATH):
            print(f"[Index] Reusing existing index ({collection_name}).")
        else:
            print(f"[Ingest] Cloning {repo_url}...")
            repo_dir = clone_repo(repo_url, temp_base=TEMP_REPOS_DIR)

            files = load_repo_files(repo_dir)
            print(f"[Ingest] Loaded {len(files)} text/code/doc files.")

            chunks = chunk_files(files)
            print(f"[Chunk] Created {len(chunks)} chunks.")

            saved = index_chunks(collection_name, chunks, chroma_path=INDEX_DB_PATH)
            print(f"[Index] Stored {saved} chunks in {INDEX_DB_PATH}.")

        while True:
            question = input("\nAsk a question about the repo (or type 'exit'): ").strip()
            if not question:
                continue
            if question.lower() in {"exit", "quit"}:
                print("Goodbye!")
                break

            print("\nRetrieving context and querying Groq...\n")
            matches = retrieve_chunks(
                collection_name=collection_name,
                question=question,
                n_results=5,
                chroma_path=INDEX_DB_PATH,
            )

            if matches:
                sources = ", ".join(
                    sorted({f"{m['file_path']} (chunk {m['chunk_index']})" for m in matches})
                )
                print(f"[Sources] {sources}\n")

            answer = generate_answer(question=question, chunks=matches)
            print(answer)

    finally:
        cleanup_temp_repo(repo_dir)


if __name__ == "__main__":
    run_cli()