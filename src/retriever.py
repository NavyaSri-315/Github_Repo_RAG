import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")

QUERY_EXPANSIONS: dict[str, list[str]] = {
    "wht": ["what"],
    "whr": ["where"],
    "hw": ["how"],
    "stack": ["tech", "technology", "technologies", "tools", "libraries", "frameworks", "dependencies"],
    "tech": ["technology", "technologies", "stack", "tools", "libraries", "frameworks"],
    "deps": ["dependencies", "requirements", "packages", "libraries", "imports"],
    "dependencies": ["requirements", "packages", "libraries", "tools", "frameworks"],
}

OVERVIEW_KEYWORDS = {
    "tech",
    "stack",
    "technology",
    "technologies",
    "built",
    "dependencies",
    "dependency",
    "requirements",
    "libraries",
    "library",
    "framework",
    "frameworks",
    "tools",
    "overview",
    "about",
    "architecture",
    "readme",
    "setup",
    "install",
}

HIGH_SIGNAL_FILES = (
    "readme",
    "requirements.txt",
    "pyproject.toml",
    "package.json",
    "cargo.toml",
    "go.mod",
    "pom.xml",
    "dockerfile",
    "docker-compose",
    "setup.py",
    "setup.cfg",
)


def _tokenize(text: str, expand_query: bool = False) -> list[str]:
    tokens = [tok.lower() for tok in TOKEN_RE.findall(text)]
    if not expand_query:
        return tokens

    expanded: list[str] = list(tokens)
    for tok in tokens:
        if tok in QUERY_EXPANSIONS:
            expanded.extend(QUERY_EXPANSIONS[tok])
    return expanded


def _get_conn(db_path: str = "./rag_index.db") -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            collection_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            ext TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def is_repo_indexed(collection_name: str, chroma_path: str = "./rag_index.db") -> bool:
    """Check whether a repository already has saved chunks in SQLite."""
    conn = _get_conn(chroma_path)
    try:
        row = conn.execute(
            "SELECT 1 FROM chunks WHERE collection_name = ? LIMIT 1",
            (collection_name,),
        ).fetchone()
        return row is not None
    finally:
        conn.close()


def index_chunks(
    collection_name: str,
    chunks: list[dict],
    chroma_path: str = "./rag_index.db",
    batch_size: int = 100,
) -> int:
    """Save chunks into a persistent local SQLite database."""
    if not chunks:
        return 0

    conn = _get_conn(chroma_path)
    try:
        rows = [
            (
                item["id"],
                collection_name,
                item["metadata"].get("file_path", "unknown"),
                item["metadata"].get("ext", ""),
                item["metadata"].get("chunk_index", -1),
                item["text"],
            )
            for item in chunks
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO chunks
            (id, collection_name, file_path, ext, chunk_index, text)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
        return len(rows)
    finally:
        conn.close()


def retrieve_chunks(
    collection_name: str,
    question: str,
    n_results: int = 5,
    chroma_path: str = "./rag_index.db",
) -> list[dict]:
    """Rank saved chunks using TF-IDF cosine similarity with README/manifest boosting."""
    conn = _get_conn(chroma_path)
    try:
        rows = conn.execute(
            "SELECT file_path, ext, chunk_index, text FROM chunks WHERE collection_name = ?",
            (collection_name,),
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        return []

    raw_q_tokens = _tokenize(question, expand_query=False)
    query_tokens = _tokenize(question, expand_query=True)
    if not query_tokens:
        return []

    is_overview_query = bool(set(query_tokens) & OVERVIEW_KEYWORDS)

    doc_tokens_list = [_tokenize(r[3], expand_query=False) for r in rows]
    num_docs = len(doc_tokens_list)

    df: Counter[str] = Counter()
    for tokens in doc_tokens_list:
        df.update(set(tokens))

    idf = {term: math.log((num_docs + 1) / (freq + 1)) + 1.0 for term, freq in df.items()}

    q_tf = Counter(query_tokens)
    q_vec = {t: (c / len(query_tokens)) * idf.get(t, 1.0) for t, c in q_tf.items()}
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

    scored: list[dict] = []
    for (file_path, ext, chunk_index, text), tokens in zip(rows, doc_tokens_list):
        if not tokens:
            continue
        tf = Counter(tokens)
        d_vec = {t: (c / len(tokens)) * idf.get(t, 0.0) for t, c in tf.items()}
        d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
        dot = sum(q_val * d_vec.get(t, 0.0) for t, q_val in q_vec.items())
        similarity = dot / (q_norm * d_norm)

        lower_path = file_path.lower()
        boost = 0.0
        if "readme" in lower_path:
            boost += 0.35 if is_overview_query else 0.20
        elif any(marker in lower_path for marker in HIGH_SIGNAL_FILES):
            boost += 0.25 if is_overview_query else 0.12

        final_sim = max(0.0, min(1.0, similarity + boost))
        scored.append(
            {
                "file_path": file_path,
                "ext": ext,
                "chunk_index": chunk_index,
                "distance": round(1.0 - final_sim, 4),
                "text": text,
            }
        )

    scored.sort(key=lambda item: item["distance"])

    if not is_overview_query:
        return scored[:n_results]

    pinned: list[dict] = []
    seen_keys: set[tuple[str, int]] = set()

    for item in scored:
        if "readme" in item["file_path"].lower():
            pinned.append(item)
            seen_keys.add((item["file_path"], item["chunk_index"]))
            if len(pinned) >= 2:
                break

    for item in scored:
        key = (item["file_path"], item["chunk_index"])
        if key not in seen_keys:
            pinned.append(item)
            seen_keys.add(key)
        if len(pinned) >= n_results:
            break

    return pinned[:n_results]