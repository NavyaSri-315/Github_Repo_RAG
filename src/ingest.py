import hashlib
import os
import shutil
import stat
import subprocess
from pathlib import Path

IGNORED_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    ".next",
    ".nuxt",
    ".idea",
    ".vscode",
    "coverage",
}

IGNORED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".svg",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".7z",
    ".lock",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".pyc",
    ".pyo",
    ".class",
    ".jar",
    ".mp4",
    ".mp3",
    ".wav",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
}

MAX_FILE_BYTES = 200_000


def _remove_readonly(func, path, _exc_info) -> None:
    """Clear read-only attribute on Windows so rmtree can remove Git objects."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def repo_id_from_url(repo_url: str) -> str:
    """Create a deterministic identifier from a GitHub repository URL."""
    normalized = repo_url.strip().rstrip("/")
    if normalized.endswith(".git"):
        normalized = normalized[:-4]
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
    return f"repo_{digest}"


def clone_repo(repo_url: str, temp_base: str = "./temp_repos") -> Path:
    """Shallow-clone the latest snapshot of a GitHub repo into a temporary folder."""
    target_dir = Path(temp_base) / repo_id_from_url(repo_url)
    if target_dir.exists():
        shutil.rmtree(target_dir, onerror=_remove_readonly)
    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    result = subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, str(target_dir)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git clone failed (exit {result.returncode}): {result.stderr.strip() or result.stdout.strip()}"
        )
    return target_dir


def load_repo_files(repo_dir: Path) -> list[dict]:
    """Walk the cloned repository, skip noisy folders/files, and read UTF-8 text files."""
    files: list[dict] = []

    for root, dirs, filenames in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d not in IGNORED_DIRS]

        for fname in filenames:
            fpath = Path(root) / fname
            ext = fpath.suffix.lower()
            if ext in IGNORED_EXTENSIONS:
                continue

            try:
                if fpath.stat().st_size > MAX_FILE_BYTES:
                    continue
                content = fpath.read_text(encoding="utf-8", errors="strict")
            except (UnicodeDecodeError, OSError):
                continue

            if not content.strip():
                continue

            rel_path = fpath.relative_to(repo_dir).as_posix()
            files.append(
                {
                    "file_path": rel_path,
                    "ext": ext,
                    "content": content,
                }
            )

    return files


def cleanup_temp_repo(repo_dir: Path | None) -> None:
    """Delete the temporary cloned repository directory to save SSD space."""
    if repo_dir and repo_dir.exists():
        shutil.rmtree(repo_dir, onerror=_remove_readonly)