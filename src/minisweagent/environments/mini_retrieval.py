"""Local source/document search, usable as a standalone stdlib-only module or CLI.

Each search builds an in-memory SQLite FTS5/BM25 index of current files.
Hidden/generated paths, symlinks, binary files and files over 512 KiB are skipped.
Git ignore rules apply when its file list is available; otherwise directories
are scanned with the exclusions above. Nothing is downloaded or cached.
"""

import argparse
import os
import re
import shutil
import sqlite3
import subprocess
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

_SKIP = {"node_modules", "venv", "__pycache__", "build", "dist"}
_STOP = set(
    "a an and are as at be by can do for from how i in is it of on or that the this to was what when where which with".split()
)
_FILE_BYTES = 512 * 1024
_CHUNK_LINES = 40


def _paths(root: Path) -> Iterator[Path]:
    if shutil.which("git") and any((path / ".git").exists() for path in (root, *root.parents)):
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "."],
            stdin=subprocess.DEVNULL,
            capture_output=True,
        )
        if result.returncode == 0:
            yield from (root / os.fsdecode(name) for name in sorted(set(result.stdout.split(b"\0"))) if name)
            return
    for directory, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(name for name in dirs if not name.startswith(".") and name not in _SKIP)
        yield from (Path(directory) / name for name in sorted(names))


def _chunks(root: Path) -> Iterator[tuple[str, int, str]]:
    for path in _paths(root):
        relative = path.relative_to(root)
        if (
            any(part.startswith(".") or part in _SKIP for part in relative.parts)
            or any(parent.is_symlink() for parent in (path, *path.parents) if parent.is_relative_to(root))
            or not path.is_file()
            or path.stat().st_size > _FILE_BYTES
        ):
            continue
        with path.open("rb") as file:
            data = file.read(_FILE_BYTES + 1)
        if len(data) > _FILE_BYTES or b"\0" in data:
            continue
        lines = data.decode("utf-8", errors="replace").splitlines()
        for start in range(0, len(lines), _CHUNK_LINES):
            yield relative.as_posix(), start + 1, "\n".join(lines[start : start + _CHUNK_LINES])


def search(query: str, *, root: str | Path | None = None, limit: int = 5, max_chars: int = 8000) -> str:
    """Return ranked path:line excerpts; query words are literal, not SQL/FTS syntax."""
    if limit < 1 or max_chars < 256:
        raise ValueError("limit must be positive and max_chars must be at least 256")
    directory = Path(root or os.getenv("MINI_RETRIEVAL_ROOT") or Path.cwd()).resolve(strict=True)
    if not directory.is_dir():
        raise ValueError(f"Retrieval root is not a directory: {directory}")
    words = list(dict.fromkeys(re.findall(r"[^\W_]+", query.casefold())))
    terms = [word for word in words if word not in _STOP] or words
    if not terms:
        return "No search terms."
    with closing(sqlite3.connect(":memory:")) as index:
        index.execute(
            "CREATE VIRTUAL TABLE chunks USING fts5(path, start UNINDEXED, text, tokenize='porter unicode61')"
        )
        index.executemany("INSERT INTO chunks VALUES (?, ?, ?)", _chunks(directory))
        rows = index.execute(
            "SELECT path, start, text FROM chunks WHERE chunks MATCH ? "
            "ORDER BY bm25(chunks, 5.0, 0.0, 1.0), path, start LIMIT ?",
            (" OR ".join(f'"{term}"' for term in terms[:32]), limit),
        ).fetchall()
    excerpts = []
    for path, start, text in rows:
        path = path if path.isprintable() else ascii(path)
        lines = text.split("\n")
        excerpts.append(
            f"{path}:{start}-{start + len(lines) - 1}\n"
            + "\n".join(f"{number}: {line}" for number, line in enumerate(lines, start))
        )
    output = "\n\n".join(excerpts) or "No matches in searchable text files."
    marker = "\n[retrieval excerpts truncated]"
    return output if len(output) <= max_chars else output[: max_chars - len(marker)] + marker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Words, symbols or paths to search for")
    parser.add_argument("--root", type=Path, help="Corpus directory (default: action workspace)")
    parser.add_argument("--limit", type=int, default=5, help="Maximum excerpts (default: %(default)s)")
    parser.add_argument("--max-chars", type=int, default=8000, help="Output character limit (default: %(default)s)")
    args = parser.parse_args()
    print(search(args.query, root=args.root, limit=args.limit, max_chars=args.max_chars))


if __name__ == "__main__":
    main()
