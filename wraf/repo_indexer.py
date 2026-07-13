"""AST-based code indexer for the orchestrator_agent RAG path.

Walks a target repo (e.g. WavesFM), splits each Python file into function/class
chunks with the stdlib ``ast`` module, embeds them with ``all-MiniLM-L6-v2``
(sentence-transformers), and upserts them into a persistent on-disk ChromaDB
``repo_code`` collection. Also exposes ``query_repo_code`` / ``query_collection``
helpers so ``orchestrator_agent`` can retrieve grounded context without a server.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

from .utils import env_optional, env_str

# Collection holding function/class chunks of the target repo source.
REPO_CODE_COLLECTION = "repo_code"
# Optional literature collection (queried only if it already exists).
LITERATURE_COLLECTION = "literature"

_EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
_MAX_CHUNK_LINES = 500  # skip any single chunk longer than this
_SKIP_DIR_PARTS = {"__pycache__", ".git", "tests", "test"}
_UPSERT_BATCH = 128

# Lazily-initialised singletons (loading the model / client is expensive).
_embedder = None
_client = None


# ---------------------------------------------------------------------------
# embedding + chroma client (shared by indexer and orchestrator)
# ---------------------------------------------------------------------------
def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        print(f"[index] loading embedding model {_EMBED_MODEL_NAME}")
        _embedder = SentenceTransformer(_EMBED_MODEL_NAME)
    return _embedder


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of strings into normalized MiniLM vectors (cosine-ready)."""
    if not texts:
        return []
    vectors = _get_embedder().encode(texts, normalize_embeddings=True)
    return [list(map(float, v)) for v in vectors]


def chroma_path() -> Path:
    """Resolve the persistent ChromaDB directory (WRAF_CHROMA_PATH or workspace)."""
    explicit = env_optional("WRAF_CHROMA_PATH")
    if explicit:
        return Path(explicit)
    return Path(env_str("WRAF_WORKSPACE", "./wraf_workspace")) / "chroma"


def get_client():
    """Return a process-wide persistent ChromaDB client (no server, no key)."""
    global _client
    if _client is None:
        import chromadb

        path = chroma_path()
        path.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(path))
        print(f"[index] chroma persistent client at {path}")
    return _client


def get_repo_collection():
    """Get-or-create the ``repo_code`` collection (cosine space)."""
    return get_client().get_or_create_collection(
        REPO_CODE_COLLECTION, metadata={"hnsw:space": "cosine"}
    )


# ---------------------------------------------------------------------------
# AST chunking
# ---------------------------------------------------------------------------
def _should_skip(path: Path, repo: Path) -> bool:
    parts = path.relative_to(repo).parts
    if any(p in _SKIP_DIR_PARTS for p in parts):
        return True
    name = path.name
    return name.startswith("test_") or name.endswith("_test.py")


def _iter_chunks(repo: Path):
    """Yield ``(chunk_id, document, metadata)`` for every function/class chunk."""
    for path in sorted(repo.rglob("*.py")):
        if _should_skip(path, repo):
            continue
        try:
            source = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            print(f"[index] skipping unparseable {path.name}: {exc}")
            continue

        rel = path.relative_to(repo).as_posix()
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            segment = ast.get_source_segment(source, node)
            if not segment:
                continue
            n_lines = segment.count("\n") + 1
            if n_lines > _MAX_CHUNK_LINES:  # skip oversized chunks (>500 lines)
                continue
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            chunk_id = f"{rel}::{node.name}"
            document = f"# {rel} :: {kind} {node.name}\n{segment}"
            metadata = {
                "path": rel,
                "name": node.name,
                "kind": kind,
                "start_line": int(getattr(node, "lineno", 0)),
                "end_line": int(getattr(node, "end_lineno", 0) or 0),
            }
            yield chunk_id, document, metadata


# ---------------------------------------------------------------------------
# indexing
# ---------------------------------------------------------------------------
def index_repo(repo_path: str | Path) -> int:
    """Index every function/class chunk of ``repo_path`` into ``repo_code``.

    Idempotent: chunk ids are deterministic (``relpath::name``) so re-running
    upserts in place rather than duplicating. Returns the number of chunks
    indexed.
    """
    repo = Path(repo_path).resolve()
    if not repo.exists():
        raise FileNotFoundError(f"repo path does not exist: {repo}")

    collection = get_repo_collection()
    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict] = []
    total = 0

    def _flush() -> None:
        nonlocal ids, docs, metas, total
        if not ids:
            return
        collection.upsert(ids=ids, documents=docs, embeddings=embed_texts(docs), metadatas=metas)
        total += len(ids)
        print(f"[index] upserted {len(ids)} chunks (total {total})")
        ids, docs, metas = [], [], []

    for chunk_id, document, metadata in _iter_chunks(repo):
        ids.append(chunk_id)
        docs.append(document)
        metas.append(metadata)
        if len(ids) >= _UPSERT_BATCH:
            _flush()
    _flush()

    print(f"[index] done: {total} chunks from {repo}")
    return total


# ---------------------------------------------------------------------------
# retrieval (used by orchestrator_agent)
# ---------------------------------------------------------------------------
def query_collection(name: str, question: str, k: int = 5) -> list[dict]:
    """Return up to ``k`` nearest chunks from ``name`` as ``{text, metadata}``.

    Degrades to an empty list if the collection is missing or retrieval fails,
    so a query never crashes the chat path.
    """
    question = (question or "").strip()
    if not question:
        return []
    try:
        collection = get_client().get_collection(name)
    except Exception:  # collection absent or store unavailable
        return []
    try:
        result = collection.query(query_embeddings=embed_texts([question]), n_results=k)
    except Exception as exc:
        print(f"[index] query failed on {name!r}: {exc}")
        return []

    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    hits: list[dict] = []
    for i, text in enumerate(docs):
        meta = metas[i] if i < len(metas) else {}
        hits.append({"text": text, "metadata": meta or {}})
    return hits


def query_repo_code(question: str, k: int = 5) -> list[dict]:
    """Convenience wrapper retrieving the top ``k`` ``repo_code`` chunks."""
    return query_collection(REPO_CODE_COLLECTION, question, k)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index a repo's code into ChromaDB.")
    parser.add_argument(
        "--repo-path",
        default=env_optional("WRAF_REPO_PATH") or "",
        help="Path to the repository to index (default: $WRAF_REPO_PATH).",
    )
    args = parser.parse_args(argv)
    if not args.repo_path:
        parser.error("--repo-path is required (or set WRAF_REPO_PATH)")
    count = index_repo(args.repo_path)
    print(f"[index] indexed {count} chunks into '{REPO_CODE_COLLECTION}' at {chroma_path()}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(main())
