"""Root CLI shim: ``python repo_indexer.py --repo-path <path>``.

Delegates to :func:`wraf.repo_indexer.main` so the indexer can be run once at
startup from the project root while the real logic stays in the ``wraf`` package
(shared with ``chat_orchestrator``'s retrieval helpers).
"""

from wraf.repo_indexer import main

if __name__ == "__main__":
    raise SystemExit(main())
