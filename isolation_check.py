#!/usr/bin/env python
"""Standalone entrypoint for the WRAF isolation / portability check.

Usage::

    python isolation_check.py

Exits with status 1 if any critical environment check fails, 0 otherwise.
This wraps :func:`wraf.isolation_check.run_isolation_check` so the gate can be
run on its own (e.g. as a container healthcheck) as well as automatically at
WRAF startup.
"""

from __future__ import annotations

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

from wraf.isolation_check import run_isolation_check

if __name__ == "__main__":
    run_isolation_check()
