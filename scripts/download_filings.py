#!/usr/bin/env python3
"""Superseded by `python -m rag_app.ingest.edgar`. Kept so the Week 1 command still works.

    SEC_CONTACT="..." python3 scripts/download_filings.py --ticker MSFT

is the same as `python -m rag_app.ingest.edgar --no-db --ticker MSFT`.
"""

import sys

from rag_app.ingest.edgar import main

if __name__ == "__main__":
    sys.exit(main(["--no-db", *sys.argv[1:]]))
