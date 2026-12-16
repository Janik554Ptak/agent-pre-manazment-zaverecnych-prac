"""Entrypoint for the independently installable rag skill over ZP Wiki."""

from pathlib import Path
import sys

# Built archives include client.py beside this file.
if not (Path(__file__).resolve().parent / "client.py").is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from client import main

if __name__ == "__main__":
    raise SystemExit(main("rag"))
