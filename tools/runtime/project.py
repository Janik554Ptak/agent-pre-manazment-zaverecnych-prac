"""Project root and the local .env file of command-line tools."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


def load_env_file(path: Path = ENV_FILE) -> bool:
    """Load the local .env without overriding variables already set."""
    from dotenv import load_dotenv

    return load_dotenv(path, override=False)
