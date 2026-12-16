from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
# Every test folder is importable, because some tests reuse helpers of another test module.
for _folder in sorted(p for p in Path(__file__).resolve().parent.iterdir() if p.is_dir() and p.name != "__pycache__"):
    if str(_folder) not in sys.path:
        sys.path.append(str(_folder))


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Tests needing local data are skipped in a fresh clone instead of failing."""
    if item.get_closest_marker("local_index"):
        from tools.rag.common import DB_FILE

        if not DB_FILE.is_file():
            pytest.skip("Published local index is required")
    if item.get_closest_marker("runtime_assets"):
        from tools.runtime.runtime_assets import asset_root

        if not (asset_root() / "manifest.json").is_file():
            pytest.skip("Prepared runtime assets are required")


@pytest.fixture(autouse=True)
def security_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every test gets a valid security configuration."""

    monkeypatch.setenv(
        "WEBHOOK_SECRET",
        "w" * 64,
    )

    monkeypatch.setenv(
        "SYNC_API_KEY",
        "s" * 64,
    )

    monkeypatch.setenv(
        "SEARCH_API_KEY",
        "a" * 64,
    )

    monkeypatch.setenv(
        "EXPECTED_GITEA_REPOSITORY",
        "KEMT/zpwiki",
    )

    monkeypatch.setenv(
        "WEBHOOK_PULL_GIT",
        "false",
    )
    monkeypatch.setenv("EXPECTED_GITEA_BRANCH", "master")


@pytest.fixture(autouse=True)
def isolated_sync_queue(monkeypatch, tmp_path):
    """API tests never start a real index rebuild or share production job state."""
    import app.main as main
    from tools.sync.sync_jobs import SyncJobs

    class PausedJobs(SyncJobs):
        def __init__(self, data_dir, **kwargs):
            super().__init__(
                tmp_path / "jobs", runner=lambda **kw: main.rebuild_index(pull_git=kw["pull_git"])
            )

        def start(self):
            pass

    monkeypatch.setattr(main, "SyncJobs", PausedJobs)
