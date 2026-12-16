from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def isolated_job_volume(monkeypatch, tmp_path):
    import app.main as main

    monkeypatch.setattr(main, "DATA_DIR", tmp_path / "sync-jobs")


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
