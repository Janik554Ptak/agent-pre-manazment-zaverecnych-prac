"""The project root and the local .env file of command-line tools."""

import os

from tools.runtime import project

CLI_MODULES = (
    "tools/answers/planning/catalog_optimize.py",
    "tools/knowledge/activities.py",
    "tools/knowledge/build.py",
)


def test_project_root_is_the_repository_root():
    for name in ("app", "tools", "test", "deployment", "pytest.ini"):
        assert (project.PROJECT_ROOT / name).exists(), name
    assert project.ENV_FILE == project.PROJECT_ROOT / ".env"


def test_env_file_fills_missing_values_and_keeps_the_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("ZP_TEST_ONLY_IN_FILE=file\nZP_TEST_ALSO_SET=file\n")
    monkeypatch.setenv("ZP_TEST_ONLY_IN_FILE", "x")
    monkeypatch.delenv("ZP_TEST_ONLY_IN_FILE")  # absent now, removed again after the test
    monkeypatch.setenv("ZP_TEST_ALSO_SET", "environment")

    assert project.load_env_file(env)
    assert os.environ["ZP_TEST_ONLY_IN_FILE"] == "file"
    assert os.environ["ZP_TEST_ALSO_SET"] == "environment"


def test_missing_env_file_is_reported_not_raised(tmp_path):
    assert project.load_env_file(tmp_path / "missing.env") is False


def test_command_line_tools_load_env_through_the_shared_loader():
    for module in CLI_MODULES:
        text = (project.PROJECT_ROOT / module).read_text(encoding="utf-8")
        assert "load_env_file()" in text, module
        assert "load_dotenv(" not in text, module
