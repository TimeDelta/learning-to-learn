"""Finding a file of the repository from any working directory (utility.repository_file)."""

from pathlib import Path

from conftest import REPOSITORY_ROOT

from utility import repository_file


def test_repository_file_finds_a_config_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert repository_file("neat-config-update-rules") == str(REPOSITORY_ROOT / "neat-config-update-rules")
    assert repository_file("no-such-config") == "no-such-config"
    absolute_path = str(tmp_path / "elsewhere" / "neat-config-update-rules")
    assert repository_file(absolute_path) == absolute_path
    # a file of that name in the working directory wins, and the path stays as it was given
    Path("neat-config-update-rules").write_text("[NEAT]\n")
    assert repository_file("neat-config-update-rules") == "neat-config-update-rules"
