import shutil
from pathlib import Path

import pytest
from conftest import REPOSITORY_ROOT, SEED_OPTIMIZER_NAMES, load_script

from main import seed_optimizer_paths
from utility import repository_file

build_seed_optimizers = load_script("build_seed_optimizers")


def test_every_seed_optimizer_source_is_built(seed_optimizer_directory):
    built_files = sorted(path.name for path in seed_optimizer_directory.glob("*.pt"))
    assert built_files == [f"{name}.pt" for name in SEED_OPTIMIZER_NAMES]
    assert len(SEED_OPTIMIZER_NAMES) >= 26


def test_the_build_reports_every_source_that_fails(tmp_path):
    source_directory = tmp_path / "sources"
    source_directory.mkdir()
    shutil.copy(REPOSITORY_ROOT / "computation_graphs" / "optimizers" / "adam_backprop.py", source_directory)
    (source_directory / "raises_an_error.py").write_text('raise RuntimeError("no optimizer here")\n')
    (source_directory / "saves_nothing.py").write_text("value = 1\n")
    output_directory = tmp_path / "built"
    # a file left by an earlier build must not make a failing source look built
    output_directory.mkdir()
    (output_directory / "saves_nothing.pt").write_bytes(b"stale")

    built_names, failure_messages = build_seed_optimizers.build_seed_optimizers(output_directory, source_directory)

    assert built_names == ["adam_backprop"]
    assert len(failure_messages) == 2
    assert any("raises_an_error.py: RuntimeError: no optimizer here" in message for message in failure_messages)
    assert any("saves_nothing.py" in message for message in failure_messages)
    assert (
        build_seed_optimizers.main(["--source-dir", str(source_directory), "--output-dir", str(output_directory)]) == 1
    )


def test_the_build_script_succeeds_on_the_seed_optimizers_of_the_repository(tmp_path, capsys):
    assert build_seed_optimizers.main(["--output-dir", str(tmp_path / "built")]) == 0
    assert f"built {len(SEED_OPTIMIZER_NAMES)} seed optimizers" in capsys.readouterr().out
    assert len(list((tmp_path / "built").glob("*.pt"))) == len(SEED_OPTIMIZER_NAMES)


def test_seed_optimizer_paths_are_sorted_and_hold_each_content_once(seed_optimizer_directory, tmp_path):
    shutil.copy(seed_optimizer_directory / "rmsprop_backprop.pt", tmp_path / "b_rmsprop.pt")
    shutil.copy(seed_optimizer_directory / "adam_backprop.pt", tmp_path / "c_adam.pt")
    shutil.copy(seed_optimizer_directory / "adam_backprop.pt", tmp_path / "a_adam_again.pt")
    (tmp_path / "notes.txt").write_text("not an optimizer")
    assert seed_optimizer_paths(tmp_path) == [str(tmp_path / "a_adam_again.pt"), str(tmp_path / "b_rmsprop.pt")]


def test_missing_seed_optimizers_name_the_build_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="scripts/build_seed_optimizers.py"):
        seed_optimizer_paths(tmp_path)


def test_repository_file_finds_a_config_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert repository_file("neat-config-update-rules") == str(REPOSITORY_ROOT / "neat-config-update-rules")
    assert repository_file("no-such-config") == "no-such-config"
    absolute_path = str(tmp_path / "elsewhere" / "neat-config")
    assert repository_file(absolute_path) == absolute_path
    # a file of that name in the working directory wins, and the path stays as it was given
    Path("neat-config-update-rules").write_text("[NEAT]\n")
    assert repository_file("neat-config-update-rules") == "neat-config-update-rules"
