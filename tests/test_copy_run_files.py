"""Tests of scripts/copy_run_files.py: the committed copies of the files of a run (sections 5 and 6 of
docs/preregistration_update_rules.md) and of the output of the gate (section 3), their exclusion rules and the restore
of the files of a run from their copy.

The run is the small run of tests/conftest.py with the git state of a clean run checkout written into its files: a
temporary git repository whose commit holds the source files that the run loaded. The outputs of the gate are made
up, so that no test runs the gate.
"""

from __future__ import annotations

import dataclasses
import errno
import gzip
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Dict

import pytest
from conftest import REPOSITORY_ROOT, load_script

import evolve_update_rules

copy_run_files = load_script("copy_run_files")

pytestmark = [
    pytest.mark.skipif(
        shutil.which("gzip") is None, reason="the copies are compressed with gzip, which is not installed"
    ),
    pytest.mark.skipif(
        shutil.which("git") is None, reason="the run checkout is a git repository; git is not installed"
    ),
]

RUN_NAME = "task_seed_3_search_seed_3"
PER_PROBLEM = copy_run_files.PER_PROBLEM_FILE_NAME
CANDIDATES = copy_run_files.CANDIDATES_FILE_NAME
GZIP = "gzip --no-name --best"
# environment variables of git that would point the git commands of the tests at another repository
GIT_REPOSITORY_VARIABLES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_NAMESPACE",
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def gzip_of(data: bytes) -> bytes:
    """``data`` compressed with gzip --no-name --best alone, without the options of the environment variable GZIP."""
    environment = {name: value for name, value in os.environ.items() if name != "GZIP"}
    return subprocess.run(
        ["gzip", "--no-name", "--best", "--stdout"], input=data, capture_output=True, check=True, env=environment
    ).stdout


@dataclasses.dataclass
class Checkouts:
    run: Path
    results: Path
    home: Path
    commit: str
    # the values that the small run records, as the options --expected-environment and --expected-arguments give them
    expected_environment: Dict
    expected_arguments: Dict


def commit_all(checkout: Path, message: str) -> str:
    """Commit every file of ``checkout``; its commit."""
    for arguments in (["add", "."], ["commit", "-q", "-m", message]):
        subprocess.run(["git", *arguments], cwd=checkout, capture_output=True, check=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=checkout, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def checkouts(small_update_rule_run, tmp_path, monkeypatch) -> Checkouts:
    """A run checkout whose commit holds the source files and the NEAT config of the small run, a results checkout
    and a home directory of their own."""
    for name, value in (("GIT_CONFIG_GLOBAL", "/dev/null"), ("GIT_CONFIG_NOSYSTEM", "1"), ("HOME", tmp_path / "home")):
        monkeypatch.setenv(name, str(value))
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.delenv(f"GIT_{role}_NAME", raising=False)
        monkeypatch.delenv(f"GIT_{role}_EMAIL", raising=False)
    for name in (*GIT_REPOSITORY_VARIABLES, "GZIP", "EMAIL"):
        monkeypatch.delenv(name, raising=False)
    protocol = json.loads((small_update_rule_run.output_directory / "protocol.json").read_text())
    compared = copy_run_files.LIBRARY_NAMES + copy_run_files.BUILD_ENTRIES
    expected_environment = {name: protocol["environment"][name] for name in compared}
    expected_arguments = {
        name: value
        for name, value in protocol["arguments"].items()
        if name not in copy_run_files.ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL
    }
    run_checkout = tmp_path / "run_checkout"
    for relative_path in [*protocol["code"]["source_file_sha256"], copy_run_files.CONFIG_FILE]:
        (run_checkout / relative_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPOSITORY_ROOT / relative_path, run_checkout / relative_path)
    subprocess.run(["git", "init", "-q"], cwd=run_checkout, capture_output=True, check=True)
    for name, value in (("user.name", "A test of copy_run_files"), ("user.email", "copy-test@example.invalid")):
        subprocess.run(["git", "config", name, value], cwd=run_checkout, capture_output=True, check=True)
    commit = commit_all(run_checkout, "The commit of the runs")
    for directory in (tmp_path / "results_checkout", tmp_path / "home"):
        directory.mkdir()
    results_checkout, home = tmp_path / "results_checkout", tmp_path / "home"
    return Checkouts(run_checkout, results_checkout, home, commit.strip(), expected_environment, expected_arguments)


@dataclasses.dataclass
class RunFiles:
    protocol: Dict
    selection: Dict
    summary: Dict
    per_problem: Dict


@pytest.fixture
def run_files(small_update_rule_run, checkouts) -> RunFiles:
    """The parsed files of the small run as a run in the clean run checkout would have written them."""
    source = small_update_rule_run.output_directory
    protocol, selection, summary = (json.loads((source / name).read_text()) for name in copy_run_files.JSON_FILE_NAMES)
    for code in (protocol["code"], summary["code_at_end"]):
        code.update(git_commit=checkouts.commit, git_changed_tracked_files=[], git_untracked_files=[])
    summary.update(code_changed_during_run=False, code_differences=[])
    per_problem = json.loads(gzip.decompress((source / PER_PROBLEM).read_bytes()))
    return RunFiles(protocol, selection, summary, per_problem)


def write_run(directory: Path, files: RunFiles) -> Path:
    """Write the files of the run as evolve_update_rules.py writes them, summary.json holding the other two."""
    directory.mkdir(parents=True)
    summary = {**files.summary, "protocol": files.protocol, "selection": files.selection}
    for name, content in zip(copy_run_files.JSON_FILE_NAMES, (files.protocol, files.selection, summary)):
        (directory / name).write_text(json.dumps(content, indent=1, allow_nan=False))
    # as the run writes it: the gzip header holds the file name and the time, which gzip --no-name leaves out
    with gzip.open(directory / PER_PROBLEM, "wt") as handle:
        json.dump(files.per_problem, handle, separators=(",", ":"), allow_nan=False)
    (directory / "rules.pkl").write_bytes(b"the rules of the run")
    return directory


def run_arguments(run_directory, destination_root, checkouts, **options):
    """The arguments of copy_run_files.py run; an option given as a list or a dictionary is written as JSON."""
    options = {
        "task_seed": 3,
        "search_seed": 3,
        "git_commit": checkouts.commit,
        "expected_environment": checkouts.expected_environment,
        "expected_arguments": checkouts.expected_arguments,
        **options,
    }
    options.update(run_checkout=checkouts.run, results_checkout=checkouts.results)
    arguments = ["run", str(run_directory), str(destination_root)]
    for name, value in options.items():
        written = json.dumps(value) if isinstance(value, (dict, list)) else str(value)
        arguments += [f"--{name.replace('_', '-')}", written]
    return arguments


def test_a_clean_run_is_copied_compressed_with_gzip_and_described_by_its_manifest(
    run_files, checkouts, tmp_path, capsys
):
    run_directory = write_run(tmp_path / "run", run_files)
    destination = checkouts.results / "runs" / RUN_NAME
    assert copy_run_files.main(run_arguments(run_directory, destination.parent, checkouts)) == 0
    committed_names = ["manifest.json", PER_PROBLEM, "protocol.json.gz", "selection.json.gz", "summary.json.gz"]
    assert sorted(path.name for path in destination.iterdir()) == committed_names
    for name in copy_run_files.JSON_FILE_NAMES:
        command = ["gzip", "--no-name", "--best", "--stdout", str(run_directory / name)]
        assert (destination / f"{name}.gz").read_bytes() == subprocess.run(command, capture_output=True).stdout
    assert (destination / PER_PROBLEM).read_bytes() == (run_directory / PER_PROBLEM).read_bytes()

    manifest = json.loads((destination / "manifest.json").read_text())
    assert (manifest["run"], manifest["git_commit"]) == (RUN_NAME, checkouts.commit)
    assert manifest["gzip"].startswith("gzip ")
    assert [entry["original"] for entry in manifest["files"]] == list(copy_run_files.RUN_FILE_NAMES)
    for entry in manifest["files"]:
        original = (run_directory / entry["original"]).read_bytes()
        committed = (destination / entry["committed"]).read_bytes()
        assert (entry["original_sha256"], entry["original_bytes"]) == (sha256(original), len(original))
        assert (entry["committed_sha256"], entry["committed_bytes"]) == (sha256(committed), len(committed))
        assert entry["replaced_strings"] == []
    assert [entry["how"] for entry in manifest["files"]] == [f"compressed with {GZIP}"] * 3 + ["the file of the run"]
    assert manifest["files_of_the_run_not_committed"] == ["rules.pkl"]
    assert capsys.readouterr().out == f"wrote {RUN_NAME}: {', '.join(committed_names)}; 0 strings replaced\n"


def the_sha256_of_the_files_of(run_directory: Path) -> Dict:
    """The three SHA-256 of candidates.json.gz, under the keys that evolve_update_rules.py writes, for the files in
    ``run_directory``; null for a missing file, such as a missing rules.pkl."""
    return {
        key: sha256((run_directory / name).read_bytes()) if (run_directory / name).is_file() else None
        for key, name in evolve_update_rules.FILE_NAME_BY_CANDIDATES_SHA256_KEY.items()
    }


def test_the_names_of_the_files_of_a_run_and_of_the_sha256_keys_are_those_of_the_search():
    assert copy_run_files.FILE_NAME_BY_CANDIDATES_SHA256_KEY == evolve_update_rules.FILE_NAME_BY_CANDIDATES_SHA256_KEY
    assert set(copy_run_files.FILE_NAME_BY_CANDIDATES_SHA256_KEY) < set(evolve_update_rules.CANDIDATES_KEYS)
    assert copy_run_files.CANDIDATES_FILE_NAME == evolve_update_rules.CANDIDATES_FILE_NAME
    assert copy_run_files.RULES_FILE_NAME == evolve_update_rules.RULES_FILE_NAME
    assert copy_run_files.PER_PROBLEM_FILE_NAME == evolve_update_rules.PER_PROBLEM_FILE_NAME
    assert copy_run_files.JSON_FILE_NAMES == (
        evolve_update_rules.PROTOCOL_FILE_NAME,
        evolve_update_rules.SELECTION_FILE_NAME,
        evolve_update_rules.SUMMARY_FILE_NAME,
    )
    copied_or_listed = copy_run_files.RUN_FILE_NAMES + copy_run_files.OPTIONAL_RUN_FILE_NAMES
    assert sorted(copied_or_listed + (copy_run_files.RULES_FILE_NAME,)) == sorted(evolve_update_rules.RUN_FILE_NAMES)


def with_a_candidates_file(**changes):
    """Write a candidates.json.gz without candidates into the run directory, as evolve_update_rules.py writes it, that
    names the SHA-256 of the files of the run directory; ``changes`` replace its entries."""

    def change_directory(run_directory, checkouts):
        candidates = {
            **the_sha256_of_the_files_of(run_directory),
            "recording_error": None,
            "selection_problem_set": "selection",
            "problem_families_by_set": {"meta_training": ["least_squares"], "selection": ["least_squares"]},
            "methods": {},
            **changes,
        }
        evolve_update_rules.write_gzipped_json(run_directory / CANDIDATES, candidates)

    return change_directory


def a_candidates_file_that_names_the_rules_of_a_run_without_rules_pkl(run_directory, checkouts):
    with_a_candidates_file()(run_directory, checkouts)
    (run_directory / "rules.pkl").unlink()


def test_a_run_with_a_candidates_file_is_copied_with_it_and_restored(
    small_update_rule_run, run_files, checkouts, tmp_path, capsys
):
    run_directory = write_run(tmp_path / "run", run_files)
    # the records of the small run, with the genomes, formulas and scores of its candidates
    candidates = json.loads(gzip.decompress((small_update_rule_run.output_directory / CANDIDATES).read_bytes()))
    assert candidates["methods"] and candidates["recording_error"] is None
    evolve_update_rules.write_gzipped_json(
        run_directory / CANDIDATES, {**candidates, **the_sha256_of_the_files_of(run_directory)}
    )
    destination = checkouts.results / "runs" / RUN_NAME
    assert copy_run_files.main(run_arguments(run_directory, destination.parent, checkouts)) == 0
    committed_names = [CANDIDATES, "manifest.json", PER_PROBLEM, "protocol.json.gz", "selection.json.gz"]
    committed_names.append("summary.json.gz")
    assert sorted(path.name for path in destination.iterdir()) == committed_names
    assert (destination / CANDIDATES).read_bytes() == (run_directory / CANDIDATES).read_bytes()
    manifest = json.loads((destination / "manifest.json").read_text())
    run_file_names = [*copy_run_files.RUN_FILE_NAMES, CANDIDATES]
    assert [entry["original"] for entry in manifest["files"]] == run_file_names
    entry = manifest["files"][-1]
    original = (run_directory / CANDIDATES).read_bytes()
    assert (entry["original_sha256"], entry["original_bytes"]) == (sha256(original), len(original))
    assert (entry["committed"], entry["committed_sha256"]) == (CANDIDATES, sha256(original))
    assert (entry["how"], entry["replaced_strings"]) == ("the file of the run", [])
    assert manifest["files_of_the_run_not_committed"] == ["rules.pkl"]
    assert capsys.readouterr().out == f"wrote {RUN_NAME}: {', '.join(committed_names)}; 0 strings replaced\n"

    restored = tmp_path / "analysis" / RUN_NAME
    assert copy_run_files.main(["restore", str(destination), str(restored)]) == 0
    assert capsys.readouterr().out == f"restored {RUN_NAME}: {', '.join(run_file_names)}\n"
    assert sorted(path.name for path in restored.iterdir()) == sorted(run_file_names)
    for name in run_file_names:
        assert (restored / name).read_bytes() == (run_directory / name).read_bytes()


# the text that evolve_update_rules.py records for an error whose message names an absolute path
ERROR_THAT_NAMED_A_PATH = evolve_update_rules._error_text(
    FileNotFoundError(errno.ENOENT, "No such file or directory", "/srv/runs/run_1/scratch/problems.json")
)


@pytest.mark.parametrize(
    "change_directory",
    [
        with_a_candidates_file(recording_error="RuntimeError: the record failed", methods={}),
        with_a_candidates_file(selection_problem_set=None, problem_families_by_set=None, methods={}),
        with_a_candidates_file(
            recording_error="PermissionError: [Errno 13] Permission denied: 'rules.pkl'", rules_pkl_sha256=None
        ),
        with_a_candidates_file(
            recording_error="OSError: the disk failed", protocol_json_sha256=None, selection_json_sha256=None
        ),
        with_a_candidates_file(recording_error=ERROR_THAT_NAMED_A_PATH),
    ],
    ids=[
        "a_recording_error",
        "entries_that_were_not_computed",
        "a_sha256_that_the_run_could_not_compute",
        "two_sha256_that_the_run_could_not_compute",
        "an_error_whose_message_named_an_absolute_path",
    ],
)
def test_a_candidates_file_that_records_an_error_is_committed(change_directory, run_files, checkouts, tmp_path, capsys):
    run_directory = write_run(tmp_path / "run", run_files)
    change_directory(run_directory, checkouts)
    destination = checkouts.results / "runs" / RUN_NAME
    assert copy_run_files.main(run_arguments(run_directory, destination.parent, checkouts)) == 0
    assert (destination / CANDIDATES).read_bytes() == (run_directory / CANDIDATES).read_bytes()


def test_a_run_without_rules_pkl_is_copied_with_a_candidates_file_that_names_no_rules(run_files, checkouts, tmp_path):
    run_directory = write_run(tmp_path / "run", run_files)
    (run_directory / "rules.pkl").unlink()
    with_a_candidates_file(rules_pkl_sha256=None)(run_directory, checkouts)
    destination = checkouts.results / "runs" / RUN_NAME
    assert copy_run_files.main(run_arguments(run_directory, destination.parent, checkouts)) == 0
    manifest = json.loads((destination / "manifest.json").read_text())
    assert [entry["original"] for entry in manifest["files"]][-1] == CANDIDATES
    assert manifest["files_of_the_run_not_committed"] == []


def test_a_path_in_the_candidates_file_is_replaced_and_the_copy_compressed_again(run_files, checkouts, tmp_path):
    run_directory = write_run(tmp_path / "run", run_files)
    with_a_candidates_file(recording_error=f"OSError: {checkouts.run}/artifacts/candidates.json.gz is full")(
        run_directory, checkouts
    )
    destination = checkouts.results / "runs" / RUN_NAME
    assert copy_run_files.main(run_arguments(run_directory, destination.parent, checkouts)) == 0
    entry = json.loads((destination / "manifest.json").read_text())["files"][-1]
    assert entry["original"] == CANDIDATES
    assert entry["replaced_strings"] == [{"key_path": "recording_error", "replaced": "value"}]
    replaced = f"the listed strings replaced, written as the run writes it and compressed with {GZIP}"
    assert entry["how"] == f"decompressed, {replaced}"
    expected = {
        **json.loads(gzip.decompress((run_directory / CANDIDATES).read_bytes())),
        "recording_error": "OSError: candidates.json.gz is full",
    }
    committed = (destination / CANDIDATES).read_bytes()
    assert committed == gzip_of(json.dumps(expected, allow_nan=False, separators=(",", ":")).encode())
    assert str(checkouts.run) not in gzip.decompress(committed).decode()


def with_whole_strings_replaced(value, replaced_by):
    if isinstance(value, dict):
        return {
            replaced_by.get(key, key): with_whole_strings_replaced(item, replaced_by) for key, item in value.items()
        }
    if isinstance(value, list):
        return [with_whole_strings_replaced(item, replaced_by) for item in value]
    return replaced_by.get(value, value) if isinstance(value, str) else value


def test_untracked_names_and_absolute_paths_are_replaced_in_values_and_keys(run_files, checkouts, tmp_path):
    protocol, summary = run_files.protocol, run_files.summary
    # the sorted names of both lists: docs/preregistration_update_rules.md 1, notes.md 2, notes.md.orig 3
    protocol["code"]["git_untracked_files"] = ["docs/preregistration_update_rules.md", "notes.md"]
    summary["code_at_end"]["git_untracked_files"] = ["notes.md", "notes.md.orig"]
    protocol["notes"] = {
        f"{checkouts.run}/scratch_module.py": "a key that begins with the path of the run checkout",
        "notes.md": "a key that is the name of an untracked file",
        "output": f"--output-dir={checkouts.results}/results/runs",
        "cache": f"cache in '{checkouts.home}/.cache/torch'",
        # the names are replaced before the paths, so that no part of the name of an untracked file is left
        "untracked": f"{checkouts.run}/docs/preregistration_update_rules.md",
        # the home directory itself becomes "~", not its last component, the user name
        "home": str(checkouts.home),
        "home_in_parentheses": f"cache in ({checkouts.home})",
        # where an absolute path starts and ends (section 6)
        "paths": ["/srv/x ../data/file", "/srv/x a-/b", "/srv/x a_/b", '/srv/p/q"/r', "/srv/p/q'/r"],
    }
    summary["note"] = f"compared with notes.md.orig in {checkouts.run}/artifacts/"
    run_files.per_problem[f"/srv/runs/{RUN_NAME}/"] = {"note": "read /srv/data/file.txt and notes.md"}
    replaced_by = {
        "docs/preregistration_update_rules.md": "untracked file 1",
        "notes.md": "untracked file 2",
        "notes.md.orig": "untracked file 3",
        f"{checkouts.run}/scratch_module.py": "scratch_module.py",
        f"--output-dir={checkouts.results}/results/runs": "--output-dir=runs",
        f"cache in '{checkouts.home}/.cache/torch'": "cache in 'torch'",
        f"{checkouts.run}/docs/preregistration_update_rules.md": "untracked file 1",
        str(checkouts.home): "~",
        f"cache in ({checkouts.home})": "cache in (~)",
        "/srv/x ../data/file": "x ../data/file",
        "/srv/x a-/b": "x a-/b",
        "/srv/x a_/b": "x a_/b",
        '/srv/p/q"/r': 'q"r',
        "/srv/p/q'/r": "q'r",
        f"compared with notes.md.orig in {checkouts.run}/artifacts/": "compared with untracked file 3 in artifacts",
        f"/srv/runs/{RUN_NAME}/": RUN_NAME,
        "read /srv/data/file.txt and notes.md": "read file.txt and untracked file 2",
    }
    run_directory = write_run(tmp_path / "run", run_files)
    destination = checkouts.results / "runs" / RUN_NAME
    assert copy_run_files.main(run_arguments(run_directory, destination.parent, checkouts)) == 0

    # each copy is the parsed original with the listed strings replaced, written as the run writes it
    for name in copy_run_files.RUN_FILE_NAMES:
        original = (run_directory / name).read_bytes()
        committed = (destination / (name if name == PER_PROBLEM else f"{name}.gz")).read_bytes()
        if name == "selection.json":
            assert committed == gzip_of(original)
            continue
        if name == PER_PROBLEM:
            original = gzip.decompress(original)
        expected = with_whole_strings_replaced(json.loads(original), replaced_by)
        write_options = {"separators": (",", ":")} if name == PER_PROBLEM else {"indent": 1}
        assert committed == gzip_of(json.dumps(expected, allow_nan=False, **write_options).encode())

    manifest_text = (destination / "manifest.json").read_text()
    replaced_strings = {entry["original"]: entry["replaced_strings"] for entry in json.loads(manifest_text)["files"]}
    in_protocol = [
        {"key_path": "code.git_untracked_files[0]", "replaced": "value"},
        {"key_path": "code.git_untracked_files[1]", "replaced": "value"},
        {"key_path": "notes.scratch_module.py", "replaced": "key"},
        {"key_path": "notes.untracked file 2", "replaced": "key"},
        {"key_path": "notes.output", "replaced": "value"},
        {"key_path": "notes.cache", "replaced": "value"},
        {"key_path": "notes.untracked", "replaced": "value"},
        {"key_path": "notes.home", "replaced": "value"},
        {"key_path": "notes.home_in_parentheses", "replaced": "value"},
        *({"key_path": f"notes.paths[{index}]", "replaced": "value"} for index in range(5)),
    ]
    in_summary = [
        *({**entry, "key_path": f"protocol.{entry['key_path']}"} for entry in in_protocol),
        {"key_path": "code_at_end.git_untracked_files[0]", "replaced": "value"},
        {"key_path": "code_at_end.git_untracked_files[1]", "replaced": "value"},
        {"key_path": "note", "replaced": "value"},
    ]
    by_key_path = {"key": lambda entry: entry["key_path"]}
    assert replaced_strings["protocol.json"] == in_protocol
    assert replaced_strings["selection.json"] == []
    assert sorted(replaced_strings["summary.json"], **by_key_path) == sorted(in_summary, **by_key_path)
    assert replaced_strings[PER_PROBLEM] == [
        {"key_path": RUN_NAME, "replaced": "key"},
        {"key_path": f"{RUN_NAME}.note", "replaced": "value"},
    ]
    for removed_text in (str(tmp_path), "/srv", "notes.md", "preregistration"):
        assert removed_text not in manifest_text
    replaced = f"the listed strings replaced, written as the run writes it and compressed with {GZIP}"
    hows = [entry["how"] for entry in json.loads(manifest_text)["files"]]
    assert hows == [replaced, f"compressed with {GZIP}", replaced, f"decompressed, {replaced}"]


@pytest.mark.parametrize(
    "note_of, untracked_files",
    [
        # listed, but not replaced: the path of the run checkout follows a letter, so no absolute path starts there
        (lambda checkouts: f"x{checkouts.run}/artifacts", []),
        # not listed by the check of section 6, but an absolute path of the work machine
        (lambda checkouts: "read (/srv/data/file.txt)", []),
        # the name of the untracked file is replaced, the path of the run checkout after a letter is not
        (lambda checkouts: f"notes.md beside x{checkouts.run}/artifacts", ["notes.md"]),
        # the home directory after a letter, which holds the user name as well: the copy holds a path, so this check
        # and not that of the user name names it
        (lambda checkouts: f"x{checkouts.home}/.cache", []),
    ],
    ids=[
        "the_run_checkout_after_a_letter",
        "an_absolute_path_in_parentheses",
        "an_untracked_name_and_the_run_checkout_after_a_letter",
        "the_home_directory_after_a_letter",
    ],
)
def test_a_string_that_still_holds_a_path_after_the_replacement_is_refused(
    note_of, untracked_files, run_files, checkouts, tmp_path, capsys
):
    for code in (run_files.protocol["code"], run_files.summary["code_at_end"]):
        code["git_untracked_files"] = untracked_files
    run_files.protocol["note"] = note_of(checkouts)
    run_directory = write_run(tmp_path / "run", run_files)
    assert copy_run_files.main(run_arguments(run_directory, checkouts.results / "runs", checkouts)) == 2
    assert not (checkouts.results / "runs").exists()
    still_holds = "still holds a path or the name of an untracked file after the replacement"
    assert capsys.readouterr().err.splitlines() == [
        f"refused: {RUN_NAME}: protocol.json: the string at note {still_holds}",
        f"refused: {RUN_NAME}: summary.json: the string at protocol.note {still_holds}",
    ]


def test_the_home_directory_at_the_end_of_a_longer_path_becomes_a_tilde_and_not_the_user_name(
    run_files, checkouts, tmp_path
):
    home = checkouts.home
    run_files.protocol["notes"] = {
        "path": f"PATH=/usr/bin:{home}",
        "parenthesis": f"/usr/bin:{home})",
        "comma": f"/a,{home}",
        "below": f"/usr/bin:{home}/notes",
        f"/srv:{home}": "a key",
    }
    run_directory = write_run(tmp_path / "run", run_files)
    destination = checkouts.results / "runs" / RUN_NAME
    assert copy_run_files.main(run_arguments(run_directory, destination.parent, checkouts)) == 0
    committed = json.loads(gzip.decompress((destination / "protocol.json.gz").read_bytes()))
    assert committed["notes"] == {"path": "PATH=~", "parenthesis": "~)", "comma": "~", "below": "notes", "~": "a key"}


@pytest.mark.parametrize(
    "home_directory, note, untracked_files",
    [
        # the name of an untracked file is a component of the home directory, the user name its last component
        ("/home/someone", "/home/someone", ["home"]),
        ("/home/someone", "PATH=/usr/bin:/home/someone", ["home"]),
        ("/home/someone", "cache in (/home/someone)", ["home"]),
        # the name of an untracked file overlaps the home directory
        ("/home/someone", "x/home/someone", ["x/home"]),
        # a path begins inside the home directory, and the string holds the user name outside it only where the
        # replacement drops it: in a part of a path that it does not keep or in the name of an untracked file
        ("/home/c++/someone", "/srv/someone/x x/home/c++/someone", []),
        ("/home/c++/someone", "notes/someone x/home/c++/someone", ["notes/someone"]),
    ],
)
def test_a_replacement_that_leaves_the_user_name_of_the_home_directory_is_refused(
    home_directory, note, untracked_files, run_files, checkouts, tmp_path, capsys, monkeypatch
):
    monkeypatch.setenv("HOME", home_directory)
    for code in (run_files.protocol["code"], run_files.summary["code_at_end"]):
        code["git_untracked_files"] = untracked_files
    run_files.protocol["note"] = note
    run_directory = write_run(tmp_path / "run", run_files)
    assert copy_run_files.main(run_arguments(run_directory, checkouts.results / "runs", checkouts)) == 2
    assert not (checkouts.results / "runs").exists()
    holds = (
        "holds the last component of the home directory, every occurrence of which as a whole name in the string lies"
        " inside the home directory or has a character that the replacement drops"
    )
    assert capsys.readouterr().err.splitlines() == [
        f"refused: {RUN_NAME}: protocol.json: the replacement of the string at note {holds}",
        f"refused: {RUN_NAME}: summary.json: the replacement of the string at protocol.note {holds}",
    ]


def test_a_key_whose_replacement_leaves_the_user_name_is_named_as_a_path(monkeypatch):
    monkeypatch.setenv("HOME", "/home/someone")
    check = copy_run_files.PathCheck([], [{"git_untracked_files": ["home"]}])
    parsed = {"notes": {"/home/someone": "a key that holds the home directory"}}
    with pytest.raises(copy_run_files.Refused) as refusal:
        copy_run_files.committed_copy("protocol.json", json.dumps(parsed).encode(), parsed, check)
    assert str(refusal.value) == (
        "the replacement of the string at notes.<path> holds the last component of the home directory, every"
        " occurrence of which as a whole name in the string lies inside the home directory or has a character that"
        " the replacement drops"
    )


def test_only_a_user_name_that_the_string_held_inside_the_home_directory_or_where_it_is_dropped_counts(monkeypatch):
    monkeypatch.setenv("HOME", "/home/someone")
    check = copy_run_files.PathCheck([], [{"git_untracked_files": ["home"]}])
    # the user name of /srv/someone: lies in a part that the replacement drops: after the replacement of the name home,
    # /srv/someone:/untracked is a path, which becomes untracked
    for text in (
        "/home/someone",
        "x/home/someone:/home/someone",
        "/home/someone/someone.d",
        "/srv/someone:/home/someone",
    ):
        assert check.leaves_the_user_name(text, check.replaced(text)), text
    # the user name outside the home directory, which the copy may hold as the string of the run does; the replacement
    # of /srv/someone keeps it as the last component
    for text in ("/home/someone and someone", "/srv/someone /home/someone", "/home/someone/someone"):
        assert not check.leaves_the_user_name(text, check.replaced(text)), text
    # the replacement holds no user name or holds it only in the texts that the replacement wrote
    assert not check.leaves_the_user_name("/home/someone/x", "x")
    monkeypatch.setenv("HOME", "/home/untracked")
    check = copy_run_files.PathCheck([], [{"git_untracked_files": ["home", "untracked"]}])
    assert check.replaced("/home/untracked") == "untracked file 1/untracked file 2"
    assert not check.leaves_the_user_name("/home/untracked", "untracked file 1/untracked file 2")
    monkeypatch.setenv("HOME", "/")
    assert not copy_run_files.PathCheck([], []).leaves_the_user_name("/someone", "someone")


@pytest.mark.parametrize(
    "home_directory, text, replacement",
    [
        ("/home/c++/someone", "x/home/c++/someone", "x/home/c++someone"),
        ("/home/x+/someone", "a/home/x+/someone", "a/home/x+someone"),
        ("/srv/a~/someone", "x/srv/a~/someone:x", "x/srv/a~someone:x"),
        ("/srv/cafe\u0301/someone", "(x/srv/cafe\u0301/someone)", "(x/srv/cafe\u0301someone)"),
    ],
)
def test_a_path_that_begins_inside_the_home_directory_and_leaves_the_user_name_is_refused(
    home_directory, text, replacement, monkeypatch
):
    # a component of the home directory before the last ends with a character that is not a NAME_CHARACTER, so that
    # an absolute path begins after it, inside the home directory, and is replaced by its last component
    monkeypatch.setenv("HOME", home_directory)
    check = copy_run_files.PathCheck([], [])
    assert check.replaced(text) == replacement
    assert check.leaves_the_user_name(text, replacement)
    parsed = {"note": text}
    with pytest.raises(copy_run_files.Refused) as refusal:
        copy_run_files.committed_copy("protocol.json", json.dumps(parsed).encode(), parsed, check)
    assert str(refusal.value) == (
        "the replacement of the string at note holds the last component of the home directory, every occurrence of"
        " which as a whole name in the string lies inside the home directory or has a character that the replacement"
        " drops"
    )
    # the string held the user name outside the home directory as well
    assert not check.leaves_the_user_name(f"{text} someone", f"{replacement} someone")


@pytest.mark.parametrize(
    "code_records, text, replacement",
    [
        # the string holds the user name outside the home directory only in a part of a path that the replacement
        # drops, /srv/someone/ of /srv/someone/x
        ([], "/srv/someone/x x/home/c++/someone", "x x/home/c++someone"),
        # or only in the name of an untracked file
        (
            [{"git_untracked_files": ["notes/someone"]}],
            "notes/someone x/home/c++/someone",
            "untracked file 1 x/home/c++someone",
        ),
    ],
)
def test_an_occurrence_of_the_user_name_that_the_replacement_drops_does_not_stop_the_refusal(
    code_records, text, replacement, monkeypatch
):
    monkeypatch.setenv("HOME", "/home/c++/someone")
    check = copy_run_files.PathCheck([], code_records)
    assert check.replaced(text) == replacement
    parsed = {"note": text}
    with pytest.raises(copy_run_files.Refused) as refusal:
        copy_run_files.committed_copy("protocol.json", json.dumps(parsed).encode(), parsed, check)
    assert str(refusal.value) == (
        "the replacement of the string at note holds the last component of the home directory, every occurrence of"
        " which as a whole name in the string lies inside the home directory or has a character that the replacement"
        " drops"
    )
    # the replacement keeps the user name as the last component of /srv/x/someone, so that the copy may hold it
    assert not check.leaves_the_user_name("/srv/x/someone x/home/c++/someone", "someone x/home/c++someone")


def test_the_replacement_drops_the_names_of_untracked_files_and_the_parts_of_the_paths_that_it_does_not_keep(
    monkeypatch,
):
    monkeypatch.setenv("HOME", "/home/c++/someone")
    check = copy_run_files.PathCheck([], [{"git_untracked_files": ["notes/someone"]}])
    # the name of the untracked file and the "/" of the path /someone, which begins inside the home directory, after "+"
    assert check.dropped_positions("notes/someone x/home/c++/someone") == {*range(13), 24}
    # the path of the text that the replacement of the name makes ends inside the text "untracked file 1", whose
    # characters have no position in the string; a path with a "/" at its end and one that ends with the home directory
    assert check.dropped_positions("/srv/notes/someone") == set(range(18))
    assert check.dropped_positions("/srv/x/ /home/c++/someone)") == {*range(5), 6, *range(8, 25)}
    assert check.dropped_positions("no path") == set()


def test_an_occurrence_of_the_user_name_that_the_replacement_drops_only_in_part_does_not_stop_the_refusal(
    monkeypatch,
):
    # the name of the untracked file z+a covers the a of a+b and not the rest: one character dropped is enough
    monkeypatch.setenv("HOME", "/home/c++/a+b")
    check = copy_run_files.PathCheck([], [{"git_untracked_files": ["z+a"]}])
    text = "z+a+b x/home/c++/a+b"
    assert check.replaced(text) == "untracked file 1+b x/home/c++a+b"
    assert check.leaves_the_user_name(text, check.replaced(text))
    parsed = {"note": text}
    with pytest.raises(copy_run_files.Refused) as refusal:
        copy_run_files.committed_copy("protocol.json", json.dumps(parsed).encode(), parsed, check)
    assert str(refusal.value) == (
        "the replacement of the string at note holds the last component of the home directory, every occurrence of"
        " which as a whole name in the string lies inside the home directory or has a character that the replacement"
        " drops"
    )


def test_the_replacement_of_a_path_can_make_an_e_mail_address_which_the_copy_keeps(monkeypatch):
    # the example of the help: no e-mail address is replaced, and x@<home directory>/y becomes x@y
    monkeypatch.setenv("HOME", "/home/someone")
    monkeypatch.setattr(copy_run_files, "compressed", lambda data: data)
    check = copy_run_files.PathCheck([], [])
    parsed = {"note": "x@/home/someone/y"}
    committed, _ = copy_run_files.committed_copy("protocol.json", json.dumps(parsed).encode(), parsed, check)
    assert json.loads(committed) == {"note": "x@y"}
    # x@/srv/y, which the check of section 6 does not list, is kept and so refused: it holds the absolute path /srv/y
    parsed = {"note": "x@/srv/y"}
    with pytest.raises(copy_run_files.Refused) as refusal:
        copy_run_files.committed_copy("protocol.json", json.dumps(parsed).encode(), parsed, check)
    assert str(refusal.value) == (
        "the string at note still holds a path or the name of an untracked file after the replacement"
    )


def missing(name):
    return lambda run_directory, checkouts: (run_directory / name).unlink()


def an_existing_destination(run_directory, checkouts):
    (checkouts.results / "runs" / RUN_NAME).mkdir(parents=True)


def two_keys_that_the_replacement_makes_equal(files, checkouts):
    files.protocol["hashes"] = {"module.py": "0" * 64, f"{checkouts.run}/module.py": "1" * 64}


def a_key_that_the_replacement_of_an_untracked_name_makes_equal_to_another(files, checkouts):
    files.protocol["code"]["git_untracked_files"] = ["x"]
    files.protocol["hashes"] = {"x": "0" * 64, "untracked file 1": "1" * 64}


def written_as(name, text):
    return lambda run_directory, checkouts: (run_directory / name).write_text(text)


RUN_REFUSALS = {
    **{f"no_{name}": ({}, None, missing(name), f"{name} is missing") for name in copy_run_files.RUN_FILE_NAMES},
    "no_run_directory": (
        {},
        None,
        lambda run_directory, checkouts: shutil.rmtree(run_directory),
        "the run directory is missing",
    ),
    "an_existing_destination": ({}, None, an_existing_destination, "the destination exists and holds other files"),
    "a_protocol_that_is_not_a_json_file": (
        {},
        None,
        written_as("protocol.json", '{"task_seed": 3,'),
        "protocol.json: it is not a standard JSON file",
    ),
    "a_summary_that_is_not_a_json_file": (
        {},
        None,
        written_as("summary.json", "{'code_at_end': {}}"),
        "summary.json: it is not a standard JSON file",
    ),
    "a_summary_with_nan": (
        {},
        None,
        written_as("summary.json", '{"code_changed_during_run": false, "seconds": NaN}'),
        "summary.json: it is not a standard JSON file",
    ),
    "a_protocol_that_is_a_list": (
        {},
        None,
        written_as("protocol.json", "[3, 3]"),
        "protocol.json: it is not a JSON object",
    ),
    "an_expected_environment_that_is_not_json": (
        {"expected_environment": "{python: 3.12.3}"},
        None,
        None,
        "--expected-environment is not a JSON object",
    ),
    "an_expected_environment_without_a_library": (
        {"expected_environment": {"python": "3.12.3", "torch": "2.14.0+cpu"}},
        None,
        None,
        "--expected-environment gives no version of numpy, scipy, neat_python",
    ),
    "an_expected_environment_without_the_build_entries": (
        {"expected_environment": dict(zip(copy_run_files.LIBRARY_NAMES, ["3.12.3", "2.14.0+cpu", "1", "1", "0.93"]))},
        None,
        None,
        f"--expected-environment gives no value of {', '.join(copy_run_files.BUILD_ENTRIES)}",
    ),
    "expected_arguments_that_are_a_list": (
        {"expected_arguments": ["--steps", "5"]},
        None,
        None,
        "--expected-arguments is not a JSON object",
    ),
    "expected_arguments_that_do_not_define_the_protocol": (
        {"expected_arguments": {"steps": 5, "workers": 4}},
        None,
        None,
        "--expected-arguments names arguments that do not define the protocol: ['workers']",
    ),
    "another_task_seed": (
        {"task_seed": 4},
        None,
        None,
        "protocol.json names task seed 3 and search seed 3, not 4 and 3",
    ),
    "another_search_seed": (
        {"search_seed": 4},
        None,
        None,
        "protocol.json names task seed 3 and search seed 3, not 3 and 4",
    ),
    "two_keys_made_equal": (
        {},
        two_keys_that_the_replacement_makes_equal,
        None,
        "protocol.json: a replacement makes two keys of an object equal",
    ),
    "a_key_made_equal_to_another_by_the_replacement_of_an_untracked_name": (
        {},
        a_key_that_the_replacement_of_an_untracked_name_makes_equal_to_another,
        None,
        "protocol.json: a replacement makes two keys of an object equal",
    ),
    "a_per_problem_file_that_is_not_compressed_json": (
        {},
        None,
        lambda run_directory, checkouts: (run_directory / PER_PROBLEM).write_bytes(b"not gzip"),
        f"{PER_PROBLEM}: it is not a standard JSON file",
    ),
    "a_candidates_file_that_is_not_compressed_json": (
        {},
        None,
        lambda run_directory, checkouts: (run_directory / CANDIDATES).write_bytes(b"not gzip"),
        f"{CANDIDATES}: it is not a standard JSON file",
    ),
    "a_candidates_file_that_is_a_list": (
        {},
        None,
        lambda run_directory, checkouts: (run_directory / CANDIDATES).write_bytes(gzip_of(b"[]")),
        f"{CANDIDATES}: it is not a JSON object",
    ),
    "a_candidates_file_of_another_protocol": (
        {},
        None,
        with_a_candidates_file(protocol_json_sha256="0" * 64),
        f"{CANDIDATES}: protocol_json_sha256 is not the SHA-256 of protocol.json of the run",
    ),
    "a_candidates_file_of_another_selection": (
        {},
        None,
        with_a_candidates_file(selection_json_sha256="0" * 64),
        f"{CANDIDATES}: selection_json_sha256 is not the SHA-256 of selection.json of the run",
    ),
    "a_candidates_file_of_other_rules": (
        {},
        None,
        with_a_candidates_file(rules_pkl_sha256="0" * 64),
        f"{CANDIDATES}: rules_pkl_sha256 is not the SHA-256 of rules.pkl of the run",
    ),
    "a_candidates_file_with_a_sha256_in_capital_letters": (
        {},
        None,
        with_a_candidates_file(selection_json_sha256="A" * 64),
        f"{CANDIDATES}: selection_json_sha256 is not a SHA-256 of 64 lowercase hexadecimal digits",
    ),
    "a_candidates_file_without_the_sha256_of_the_protocol": (
        {},
        None,
        with_a_candidates_file(protocol_json_sha256=None),
        f"{CANDIDATES}: protocol_json_sha256 is not a SHA-256 of 64 lowercase hexadecimal digits",
    ),
    "a_candidates_file_without_the_sha256_of_the_rules": (
        {},
        None,
        with_a_candidates_file(rules_pkl_sha256=None),
        f"{CANDIDATES}: rules_pkl_sha256 is not a SHA-256 of 64 lowercase hexadecimal digits",
    ),
    "a_candidates_file_that_names_the_rules_of_a_run_without_rules_pkl": (
        {},
        None,
        a_candidates_file_that_names_the_rules_of_a_run_without_rules_pkl,
        f"{CANDIDATES}: it names rules_pkl_sha256, but the run directory holds no rules.pkl",
    ),
    "a_candidates_file_with_an_empty_recording_error_without_the_sha256_of_the_rules": (
        {},
        None,
        with_a_candidates_file(recording_error="", rules_pkl_sha256=None),
        f"{CANDIDATES}: rules_pkl_sha256 is not a SHA-256 of 64 lowercase hexadecimal digits",
    ),
    "a_candidates_file_with_a_recording_error_that_is_not_a_text_without_the_sha256_of_the_rules": (
        {},
        None,
        with_a_candidates_file(recording_error=["RuntimeError: the record failed"], rules_pkl_sha256=None),
        f"{CANDIDATES}: rules_pkl_sha256 is not a SHA-256 of 64 lowercase hexadecimal digits",
    ),
    "a_candidates_file_that_records_an_error_and_names_other_rules": (
        {},
        None,
        with_a_candidates_file(recording_error="RuntimeError: the record failed", rules_pkl_sha256="0" * 64),
        f"{CANDIDATES}: rules_pkl_sha256 is not the SHA-256 of rules.pkl of the run",
    ),
    "a_commit_that_the_run_checkout_does_not_hold": (
        {"git_commit": "f" * 40},
        None,
        None,
        "the run checkout does not hold the commit",
    ),
}


@pytest.mark.parametrize(
    "options, change_files, change_directory, reason", RUN_REFUSALS.values(), ids=list(RUN_REFUSALS)
)
def test_each_check_of_the_run_refuses_it_and_names_no_path(
    options, change_files, change_directory, reason, run_files, checkouts, tmp_path, capsys
):
    if change_files is not None:
        change_files(run_files, checkouts)
    run_directory = write_run(tmp_path / "run", run_files)
    if change_directory is not None:
        change_directory(run_directory, checkouts)
    files_before = sorted(checkouts.results.rglob("*"))
    assert copy_run_files.main(run_arguments(run_directory, checkouts.results / "runs", checkouts, **options)) == 2
    assert sorted(checkouts.results.rglob("*")) == files_before
    run_name = f"task_seed_{options.get('task_seed', 3)}_search_seed_{options.get('search_seed', 3)}"
    error = capsys.readouterr().err
    assert f"refused: {run_name}: {reason}\n" in error
    assert str(tmp_path) not in error


def source_file_entry(change):
    def change_files(files, checkouts):
        change(files.protocol["code"]["source_file_sha256"])

    return change_files


def a_build_entry_left_out_whose_expected_value_is_null(files, checkouts):
    # a build entry is recorded with any JSON value, null among them, so a record without it differs from null
    files.protocol["environment"].pop("torch_mkl_version")
    checkouts.expected_environment["torch_mkl_version"] = None


RUN_EXCLUSIONS = {
    "another_commit": (
        {},
        lambda files, checkouts: files.protocol["code"].update(git_commit="0" * 40),
        "protocol.json names commit " + "0" * 40 + ", not {commit}",
    ),
    "changed_tracked_files": (
        {},
        lambda files, checkouts: files.protocol["code"].update(git_changed_tracked_files=["evolve_update_rules.py"]),
        "the run checkout had changed tracked files at the start of the run",
    ),
    "a_source_file_with_another_sha256": (
        {},
        source_file_entry(lambda hashes: hashes.update({"evolve_update_rules.py": "0" * 64})),
        "code.source_file_sha256 names files that the commit does not hold or holds with another SHA-256: 1",
    ),
    "a_source_file_that_the_commit_does_not_hold": (
        {},
        source_file_entry(lambda hashes: hashes.update({"module_added_later.py": "0" * 64})),
        "code.source_file_sha256 names files that the commit does not hold or holds with another SHA-256: 1",
    ),
    "code_changed_during_the_run": (
        {},
        lambda files, checkouts: files.summary.update(code_changed_during_run=True),
        "summary.json does not record that the code stayed unchanged during the run",
    ),
    "no_record_of_a_code_change": (
        {},
        lambda files, checkouts: files.summary.pop("code_changed_during_run"),
        "summary.json does not record that the code stayed unchanged during the run",
    ),
    "code_differences": (
        {},
        lambda files, checkouts: files.summary.update(code_differences=["evolve_update_rules.py"]),
        "summary.json does not record that the code stayed unchanged during the run",
    ),
    "another_config_file": (
        {},
        lambda files, checkouts: files.protocol["code"].update(config_file_sha256="0" * 64),
        "code.config_file_sha256 is not the SHA-256 of neat-config-update-rules at the commit",
    ),
    "another_value_of_a_build_entry": (
        {},
        lambda files, checkouts: files.protocol["environment"].update(torch_blas_info="another BLAS"),
        "protocol.json records other values than the expected ones of the build entries: torch_blas_info",
    ),
    "no_value_of_a_build_entry": (
        {},
        lambda files, checkouts: files.protocol["environment"].pop("numpy_blas_version"),
        "protocol.json records other values than the expected ones of the build entries: numpy_blas_version",
    ),
    "no_value_of_a_build_entry_whose_expected_value_is_null": (
        {},
        a_build_entry_left_out_whose_expected_value_is_null,
        "protocol.json records other values than the expected ones of the build entries: torch_mkl_version",
    ),
    "another_environment_variable_that_chooses_instruction_sets": (
        {},
        lambda files, checkouts: files.protocol["environment"]["instruction_set_variables"].update(MKL_CBWR="AVX2"),
        "protocol.json records other values than the expected ones of the build entries: instruction_set_variables",
    ),
    "another_version_of_a_library": (
        {},
        lambda files, checkouts: files.protocol["environment"].update(torch="0.0.1+cpu"),
        "protocol.json records other versions than the expected ones of: torch",
    ),
    "no_version_of_a_library": (
        {},
        lambda files, checkouts: files.protocol["environment"].pop("scipy"),
        "protocol.json records other versions than the expected ones of: scipy",
    ),
    "another_value_of_an_argument_that_defines_the_protocol": (
        {},
        lambda files, checkouts: files.protocol["arguments"].update(steps=29),
        "protocol.json records other values than the expected ones of the arguments that define the protocol: steps",
    ),
    "an_argument_without_an_expected_value": (
        {},
        lambda files, checkouts: files.protocol["arguments"].update(added_later=1),
        "protocol.json records other values than the expected ones of the arguments that define the protocol:"
        " added_later",
    ),
    "an_argument_that_the_protocol_does_not_record": (
        {},
        lambda files, checkouts: files.protocol["arguments"].pop("population_size"),
        "protocol.json records other values than the expected ones of the arguments that define the protocol:"
        " population_size",
    ),
}


@pytest.mark.parametrize("options, change_files, reason", RUN_EXCLUSIONS.values(), ids=list(RUN_EXCLUSIONS))
def test_a_run_that_the_exclusion_rule_excludes_is_not_copied(
    options, change_files, reason, run_files, checkouts, tmp_path, capsys
):
    if change_files is not None:
        change_files(run_files, checkouts)
    run_directory = write_run(tmp_path / "run", run_files)
    assert copy_run_files.main(run_arguments(run_directory, checkouts.results / "runs", checkouts, **options)) == 3
    assert list(checkouts.results.iterdir()) == []
    error = capsys.readouterr().err
    assert f"excluded: {RUN_NAME}: {reason.format(commit=checkouts.commit)}\n" in error
    assert str(tmp_path) not in error


def test_a_run_that_is_excluded_and_refused_at_once_ends_as_excluded_so_that_it_is_made_again(
    run_files, checkouts, tmp_path, capsys
):
    run_files.protocol["code"]["git_changed_tracked_files"] = ["evolve_update_rules.py"]
    run_directory = write_run(tmp_path / "run", run_files)
    (run_directory / PER_PROBLEM).write_bytes(b"not gzip")
    assert copy_run_files.main(run_arguments(run_directory, checkouts.results / "runs", checkouts)) == 3
    assert list(checkouts.results.iterdir()) == []
    error = capsys.readouterr().err.splitlines()
    assert f"excluded: {RUN_NAME}: the run checkout had changed tracked files at the start of the run" in error
    assert f"refused: {RUN_NAME}: {PER_PROBLEM}: it is not a standard JSON file" in error


def test_the_platform_and_the_arguments_that_do_not_define_the_protocol_may_differ(run_files, checkouts, tmp_path):
    run_files.protocol["environment"]["platform"] = "Linux-another-machine"
    run_files.protocol["arguments"].update(workers=7, random_seed=11, generations=3)
    run_directory = write_run(tmp_path / "run", run_files)
    assert copy_run_files.main(run_arguments(run_directory, checkouts.results / "runs", checkouts)) == 0


def test_the_entries_of_the_processor_and_the_thread_counts_may_differ_and_a_build_entry_may_be_null(
    run_files, checkouts, tmp_path
):
    environment = run_files.protocol["environment"]
    environment.update(torch_cpu_capability="another capability", cpu_instruction_set_flags=["another flag"])
    environment.update(cpu_model="another processor", thread_count_variables={"OMP_NUM_THREADS": "7"})
    environment["torch_mkl_version"] = None
    expected_environment = {**checkouts.expected_environment, "torch_mkl_version": None}
    run_directory = write_run(tmp_path / "run", run_files)
    options = {"expected_environment": expected_environment}
    assert copy_run_files.main(run_arguments(run_directory, checkouts.results / "runs", checkouts, **options)) == 0


@pytest.mark.parametrize("build_entry", copy_run_files.BUILD_ENTRIES)
def test_an_expected_environment_without_a_build_entry_is_refused(build_entry, run_files, checkouts, tmp_path, capsys):
    expected_environment = {
        name: value for name, value in checkouts.expected_environment.items() if name != build_entry
    }
    run_directory = write_run(tmp_path / "run", run_files)
    options = {"expected_environment": expected_environment}
    assert copy_run_files.main(run_arguments(run_directory, checkouts.results / "runs", checkouts, **options)) == 2
    assert capsys.readouterr().err == f"refused: {RUN_NAME}: --expected-environment gives no value of {build_entry}\n"
    assert not (checkouts.results / "runs").exists()


def test_the_names_of_the_libraries_and_of_the_arguments_are_those_of_the_summary_script():
    summarize_update_rule_runs = load_script("summarize_update_rule_runs")
    assert copy_run_files.LIBRARY_NAMES == summarize_update_rule_runs.LIBRARY_NAMES
    assert set(copy_run_files.ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL) == set(
        summarize_update_rule_runs.ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL
    )


def test_the_build_entries_are_the_compared_entries_of_the_summary_script_without_those_of_the_processor():
    summarize_update_rule_runs = load_script("summarize_update_rule_runs")
    assert copy_run_files.BUILD_ENTRIES == tuple(
        name
        for name in summarize_update_rule_runs.ENVIRONMENT_ENTRIES_COMPARED
        if name not in summarize_update_rule_runs.PROCESSOR_ENTRIES
    )


def test_the_config_file_is_the_default_neat_config_of_the_runs():
    import evolve_update_rules

    relative_path = os.path.relpath(evolve_update_rules.DEFAULT_CONFIG_FILE, evolve_update_rules.REPOSITORY_DIRECTORY)
    assert copy_run_files.CONFIG_FILE == relative_path


# --------------------------------------------------------------------------------------------------
# Names of untracked files: whole names only (section 6)
# --------------------------------------------------------------------------------------------------
@pytest.fixture
def path_check(tmp_path, monkeypatch) -> Callable:
    """The check of section 6 for untracked names alone, with a home directory that no string of the tests holds."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return lambda *names: copy_run_files.PathCheck([], [{"git_untracked_files": list(names)}])


@pytest.mark.parametrize(
    "text, replacement",
    [
        ("a", "untracked file 1"),
        ("log", "untracked file 2"),
        ("x", "untracked file 4"),
        ("max(x, 0)", "max(untracked file 4, 0)"),
        ("/repo/notes.md", "untracked file 3"),
        ("notes.md)", "untracked file 3)"),
        ("a log of x", "untracked file 1 untracked file 2 of untracked file 4"),
        ("learning_rate", None),
        ("training_area_log_ratio", None),
        ("notes.md.orig", None),
        ("x-ray", None),
        ("log2", None),
        ("max_x", None),
    ],
)
def test_an_untracked_name_is_found_and_replaced_only_as_a_whole_name(path_check, text, replacement):
    # the positions in the sorted names: a 1, log 2, notes.md 3, x 4
    check = path_check("x", "notes.md", "log", "a")
    assert check.is_listed(text) == (replacement is not None)
    if replacement is not None:
        assert check.replaced(text) == replacement
        assert not check.holds_a_path(replacement, replaced=True)


@pytest.mark.parametrize(
    "path, replacement",
    [
        ("/home/alice", "~"),
        ("/home/alice/", "~"),
        ("/home/alice)", "~)"),
        ("/home/alice:", "~:"),
        ("/home/alicebob", "alicebob"),
        ("/home/alice.d", "alice.d"),
        ("/home/alice-old", "alice-old"),
        ("/home/alice_old", "alice_old"),
        ("/home/alice/notes", "notes"),
        ("/srv/alice", "alice"),
        ("/srv/alice/", "alice"),
        ("/home/alice)/notes", "notes"),
        ("/", ""),
        # the home directory at the end of a path that begins before it: the last component would be the user name
        ("/usr/bin:/home/alice", "~"),
        ("/usr/bin:/home/alice)", "~)"),
        ("/usr/bin:/home/alice:", "~:"),
        ("/usr/bin:/home/alice/", "~"),
        ("/a,/home/alice", "~"),
        ("/a;/home/alice", "~"),
        ("/mnt/home/alice", "~"),
        ("/home/alice/home/alice", "~"),
        ("/usr/bin:/home/alicebob", "alicebob"),
        ("/usr/bin:/home/alice:/usr/local/bin", "bin"),
        ("/usr/bin:/home/alice)/notes", "notes"),
    ],
)
def test_the_home_directory_becomes_a_tilde_only_where_its_name_ends(path, replacement, monkeypatch):
    monkeypatch.setenv("HOME", "/home/alice")
    assert copy_run_files.PathCheck([], []).last_component(path) == replacement


def test_no_path_becomes_a_tilde_when_the_home_directory_is_the_root(monkeypatch):
    monkeypatch.setenv("HOME", "/")
    check = copy_run_files.PathCheck([], [])
    assert [check.last_component(path) for path in ("/", "/:x", "/srv/", "/a:/")] == ["", ":x", "srv", "a:"]


def test_a_longer_untracked_name_is_replaced_before_a_name_that_begins_it(path_check):
    # a whole name can end where a longer name goes on: the longer name is tried first at each position
    check = path_check("notes", "notes (old).md")
    replacements = {
        "notes (old).md": "untracked file 2",
        "notes": "untracked file 1",
        "notes and notes (old).md": "untracked file 1 and untracked file 2",
        "notes (new).md": "untracked file 1 (new).md",
    }
    for text, replacement in replacements.items():
        assert (check.is_listed(text), check.replaced(text)) == (True, replacement)


def test_an_untracked_name_that_ends_a_longer_one_is_not_replaced_inside_it(path_check):
    check = path_check("notes.md", "dir/notes.md")
    replacements = {
        "dir/notes.md": "untracked file 1",
        "/repo/dir/notes.md": "untracked file 1",
        "other/notes.md": "other/untracked file 2",
        "adir/notes.md": "adir/untracked file 2",
        "notes.md and dir/notes.md": "untracked file 2 and untracked file 1",
    }
    for text, replacement in replacements.items():
        assert (check.is_listed(text), check.replaced(text)) == (True, replacement)
    assert not check.is_listed("dir/notes.md.orig")


def test_the_check_of_a_copy_leaves_out_the_texts_that_the_replacement_wrote_and_nothing_else(path_check):
    check = path_check("file", "untracked", "1")
    for text in ("untracked file 2", "an untracked file 3 of untracked file 1"):
        assert check.is_listed(text) and not check.is_listed(text, replaced=True)
    for text in ("untracked file 2 and file", "untracked file", "the untracked file 1x", "1 untracked file 2"):
        assert check.is_listed(text, replaced=True)


def test_the_names_file_untracked_and_12_are_replaced_as_whole_names_and_the_copy_passes_the_check(
    run_files, checkouts, tmp_path
):
    # the sorted names of both lists: 12 1, file 2, untracked 3
    run_files.protocol["code"]["git_untracked_files"] = ["file", "untracked"]
    run_files.summary["code_at_end"]["git_untracked_files"] = ["12"]
    values = ["file", "untracked", "an untracked file", "population 12", "profile", "untracked_files", "file12", "12.5"]
    run_files.protocol["notes"] = {"file": "a key that is a name", "values": values}
    replaced_by = {
        "file": "untracked file 2",
        "untracked": "untracked file 3",
        "12": "untracked file 1",
        "an untracked file": "an untracked file 3 untracked file 2",
        "population 12": "population untracked file 1",
    }
    run_directory = write_run(tmp_path / "run", run_files)
    destination = checkouts.results / "runs" / RUN_NAME
    assert copy_run_files.main(run_arguments(run_directory, destination.parent, checkouts)) == 0
    for name in ("protocol.json", "summary.json"):
        committed = json.loads(gzip.decompress((destination / f"{name}.gz").read_bytes()))
        assert committed == with_whole_strings_replaced(json.loads((run_directory / name).read_bytes()), replaced_by)
    manifest = json.loads((destination / "manifest.json").read_text())
    in_protocol = [entry["key_path"] for entry in manifest["files"][0]["replaced_strings"]]
    assert in_protocol == [
        "code.git_untracked_files[0]",
        "code.git_untracked_files[1]",
        "notes.untracked file 2",
        *(f"notes.values[{index}]" for index in range(4)),
    ]


def test_a_destination_that_holds_the_files_of_the_copy_already_is_accepted(run_files, checkouts, tmp_path, capsys):
    run_directory = write_run(tmp_path / "run", run_files)
    destination = checkouts.results / "runs" / RUN_NAME
    assert copy_run_files.main(run_arguments(run_directory, destination.parent, checkouts)) == 0
    files_before = {path.name: path.read_bytes() for path in destination.iterdir()}
    capsys.readouterr()
    # as after a stop of the driver between the copy and the commit of the end of the attempt
    assert copy_run_files.main(run_arguments(run_directory, destination.parent, checkouts)) == 0
    assert {path.name: path.read_bytes() for path in destination.iterdir()} == files_before
    output = capsys.readouterr().out
    assert (
        output == f"the destination holds already {RUN_NAME}: {', '.join(sorted(files_before))}; 0 strings replaced\n"
    )


def test_a_copy_that_fails_while_it_writes_leaves_no_destination(run_files, checkouts, tmp_path, monkeypatch):
    run_directory = write_run(tmp_path / "run", run_files)
    destination = checkouts.results / "runs" / RUN_NAME
    real_write_bytes = Path.write_bytes
    written = []

    def write_bytes_until_the_disk_is_full(path, data):
        if written:
            raise OSError(errno.ENOSPC, "No space left on device")
        written.append(path.name)
        return real_write_bytes(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", write_bytes_until_the_disk_is_full)
        with pytest.raises(OSError, match="No space left on device"):
            copy_run_files.main(run_arguments(run_directory, destination.parent, checkouts))
    assert written and not destination.exists()
    # the copy made again removes what the first one left beside the destination
    assert copy_run_files.main(run_arguments(run_directory, destination.parent, checkouts)) == 0
    assert [path.name for path in destination.parent.iterdir()] == [RUN_NAME]
    assert (destination / "manifest.json").is_file()


def test_the_options_of_the_environment_variable_gzip_do_not_change_the_copies(
    run_files, checkouts, tmp_path, monkeypatch
):
    run_directory = write_run(tmp_path / "run", run_files)
    destination = checkouts.results / "runs" / RUN_NAME
    monkeypatch.setenv("GZIP", "--rsyncable")
    assert copy_run_files.main(run_arguments(run_directory, destination.parent, checkouts)) == 0
    for name in copy_run_files.JSON_FILE_NAMES:
        assert (destination / f"{name}.gz").read_bytes() == gzip_of((run_directory / name).read_bytes())


# --------------------------------------------------------------------------------------------------
# The restore of the files of a run from their copy (section 6)
# --------------------------------------------------------------------------------------------------
@pytest.fixture
def copied_run(run_files, checkouts, tmp_path):
    """The directory of the small run in the clean run checkout and its copy."""
    run_directory = write_run(tmp_path / "run", run_files)
    assert copy_run_files.main(run_arguments(run_directory, checkouts.results / "runs", checkouts)) == 0
    return run_directory, checkouts.results / "runs" / RUN_NAME


def test_a_restored_copy_is_the_run_for_the_summary_script(copied_run, tmp_path, capsys):
    run_directory, copy = copied_run
    restored = tmp_path / "analysis" / RUN_NAME
    capsys.readouterr()
    assert copy_run_files.main(["restore", str(copy), str(restored)]) == 0
    assert capsys.readouterr().out == f"restored {RUN_NAME}: {', '.join(copy_run_files.RUN_FILE_NAMES)}\n"
    assert [path.name for path in restored.parent.iterdir()] == [RUN_NAME]
    assert sorted(path.name for path in restored.iterdir()) == sorted(copy_run_files.RUN_FILE_NAMES)
    for name in copy_run_files.RUN_FILE_NAMES:
        assert (restored / name).read_bytes() == (run_directory / name).read_bytes()
    summarize_update_rule_runs = load_script("summarize_update_rule_runs")
    extracts = [
        summarize_update_rule_runs.extract_run(*summarize_update_rule_runs.read_run(directory))
        for directory in (restored, run_directory)
    ]
    assert extracts[0] == extracts[1]


def with_the_manifest_changed(change_manifest):
    def change(copy, restored):
        manifest = json.loads((copy / "manifest.json").read_text())
        change_manifest(manifest)
        (copy / "manifest.json").write_text(json.dumps(manifest, indent=1))

    return change


def written_in_the_copy_and_its_manifest(name, data):
    def change_manifest(manifest):
        for entry in manifest["files"]:
            if entry["committed"] == name:
                entry.update(committed_sha256=sha256(data), committed_bytes=len(data))

    def change(copy, restored):
        (copy / name).write_bytes(data)
        with_the_manifest_changed(change_manifest)(copy, restored)

    return change


RESTORE_REFUSALS = {
    "no_manifest": (
        lambda copy, restored: (copy / "manifest.json").unlink(),
        "the copy holds no manifest.json that can be read",
    ),
    "a_manifest_that_is_not_a_json_file": (
        lambda copy, restored: (copy / "manifest.json").write_text('{"run": '),
        "manifest.json is not a standard JSON file",
    ),
    "a_manifest_without_a_file_of_the_run": (
        with_the_manifest_changed(lambda manifest: manifest["files"].pop()),
        "manifest.json is not the manifest of a copy of a run",
    ),
    "a_manifest_that_names_a_file_outside_the_copy": (
        with_the_manifest_changed(lambda manifest: manifest["files"][0].update(committed="../protocol.json.gz")),
        "manifest.json is not the manifest of a copy of a run",
    ),
    "a_candidates_file_that_the_manifest_does_not_list": (
        lambda copy, restored: (copy / CANDIDATES).write_bytes(gzip_of(b"{}")),
        f"the copy holds {CANDIDATES}, which manifest.json does not list",
    ),
    "a_manifest_that_lists_a_file_twice": (
        with_the_manifest_changed(lambda manifest: manifest["files"].append(dict(manifest["files"][0]))),
        "manifest.json is not the manifest of a copy of a run",
    ),
    "a_manifest_that_lists_a_file_that_is_not_copied": (
        with_the_manifest_changed(
            lambda manifest: manifest["files"].append({**manifest["files"][0], "original": "rules.pkl"})
        ),
        "manifest.json is not the manifest of a copy of a run",
    ),
    "a_file_that_the_manifest_does_not_list": (
        lambda copy, restored: (copy / "rules.pkl").write_bytes(b"the rules of the run"),
        "the copy holds rules.pkl, which manifest.json does not list",
    ),
    "a_missing_file": (
        lambda copy, restored: (copy / "summary.json.gz").unlink(),
        "summary.json.gz is missing from the copy or cannot be read",
    ),
    "a_file_with_other_bytes": (
        lambda copy, restored: (copy / "selection.json.gz").write_bytes(gzip_of(b"{}")),
        "the SHA-256 or the size of selection.json.gz is not the one that manifest.json gives",
    ),
    "a_manifest_with_another_size": (
        with_the_manifest_changed(lambda manifest: manifest["files"][3].update(committed_bytes=1)),
        f"the SHA-256 or the size of {PER_PROBLEM} is not the one that manifest.json gives",
    ),
    "a_file_that_does_not_decompress": (
        written_in_the_copy_and_its_manifest("protocol.json.gz", b"not gzip"),
        "protocol.json.gz does not decompress",
    ),
    "a_file_that_is_not_the_original": (
        written_in_the_copy_and_its_manifest("selection.json.gz", gzip_of(b"{}")),
        "the restored selection.json is not the original that manifest.json describes",
    ),
    "an_existing_run_directory": (
        lambda copy, restored: restored.mkdir(parents=True),
        "the run directory exists",
    ),
}


@pytest.mark.parametrize("change, reason", RESTORE_REFUSALS.values(), ids=list(RESTORE_REFUSALS))
def test_each_check_of_the_restore_refuses_it_and_writes_nothing(change, reason, copied_run, tmp_path, capsys):
    _, copy = copied_run
    restored = tmp_path / "analysis" / RUN_NAME
    change(copy, restored)
    files_before = sorted((tmp_path / "analysis").rglob("*"))
    capsys.readouterr()
    assert copy_run_files.main(["restore", str(copy), str(restored)]) == 2
    assert sorted((tmp_path / "analysis").rglob("*")) == files_before
    error = capsys.readouterr().err
    assert error == f"refused: {reason}\n"


def test_the_restore_of_a_copy_with_replaced_strings_names_their_key_paths(run_files, checkouts, tmp_path, capsys):
    run_files.protocol["code"]["git_untracked_files"] = ["notes.md"]
    run_directory = write_run(tmp_path / "run", run_files)
    copy = checkouts.results / "runs" / RUN_NAME
    assert copy_run_files.main(run_arguments(run_directory, copy.parent, checkouts)) == 0
    restored = tmp_path / "analysis" / RUN_NAME
    capsys.readouterr()
    assert copy_run_files.main(["restore", str(copy), str(restored)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "protocol.json: the copy replaced the strings at code.git_untracked_files[0]",
        "summary.json: the copy replaced the strings at protocol.code.git_untracked_files[0]",
        f"restored {RUN_NAME}: {', '.join(copy_run_files.RUN_FILE_NAMES)}",
    ]
    for name in ("selection.json", PER_PROBLEM):
        assert (restored / name).read_bytes() == (run_directory / name).read_bytes()
    for name in ("protocol.json", "summary.json"):
        assert (restored / name).read_bytes() == gzip.decompress((copy / f"{name}.gz").read_bytes())
        original = json.loads((run_directory / name).read_bytes())
        assert json.loads((restored / name).read_bytes()) == with_whole_strings_replaced(
            original, {"notes.md": "untracked file 1"}
        )
    load_script("summarize_update_rule_runs").read_run(restored)


# --------------------------------------------------------------------------------------------------
# The copy of the output of the gate
# --------------------------------------------------------------------------------------------------
GATE_ARGUMENTS = {"task_seeds": [100, 101], "held_out_problems": 8}


def gate_output(output: str, checkouts: Checkouts) -> Dict:
    """A made-up output of scripts/check_problem_families.py with every key of its OUTPUT_KEYS, made in the clean run
    checkout with the expected environment and arguments."""
    code = {
        "git_commit": checkouts.commit,
        "git_changed_tracked_files": [],
        "git_untracked_files": [],
        "source_file_sha256": {
            "evolve_update_rules.py": sha256((checkouts.run / "evolve_update_rules.py").read_bytes())
        },
        "config_file_sha256": sha256((checkouts.run / copy_run_files.CONFIG_FILE).read_bytes()),
    }
    processor = {"torch_cpu_capability": "AVX2", "cpu_instruction_set_flags": ["avx2"], "cpu_model": "a processor"}
    return {
        "arguments": {**GATE_ARGUMENTS, "output": output, "workers": 2},
        "code": code,
        "code_at_end": json.loads(json.dumps(code)),
        "code_changed_during_run": False,
        "code_differences": [],
        "environment": {**checkouts.expected_environment, **processor, "platform": "Linux-the-gate-machine"},
        "thresholds": {"ranking": 0.5},
        "problem_sets": {"100": {"held_out": ["least_squares"]}},
        "results": {"100": {"least_squares": {"verdict": "eligible"}}},
        "eligible_training_families": ["least_squares"],
        "eligible_held_out_families": [],
        "seconds": 12.5,
    }


def test_the_keys_of_a_finished_gate_output_are_those_of_the_gate(checkouts):
    check_problem_families = load_script("check_problem_families")
    assert copy_run_files.GATE_OUTPUT_KEYS == tuple(check_problem_families.OUTPUT_KEYS)
    assert sorted(gate_output("", checkouts)) == sorted(copy_run_files.GATE_OUTPUT_KEYS)


def gate_arguments(original, copy, checkouts, expected_arguments=GATE_ARGUMENTS, **options):
    options = {
        "git_commit": checkouts.commit,
        "expected_environment": checkouts.expected_environment,
        "expected_arguments": expected_arguments,
        "run_checkout": checkouts.run,
        "results_checkout": checkouts.results,
        **options,
    }
    arguments = ["gate", str(original), str(copy)]
    for name, value in options.items():
        written = json.dumps(value) if isinstance(value, (dict, list)) else str(value)
        arguments += [f"--{name.replace('_', '-')}", written]
    return arguments


def test_the_output_of_the_gate_is_copied_with_the_file_name_as_its_output(checkouts, tmp_path, capsys):
    output = f"{checkouts.run}/artifacts/benchmark/check_problem_families.json"
    original = tmp_path / "check_problem_families.json"
    original.write_text(json.dumps(gate_output(output, checkouts), indent=1))
    original_bytes = original.read_bytes()
    copy = checkouts.results / "results" / "benchmark" / "check_problem_families.json"
    assert copy_run_files.main(gate_arguments(original, copy, checkouts)) == 0
    expected = original_bytes.decode().replace(json.dumps(output), json.dumps("check_problem_families.json"))
    assert copy.read_bytes() == expected.encode()
    assert json.loads(copy.read_bytes()) == gate_output("check_problem_families.json", checkouts)
    assert original.read_bytes() == original_bytes
    copy_bytes = copy.read_bytes()
    assert capsys.readouterr().out.splitlines() == [
        f"original: SHA-256 {sha256(original_bytes)}, {len(original_bytes)} bytes",
        f"copy: SHA-256 {sha256(copy_bytes)}, {len(copy_bytes)} bytes",
        "replaced arguments.output by the file name",
    ]


def note(text_of):
    return lambda gate, checkouts: gate["results"]["100"].update(note=text_of(checkouts))


HOLDS_A_PATH = "of the copy holds a path or the name of an untracked file"
GATE_REFUSALS = {
    "an_existing_copy": (None, None, "the copy exists"),
    "a_copy_with_another_file_name": (None, None, "the file name of the copy is not check_problem_families.json"),
    "an_original_that_is_not_a_json_file": (
        None,
        lambda text: text[: len(text) // 2],
        "it is not a standard JSON file",
    ),
    "an_original_with_nan": (
        None,
        lambda text: text.replace('"seconds": 12.5', '"seconds": NaN'),
        "it is not a standard JSON file",
    ),
    "an_output_without_a_key_of_output_keys": (
        lambda gate, checkouts: gate.pop("eligible_held_out_families"),
        None,
        "it is not the output of a finished gate run; it lacks eligible_held_out_families",
    ),
    "no_arguments_output": (
        lambda gate, checkouts: gate["arguments"].pop("output"),
        None,
        "it holds no arguments.output",
    ),
    "the_value_of_arguments_output_twice": (
        lambda gate, checkouts: gate["results"]["100"].update(note=gate["arguments"]["output"]),
        None,
        "the value of arguments.output occurs 2 times in its bytes",
    ),
    "another_string_that_begins_with_a_slash": (
        note(lambda checkouts: "/usr/lib/python3/site.py"),
        None,
        f"the string at results.100.note {HOLDS_A_PATH}",
    ),
    "the_path_of_the_run_checkout": (
        note(lambda checkouts: f"ran in {checkouts.run}"),
        None,
        f"the string at results.100.note {HOLDS_A_PATH}",
    ),
    "the_path_of_the_results_checkout": (
        note(lambda checkouts: f"copied to {checkouts.results}"),
        None,
        f"the string at results.100.note {HOLDS_A_PATH}",
    ),
    "the_path_of_the_home_directory": (
        note(lambda checkouts: f"cache in {checkouts.home}/.cache"),
        None,
        f"the string at results.100.note {HOLDS_A_PATH}",
    ),
    # after a letter, where no absolute path starts, only the paths of the checkouts and of the home directory show
    "the_path_of_the_run_checkout_after_a_letter": (
        note(lambda checkouts: f"x{checkouts.run}/artifacts"),
        None,
        f"the string at results.100.note {HOLDS_A_PATH}",
    ),
    "the_path_of_the_results_checkout_after_a_letter": (
        note(lambda checkouts: f"x{checkouts.results}/results"),
        None,
        f"the string at results.100.note {HOLDS_A_PATH}",
    ),
    "the_path_of_the_home_directory_after_a_letter": (
        note(lambda checkouts: f"x{checkouts.home}/.cache"),
        None,
        f"the string at results.100.note {HOLDS_A_PATH}",
    ),
    "an_untracked_name_in_a_value": (
        lambda gate, checkouts: gate["code_at_end"].update(git_untracked_files=["notes.md"]),
        None,
        f"the string at code_at_end.git_untracked_files[0] {HOLDS_A_PATH}",
    ),
    "an_untracked_name_in_a_key": (
        lambda gate, checkouts: (
            gate["arguments"].update({"notes.md": True}),
            gate["code"].update(git_untracked_files=["notes.md"]),
        ),
        None,
        f"the string at arguments.<path> {HOLDS_A_PATH}",
    ),
    "an_absolute_path_in_parentheses": (
        note(lambda checkouts: "read (/srv/data/file.txt)"),
        None,
        f"the string at results.100.note {HOLDS_A_PATH}",
    ),
    # the value is written with an escaped slash, so its encoding occurs once: at the end of another string
    "an_output_whose_encoding_ends_another_string": (
        lambda gate, checkouts: (
            gate["arguments"].update(output="placeholder a"),
            gate["results"]["100"].update(note="placeholder b"),
        ),
        lambda text: text.replace('"placeholder a"', r'"out\/check.json"').replace(
            '"placeholder b"', r'"q\"out/check.json"'
        ),
        "the copy differs from the original in more than arguments.output",
    ),
}


@pytest.mark.parametrize("change_gate, change_text, reason", GATE_REFUSALS.values(), ids=list(GATE_REFUSALS))
def test_each_check_of_the_gate_output_refuses_the_copy_and_names_no_path(
    change_gate, change_text, reason, checkouts, tmp_path, capsys
):
    gate = gate_output("artifacts/benchmark/check_problem_families.json", checkouts)
    if change_gate is not None:
        change_gate(gate, checkouts)
    text = json.dumps(gate, indent=1)
    original = tmp_path / "check_problem_families.json"
    original.write_text(change_text(text) if change_text is not None else text)
    file_name = "other.json" if reason.startswith("the file name") else "check_problem_families.json"
    copy = checkouts.results / file_name
    if reason == "the copy exists":
        copy.write_text("an earlier copy")
    # the arguments of the changed output are the expected ones, so that it is not excluded
    expected_arguments = {
        name: value
        for name, value in gate["arguments"].items()
        if name not in copy_run_files.GATE_ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL
    }
    assert copy_run_files.main(gate_arguments(original, copy, checkouts, expected_arguments)) == 2
    assert copy.exists() == (reason == "the copy exists")
    error = capsys.readouterr().err
    assert f"refused: the gate output: {reason}\n" in error
    assert "excluded" not in error
    for path_text in (str(tmp_path), "/srv", "/usr", "notes.md"):
        assert path_text not in error


@pytest.mark.parametrize(
    "original_of",
    [
        lambda tmp_path: tmp_path / "missing.json",
        lambda tmp_path: tmp_path,
    ],
    ids=["a_missing_original", "a_directory"],
)
def test_an_original_that_cannot_be_read_is_refused_without_a_traceback(original_of, checkouts, tmp_path, capsys):
    copy = checkouts.results / "check_problem_families.json"
    assert copy_run_files.main(gate_arguments(original_of(tmp_path), copy, checkouts)) == 2
    assert not copy.exists()
    assert capsys.readouterr().err == "refused: the gate output: the original cannot be read\n"


def test_an_original_without_the_permission_to_read_it_is_refused(checkouts, tmp_path, capsys, monkeypatch):
    original = tmp_path / "check_problem_families.json"
    original.write_text(json.dumps(gate_output("output.json", checkouts)))
    real_read_bytes = Path.read_bytes

    # the tests may run as root, whom a mode does not keep from reading a file
    def read_bytes_without_permission(path):
        if path == original:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes_without_permission)
    copy = checkouts.results / "check_problem_families.json"
    assert copy_run_files.main(gate_arguments(original, copy, checkouts)) == 2
    assert capsys.readouterr().err == "refused: the gate output: the original cannot be read\n"


GATE_EXCLUSIONS = {
    "another_commit": (
        lambda gate, checkouts: gate["code"].update(git_commit="0" * 40),
        "it names commit " + "0" * 40 + ", not {commit}",
    ),
    "changed_tracked_files": (
        lambda gate, checkouts: gate["code"].update(git_changed_tracked_files=["evolve_update_rules.py"]),
        "the run checkout had changed tracked files at the start of the run",
    ),
    "a_source_file_with_another_sha256": (
        lambda gate, checkouts: gate["code"]["source_file_sha256"].update({"evolve_update_rules.py": "0" * 64}),
        "code.source_file_sha256 names files that the commit does not hold or holds with another SHA-256: 1",
    ),
    "another_config_file": (
        lambda gate, checkouts: gate["code"].update(config_file_sha256="0" * 64),
        "code.config_file_sha256 is not the SHA-256 of neat-config-update-rules at the commit",
    ),
    "code_changed_during_the_run": (
        lambda gate, checkouts: gate.update(code_changed_during_run=True),
        "it does not record that the code stayed unchanged during the run",
    ),
    "code_differences": (
        lambda gate, checkouts: gate.update(code_differences=["evolve_update_rules.py"]),
        "it does not record that the code stayed unchanged during the run",
    ),
    "another_version_of_a_library": (
        lambda gate, checkouts: gate["environment"].update(torch="0.0.1+cpu"),
        "it records other versions than the expected ones of: torch",
    ),
    "another_value_of_a_build_entry": (
        lambda gate, checkouts: gate["environment"].update(neat_python_commit="0" * 40),
        "it records other values than the expected ones of the build entries: neat_python_commit",
    ),
    "another_value_of_an_argument": (
        lambda gate, checkouts: gate["arguments"].update(held_out_problems=4),
        "it records other values than the expected ones of the arguments that define the protocol: held_out_problems",
    ),
    "an_argument_without_an_expected_value": (
        lambda gate, checkouts: gate["arguments"].update(steps=5),
        "it records other values than the expected ones of the arguments that define the protocol: steps",
    ),
}


@pytest.mark.parametrize("change_gate, reason", GATE_EXCLUSIONS.values(), ids=list(GATE_EXCLUSIONS))
def test_a_gate_output_that_the_exclusion_rule_of_the_gate_excludes_is_not_copied(
    change_gate, reason, checkouts, tmp_path, capsys
):
    gate = gate_output(f"{checkouts.run}/check_problem_families.json", checkouts)
    change_gate(gate, checkouts)
    original = tmp_path / "check_problem_families.json"
    original.write_text(json.dumps(gate, indent=1))
    copy = checkouts.results / "check_problem_families.json"
    assert copy_run_files.main(gate_arguments(original, copy, checkouts)) == 3
    assert list(checkouts.results.iterdir()) == []
    error = capsys.readouterr().err
    assert error == f"excluded: the gate output: {reason.format(commit=checkouts.commit)}\n"


def copy_arguments(kind: str, run_files: RunFiles, checkouts: Checkouts, tmp_path: Path, git_commit: str):
    """The arguments of copy_run_files.py run for the small run or of copy_run_files.py gate for a made-up output of
    the gate (``kind``), whose files record ``git_commit``, with ``git_commit`` as --git-commit."""
    if kind == "run":
        for code in (run_files.protocol["code"], run_files.summary["code_at_end"]):
            code["git_commit"] = git_commit
        run_directory = write_run(tmp_path / "run", run_files)
        return run_arguments(run_directory, checkouts.results / "runs", checkouts, git_commit=git_commit)
    gate = gate_output("output.json", checkouts)
    for code in (gate["code"], gate["code_at_end"]):
        code["git_commit"] = git_commit
    original = tmp_path / "check_problem_families.json"
    original.write_text(json.dumps(gate, indent=1))
    return gate_arguments(original, checkouts.results / original.name, checkouts, git_commit=git_commit)


# the beginning of the lines that each kind of copy prints for its reasons
REASON_PREFIXES = {"run": f"{RUN_NAME}: ", "gate": "the gate output: "}


@pytest.mark.parametrize("kind", ["run", "gate"])
def test_the_files_of_the_commit_are_checked_and_not_those_of_a_later_commit(kind, run_files, checkouts, tmp_path):
    arguments = copy_arguments(kind, run_files, checkouts, tmp_path, checkouts.commit)
    for name in ("evolve_update_rules.py", copy_run_files.CONFIG_FILE):
        with open(checkouts.run / name, "a") as handle:
            handle.write("\n# a change of a later commit\n")
    commit_all(checkouts.run, "Change a source file and the NEAT config")
    assert copy_run_files.main(arguments) == 0


@pytest.mark.parametrize("kind", ["run", "gate"])
def test_a_copy_whose_commit_does_not_hold_the_neat_config_is_excluded(kind, run_files, checkouts, tmp_path, capsys):
    # the working tree still holds the NEAT config, as a file that the commit does not hold
    for arguments in (["rm", "-q", "--cached", copy_run_files.CONFIG_FILE], ["commit", "-q", "-m", "Remove it"]):
        subprocess.run(["git", *arguments], cwd=checkouts.run, capture_output=True, check=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=checkouts.run, capture_output=True, text=True).stdout
    assert copy_run_files.main(copy_arguments(kind, run_files, checkouts, tmp_path, commit.strip())) == 3
    reason = "the commit does not hold neat-config-update-rules"
    assert capsys.readouterr().err == f"excluded: {REASON_PREFIXES[kind]}{reason}\n"
    assert list(checkouts.results.iterdir()) == []


@pytest.mark.parametrize("kind", ["run", "gate"])
def test_a_run_checkout_that_is_not_a_directory_is_refused(kind, run_files, checkouts, tmp_path, capsys):
    arguments = copy_arguments(kind, run_files, checkouts, tmp_path, checkouts.commit)
    arguments[arguments.index("--run-checkout") + 1] = str(tmp_path / "no_such_checkout")
    assert copy_run_files.main(arguments) == 2
    error = capsys.readouterr().err
    assert error == f"refused: {REASON_PREFIXES[kind]}the run checkout is not a directory\n"
    assert list(checkouts.results.iterdir()) == []


def test_the_workers_the_output_and_the_processor_of_the_gate_may_differ(checkouts, tmp_path):
    gate = gate_output("/elsewhere/output.json", checkouts)
    gate["arguments"]["workers"] = 7
    gate["environment"].update(torch_cpu_capability="DEFAULT", cpu_model="another processor", platform="Linux-other")
    original = tmp_path / "check_problem_families.json"
    original.write_text(json.dumps(gate, indent=1))
    assert copy_run_files.main(gate_arguments(original, checkouts.results / original.name, checkouts)) == 0


@pytest.mark.parametrize("name", ["output", "workers"])
def test_expected_arguments_of_the_gate_that_name_output_or_workers_are_refused(name, checkouts, tmp_path, capsys):
    original = tmp_path / "check_problem_families.json"
    original.write_text(json.dumps(gate_output("output.json", checkouts), indent=1))
    copy = checkouts.results / "check_problem_families.json"
    expected_arguments = {**GATE_ARGUMENTS, name: "output.json" if name == "output" else 2}
    assert copy_run_files.main(gate_arguments(original, copy, checkouts, expected_arguments)) == 2
    reason = f"--expected-arguments names arguments that do not define the protocol: ['{name}']"
    assert capsys.readouterr().err == f"refused: the gate output: {reason}\n"
    assert not copy.exists()


def test_a_gate_output_that_is_excluded_and_refused_at_once_ends_as_excluded(checkouts, tmp_path, capsys):
    gate = gate_output("output.json", checkouts)
    gate["code_changed_during_run"] = True
    gate["results"]["100"]["note"] = "/usr/lib/python3/site.py"
    original = tmp_path / "check_problem_families.json"
    original.write_text(json.dumps(gate, indent=1))
    assert copy_run_files.main(gate_arguments(original, checkouts.results / original.name, checkouts)) == 3
    assert capsys.readouterr().err.splitlines() == [
        "excluded: the gate output: it does not record that the code stayed unchanged during the run",
        f"refused: the gate output: the string at results.100.note {HOLDS_A_PATH}",
    ]
