"""Tests of scripts/drive_update_rule_runs.py: the command, the logs, the outcomes, the limits and the copies of
sections 5 and 7 of docs/preregistration_update_rules.md, the ledger and its commits, the copies of finished runs,
the checks of the files and of the checkouts and the start after an attempt that did not end.

The runs are made by a fake interpreter, a shell script that hands -c and -I on to the real interpreter and does for
each run what a list of behaviours says, in a run checkout and a results checkout that are temporary git
repositories. The check whether a run finished uses a reduced read_run, except in the test that uses the real one on
the small run of tests/conftest.py. No test draws or scores a problem, and no push leaves the machine.
"""

from __future__ import annotations

import dataclasses
import errno
import fcntl
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import pytest
from conftest import REPOSITORY_ROOT, load_script

drive = load_script("drive_update_rule_runs")
copy_run_files = load_script("copy_run_files")

pytestmark = [
    pytest.mark.skipif(
        shutil.which("git") is None, reason="the driver commits its ledger with git; git is not installed"
    ),
    pytest.mark.skipif(
        shutil.which("gzip") is None,
        reason="the copies of finished runs are compressed with gzip; gzip is not installed",
    ),
    pytest.mark.skipif(not Path("/proc/self/cwd").exists(), reason="the driver finds running runs in /proc"),
]

DRIVER = REPOSITORY_ROOT / "scripts" / "drive_update_rule_runs.py"
LEDGER = "results/update_rules/ledger.jsonl"
JSON_FILE_NAMES = ("protocol.json", "selection.json", "summary.json")
COMMITTED_NAMES = [
    "manifest.json",
    "per_problem_log_ratios.json.gz",
    "protocol.json.gz",
    "selection.json.gz",
    "summary.json.gz",
]
# the environment that the fake runs record, and the expected values of the configurations of the tests
FAKE_ENVIRONMENT = {
    "python": "3.12.3",
    "torch": "2.5.1+cpu",
    "numpy": "2.1.3",
    "scipy": "1.14.1",
    "neat_python": "0.92",
    "platform": "Linux-a-fake-platform",
    "neat_python_commit": None,
    "torch_cpu_capability": "a fake capability",
    "torch_blas_info": "a fake BLAS",
    "torch_lapack_info": "a fake LAPACK",
    "torch_mkl_version": None,
    "torch_mkldnn_version": "a fake version",
    "numpy_blas_name": "a fake BLAS",
    "numpy_blas_version": "a fake version",
    "instruction_set_variables": {"MKL_CBWR": None},
    "cpu_model": "a fake processor",
    "cpu_instruction_set_flags": ["a fake flag"],
}
EXPECTED_ENVIRONMENT = {
    name: FAKE_ENVIRONMENT[name] for name in copy_run_files.LIBRARY_NAMES + copy_run_files.BUILD_ENTRIES
}
EXPECTED_ARGUMENTS = {"population_size": 60}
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

FAKE_INTERPRETER = r"""#!/bin/sh
# The interpreter of the runs of these tests. The check whether a run finished (-c) and the copy of a finished run
# (-I) go on to the real interpreter. A run appends its arguments to the file calls and does what the line of the file
# behaviours with the number of its call says.
if [ "$1" = "-c" ] || [ "$1" = "-I" ]; then exec "@PYTHON@" "$@"; fi
fakes="@FAKES@"
echo "$*" >> "$fakes/calls"
behaviour=$(sed -n "$(($(wc -l < "$fakes/calls")))p" "$fakes/behaviours")
task_seed=""
output_dir=""
previous=""
for argument in "$@"; do
    if [ "$previous" = "--task-seed" ]; then task_seed="$argument"; fi
    if [ "$previous" = "--output-dir" ]; then output_dir="$argument"; fi
    previous="$argument"
done
if [ -z "$output_dir" ]; then output_dir="artifacts/update_rules/task_seed_${task_seed}_search_seed_${task_seed}"; fi
echo "fake run: $*"
echo "fake run on standard error" >&2
# a run writes protocol.json first, unless it stops before (an import error or arguments that resolve_arguments refuses)
case "$behaviour" in
    *_before_the_protocol) ;;
    *) mkdir -p "$output_dir"; echo "{}" > "$output_dir/protocol.json" ;;
esac
finish() { "@PYTHON@" -I "$fakes/write_run.py" "$output_dir" "$task_seed" "$@"; }
traceback() {
    echo "Traceback (most recent call last):" >&2
    echo "  File \"$PWD/evolve_update_rules.py\", line 1, in <module>" >&2
    echo "    main()" >&2
    echo "$1" >&2
}
wait_for_release() {
    echo $$ > "$fakes/waiting"
    count=0
    while [ ! -e "$fakes/release" ] && [ $count -lt 600 ]; do sleep 0.1; count=$((count + 1)); done
}
case "$behaviour" in
    finished) finish ;;
    finished_then_traceback) finish; traceback "RuntimeError: a fake failure after the last file"; exit 1 ;;
    finished_with_another_task_seed) finish task_seed ;;
    finished_with_another_source_file) finish source_file ;;
    finished_after_a_watched_file_changed) echo "# changed" >> "$fakes/watched/site.py"; finish ;;
    finished_after_bytecode_was_written)
        mkdir -p "$fakes/watched/__pycache__"
        echo "bytecode" > "$fakes/watched/__pycache__/site.cpython-312.pyc"
        echo "more bytecode" >> "$fakes/watched/package/__pycache__/module.cpython-312.pyc"
        finish ;;
    traceback) traceback "RuntimeError: a fake failure"; exit 1 ;;
    traceback_after_a_watched_file_changed)
        echo "# changed" >> "$fakes/watched/site.py"
        traceback "RuntimeError: a fake failure"
        exit 1 ;;
    code_changed_during_run) traceback "update_rule_evaluation.CodeChangedDuringRun: a fake change"; exit 1 ;;
    prints_log*) cat "$fakes/logs/${behaviour#prints_log }" >&2; exit 1 ;;
    traceback_then_warning)
        traceback "RuntimeError: a fake failure"
        echo "/usr/lib/python3/warnings.py:1: ResourceWarning: a fake warning" >&2
        exit 1 ;;
    keyboard_interrupt) traceback "KeyboardInterrupt"; exit 1 ;;
    killed) kill -9 $$ ;;
    changes_a_tracked_file) echo "changed" >> README.md; exit 1 ;;
    adds_a_watched_file) echo "added" > "$fakes/watched/added.py"; exit 1 ;;
    changes_a_watched_file_but_not_its_size_and_time)
        cp -p "$fakes/watched/site.py" "$fakes/reference"
        printf 'X' | dd of="$fakes/watched/site.py" bs=1 count=1 conv=notrunc 2> /dev/null
        touch -r "$fakes/reference" "$fakes/watched/site.py"
        exit 1 ;;
    hangs_after_a_traceback)
        traceback "RuntimeError: a fake failure"
        sleep 60 &
        echo $! > "$fakes/worker"
        wait ;;
    ignores_sigterm) trap '' TERM; while true; do sleep 0.1; done ;;
    waits_for_release) wait_for_release; finish ;;
    waits_then_traceback) wait_for_release; traceback "RuntimeError: a fake failure after the driver stopped"; exit 1 ;;
    traceback_before_the_protocol) traceback "ImportError: a fake failure before the protocol"; exit 1 ;;
    refused_arguments_before_the_protocol)
        echo "evolve_update_rules.py: error: a fake refusal of the arguments" >&2
        exit 2 ;;
    copies_template*) cp "$fakes/templates/${behaviour#copies_template }/"* "$output_dir/" ;;
    *) echo "unknown behaviour $behaviour" >&2; exit 1 ;;
esac
"""

WRITE_RUN = '''"""Write the files of a finished run as the fake interpreter makes them, in the run checkout:
summary.json holds the other two and the code records name the commit and the SHA-256 of evolve_update_rules.py and
of the NEAT config, unless the third argument asks for another task seed or another SHA-256."""
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

output_directory, task_seed = Path(sys.argv[1]), int(sys.argv[2])
change = sys.argv[3] if len(sys.argv) > 3 else ""
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
source_sha256 = hashlib.sha256(Path("evolve_update_rules.py").read_bytes()).hexdigest()
source_file_sha256 = {"evolve_update_rules.py": "0" * 64 if change == "source_file" else source_sha256}
code = {"git_commit": commit, "git_changed_tracked_files": [], "git_untracked_files": []}
code["source_file_sha256"] = source_file_sha256
code["config_file_sha256"] = hashlib.sha256(Path("neat-config-update-rules").read_bytes()).hexdigest()
recorded_seed = task_seed + 1 if change == "task_seed" else task_seed
arguments = {"task_seed": recorded_seed, "search_seed": recorded_seed, "population_size": 60, "workers": 1}
arguments.update(overwrite_output_dir=False, output_directory_name=output_directory.name, config_file_name="config")
protocol = {"task_seed": recorded_seed, "search_seed": recorded_seed, "code": code, "arguments": arguments}
protocol["environment"] = json.loads(@ENVIRONMENT@)
selection = {"best_tuned_seed": {"rule": "a fake rule"}}
summary = {"protocol": protocol, "selection": selection, "code_at_end": code}
summary.update(code_changed_during_run=False, code_differences=[])
for name, content in (("protocol.json", protocol), ("selection.json", selection), ("summary.json", summary)):
    (output_directory / name).write_text(json.dumps(content, indent=1))
(output_directory / "per_problem_log_ratios.json.gz").write_bytes(gzip.compress(b"{}", mtime=0))
(output_directory / "rules.pkl").write_bytes(b"the rules of the run")
'''

FAKE_SUMMARY_SCRIPT = '''"""read_run of scripts/summarize_update_rule_runs.py, as far as the driver relies on it."""
import json
from pathlib import Path


class RunsRefused(ValueError):
    pass


def read_run(path):
    files = []
    for name in ("protocol.json", "selection.json", "summary.json"):
        try:
            files.append(json.loads((Path(path) / name).read_text()))
        except (OSError, ValueError) as error:
            raise RunsRefused(f"{name}: {error}")
    protocol, selection, summary = files
    if summary.get("protocol") != protocol or summary.get("selection") != selection:
        raise RunsRefused("summary.json does not hold the other two files")
    return protocol, selection, summary
'''


def git(directory: Path, *arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=directory, capture_output=True, text=True, check=True).stdout


def wait_for(condition: Callable[[], bool], seconds: float = 30) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "the condition did not come true in time"
        time.sleep(0.05)


def is_alive(process_id: int) -> bool:
    """Whether the process exists and is not a zombie."""
    try:
        return Path(f"/proc/{process_id}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@dataclasses.dataclass
class Setup:
    root: Path
    runs_checkout: Path
    results_checkout: Path
    fakes: Path
    head: str

    def configuration(self, stage: str, task_seeds: List[int], change: Optional[Callable] = None, **values) -> Path:
        config = {
            "stage": stage,
            "runs_checkout": str(self.runs_checkout),
            "python_executable": str(self.fakes / "python"),
            "run_arguments": ["--population-size", "60"],
            "task_seeds": task_seeds,
            "output_root": "artifacts/update_rules_pilot" if stage == "pilot" else "artifacts/update_rules",
            "pass_output_dir": stage == "pilot",
            "stopped_root": "artifacts/update_rules_stopped",
            "log_root": "artifacts/update_rules_logs",
            "results_checkout": str(self.results_checkout),
            "ledger": LEDGER,
            "results_root": "results/update_rules/pilot" if stage == "pilot" else "results/update_rules/runs",
            "git_commit": self.head,
            "push": False,
            "push_target": "HEAD:refs/heads/main",
            "commit_trailer": "",
            "environment": {},
            "expected_environment": EXPECTED_ENVIRONMENT,
            "expected_arguments": EXPECTED_ARGUMENTS,
            "publish_script": str(REPOSITORY_ROOT / "scripts" / "copy_run_files.py"),
            "watched_directories": [str(self.fakes / "watched")],
            **values,
        }
        if change is not None:
            change(config)
        path = self.root / f"{stage}.json"
        path.write_text(json.dumps(config))
        return path

    def behave(self, *behaviours: str) -> None:
        (self.fakes / "behaviours").write_text("".join(f"{behaviour}\n" for behaviour in behaviours))

    def calls(self) -> List[List[str]]:
        path = self.fakes / "calls"
        return [line.split() for line in path.read_text().splitlines()] if path.exists() else []

    def ledger(self) -> List[Dict]:
        path = self.results_checkout / LEDGER
        text = path.read_text() if path.exists() else ""
        for path_text in (str(self.root), "/usr/lib"):
            assert path_text not in text
        return [json.loads(line) for line in text.splitlines()]

    def ended(self) -> List[Dict]:
        return [entry for entry in self.ledger() if entry["event"] == "ended"]

    def commits(self) -> List[tuple]:
        """(message, changed files) of every commit after the first, oldest first."""
        hashes = git(self.results_checkout, "rev-list", "--reverse", "HEAD").split()[1:]
        return [
            (
                git(self.results_checkout, "show", "-s", "--format=%B", commit_hash).strip(),
                sorted(git(self.results_checkout, "show", "--name-only", "--format=", commit_hash).split()),
            )
            for commit_hash in hashes
        ]


def make_setup(root: Path, summary_script: Optional[Path] = None, source_files=()) -> Setup:
    runs_checkout = root / "runs_checkout"
    (runs_checkout / "scripts").mkdir(parents=True)
    (runs_checkout / "README.md").write_text("The run checkout of the tests.\n")
    (runs_checkout / ".gitignore").write_text("artifacts/\n")
    (runs_checkout / "evolve_update_rules.py").write_text(
        "# the fake interpreter of the tests does not run this file\n"
    )
    (runs_checkout / copy_run_files.CONFIG_FILE).write_text("# the NEAT config of the fake runs\n")
    for relative_path in source_files:
        shutil.copyfile(REPOSITORY_ROOT / relative_path, runs_checkout / relative_path)
    summary_path = runs_checkout / "scripts" / "summarize_update_rule_runs.py"
    if summary_script is None:
        summary_path.write_text(FAKE_SUMMARY_SCRIPT)
    else:
        summary_path.symlink_to(summary_script)
    results_checkout = root / "results_checkout"
    results_checkout.mkdir()
    (results_checkout / "README.md").write_text("The results checkout of the tests.\n")
    for checkout, message in ((runs_checkout, "The commit of the runs"), (results_checkout, "Start the results")):
        git(checkout, "init", "-q")
        git(checkout, "config", "user.name", "A test of the run driver")
        git(checkout, "config", "user.email", "driver-test@example.invalid")
        git(checkout, "add", ".")
        git(checkout, "commit", "-q", "-m", message)
    fakes = root / "fakes"
    (fakes / "watched").mkdir(parents=True)
    (fakes / "watched" / "site.py").write_text("# a file of the interpreter of the runs\n")
    interpreter = fakes / "python"
    interpreter.write_text(FAKE_INTERPRETER.replace("@PYTHON@", sys.executable).replace("@FAKES@", str(fakes)))
    interpreter.chmod(0o755)
    (fakes / "write_run.py").write_text(WRITE_RUN.replace("@ENVIRONMENT@", repr(json.dumps(FAKE_ENVIRONMENT))))
    return Setup(root, runs_checkout, results_checkout, fakes, git(runs_checkout, "rev-parse", "HEAD").strip())


@pytest.fixture(autouse=True)
def isolated_git_and_short_waits(tmp_path, monkeypatch):
    """The configuration of the machine stays out of the temporary repositories, which set their own identity; a
    failing git command is tried again after short waits."""
    for name, value in (("GIT_CONFIG_GLOBAL", os.devnull), ("GIT_CONFIG_NOSYSTEM", "1"), ("HOME", tmp_path / "home")):
        monkeypatch.setenv(name, str(value))
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.delenv(f"GIT_{role}_NAME", raising=False)
        monkeypatch.delenv(f"GIT_{role}_EMAIL", raising=False)
    for name in (*GIT_REPOSITORY_VARIABLES, "EMAIL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(drive, "GIT_WAIT_SECONDS", (0.2, 0.2, 0.2))
    monkeypatch.setattr(drive, "PUSH_WAIT_SECONDS", (0.1,))


@pytest.fixture
def setup(tmp_path) -> Setup:
    return make_setup(tmp_path)


def run_files(results_root: str, task_seed: int) -> List[str]:
    return [f"{results_root}/{drive.run_name(task_seed)}/{name}" for name in COMMITTED_NAMES]


def commit_ledger_by_hand(setup: Setup, *entries: Dict) -> None:
    """Write ``entries`` as the ledger and commit it, as an earlier driver would have left it."""
    path = setup.results_checkout / LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    git(setup.results_checkout, "add", LEDGER)
    git(setup.results_checkout, "commit", "-q", "-m", "A ledger written by hand")


def kill_the_driver_while_the_run_waits(setup: Setup, config: Path) -> None:
    """Start the driver in a process of its own and kill it once the run of task seed 101 waits for its release and
    the driver has written the state from before the attempt; the run goes on."""
    driver = subprocess.Popen(
        [sys.executable, str(DRIVER), str(config)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    waiting = setup.fakes / "waiting"
    state = setup.runs_checkout / "artifacts/update_rules_logs" / f"{drive.run_name(101)}_1.state.json"
    try:
        wait_for(lambda: waiting.exists() and waiting.read_text().strip() != "" and state.exists())
    finally:
        driver.kill()
        driver.wait()


def test_two_pilot_runs_that_finish_are_committed_with_the_ends_of_their_attempts(setup):
    setup.behave("finished", "finished")
    config = setup.configuration("pilot", [101, 102], commit_trailer="Trailer: of the tests")
    assert drive.main([str(config)]) == 0
    assert setup.calls() == [
        ["evolve_update_rules.py", "--task-seed", f"{task_seed}", "--search-seed", f"{task_seed}"]
        + ["--population-size", "60", "--output-dir", f"artifacts/update_rules_pilot/{drive.run_name(task_seed)}"]
        for task_seed in (101, 102)
    ]
    log = setup.runs_checkout / "artifacts/update_rules_logs/task_seed_101_search_seed_101_1.log"
    assert log.read_text().splitlines() == [f"fake run: {' '.join(setup.calls()[0])}", "fake run on standard error"]
    ledger = setup.ledger()
    events = [(entry["task_seed"], entry["attempt"], entry["event"]) for entry in ledger]
    assert events == [(101, 1, "started"), (101, 1, "ended"), (102, 1, "started"), (102, 1, "ended")]
    assert ledger[0]["git_commit"] == setup.head
    ended = ledger[1]
    assert ended["command"] == ["python", *setup.calls()[0]]
    assert (ended["exit_status"], ended["signal"], ended["ended_by_the_driver"]) == (0, None, False)
    # the tracked files of the run checkout and the file under the watched directory
    tracked_files = git(setup.runs_checkout, "ls-files").split()
    assert (ended["outcome"], ended["files_changed_during_the_attempt"], ended["watched_file_count"]) == (
        "finished",
        [],
        len(tracked_files) + 1,
    )
    assert ended["log_file"] == "artifacts/update_rules_logs/task_seed_101_search_seed_101_1.log"
    assert ended["publish_exit_status"] == 0
    assert "stopped_copy" not in ended and "last_log_lines" not in ended
    trailer = "\n\nTrailer: of the tests"
    assert setup.commits() == [
        commit
        for task_seed in (101, 102)
        for commit in (
            (f"Start attempt 1 of the pilot run at task seed {task_seed}{trailer}", [LEDGER]),
            (
                f"End attempt 1 of the pilot run at task seed {task_seed}: finished (run files added){trailer}",
                sorted([LEDGER, *run_files("results/update_rules/pilot", task_seed)]),
            ),
        )
    ]
    # started again, the driver has nothing left to do
    assert drive.main([str(config)]) == 0
    assert (len(setup.calls()), len(setup.commits())) == (2, 4)


TRACEBACK_LOG_LINES = ["Traceback (most recent call last):", '  File "evolve_update_rules.py", line 1, in <module>']
LIMIT_CASES = {
    "finished": (["finished"], ["finished"]),
    "finished_whatever_the_exit_status": (["finished_then_traceback"], ["finished"]),
    "a_traceback_then_finished": (["traceback", "finished"], ["stopped_kind_a", "finished"]),
    "two_tracebacks": (["traceback", "traceback", "finished"], ["stopped_kind_a"] * 2),
    "four_tracebacks_followed_by_a_warning": (["traceback_then_warning"] * 4 + ["finished"], ["stopped_kind_b"] * 4),
    "four_keyboard_interrupts": (["keyboard_interrupt"] * 4 + ["finished"], ["stopped_kind_b"] * 4),
    "four_kills_by_a_signal": (["killed"] * 4 + ["finished"], ["stopped_kind_b"] * 4),
    "a_traceback_and_four_kills": (
        ["traceback"] + ["killed"] * 4 + ["finished"],
        ["stopped_kind_a"] + ["stopped_kind_b"] * 4,
    ),
    "three_kills_and_two_tracebacks": (
        ["killed"] * 3 + ["traceback"] * 2 + ["finished"],
        ["stopped_kind_b"] * 3 + ["stopped_kind_a"] * 2,
    ),
}


@pytest.mark.parametrize("behaviours, outcomes", LIMIT_CASES.values(), ids=list(LIMIT_CASES))
def test_a_run_is_made_again_until_it_finishes_or_its_task_seed_is_without_a_rule(setup, behaviours, outcomes):
    setup.behave(*behaviours)
    assert drive.main([str(setup.configuration("pilot", [101]))]) == 0
    ended = setup.ended()
    assert [entry["outcome"] for entry in ended] == outcomes
    assert [entry["attempt"] for entry in ended] == list(range(1, len(outcomes) + 1))
    calls = setup.calls()
    assert ["--overwrite-output-dir" in call for call in calls] == [False] + [True] * (len(outcomes) - 1)
    run_directory = drive.run_name(101)
    if len(calls) > 1:
        # the command of section 5 with the option of a rerun at its end
        assert calls[1] == [
            *("evolve_update_rules.py", "--task-seed", "101", "--search-seed", "101", "--population-size", "60"),
            *("--output-dir", f"artifacts/update_rules_pilot/{run_directory}", "--overwrite-output-dir"),
        ]
    stops = [entry for entry in ended if entry["outcome"] != "finished"]
    copies = [f"artifacts/update_rules_stopped/{run_directory}_{number}" for number in range(1, len(stops) + 1)]
    assert [entry["stopped_copy"] for entry in stops] == [{"copy": copy, "files": ["protocol.json"]} for copy in copies]
    for entry in ended:
        behaviour = behaviours[entry["attempt"] - 1]
        assert entry["log_file"] == f"artifacts/update_rules_logs/{run_directory}_{entry['attempt']}.log"
        killed = behaviour == "killed"
        assert (entry["exit_status"], entry["signal"]) == (
            (-int(signal.SIGKILL), "SIGKILL") if killed else (int(behaviour != "finished"), None)
        )
        if entry["outcome"] != "finished":
            assert entry["last_log_lines"][0] == f"fake run: {' '.join(calls[entry['attempt'] - 1])}"
        if behaviour == "traceback":
            assert entry["last_log_lines"][-4:] == [*TRACEBACK_LOG_LINES, "    main()", "RuntimeError: a fake failure"]
    for copy in copies:
        assert (setup.runs_checkout / copy / "protocol.json").is_file()
    assert len(setup.commits()) == 2 * len(outcomes)


def test_a_finished_confirmatory_run_is_committed_with_the_end_of_its_attempt(setup):
    setup.behave("finished")
    assert drive.main([str(setup.configuration("confirmatory", [101]))]) == 0
    assert setup.calls() == [
        ["evolve_update_rules.py", "--task-seed", "101", "--search-seed", "101", "--population-size", "60"]
    ]
    assert (setup.runs_checkout / "artifacts/update_rules/task_seed_101_search_seed_101/summary.json").is_file()
    ended = setup.ended()[0]
    assert ended["publish_output"] == f"wrote {drive.run_name(101)}: {', '.join(COMMITTED_NAMES)}; 0 strings replaced"
    assert setup.commits() == [
        ("Start attempt 1 of the confirmatory run at task seed 101", [LEDGER]),
        (
            "End attempt 1 of the confirmatory run at task seed 101: finished (run files added)",
            sorted([LEDGER, *run_files("results/update_rules/runs", 101)]),
        ),
    ]


def test_changes_staged_by_hand_in_the_results_checkout_stay_out_of_the_commits_of_the_driver(setup):
    (setup.results_checkout / "hand.txt").write_text("staged by hand\n")
    (setup.results_checkout / "README.md").write_text("changed by hand\n")
    git(setup.results_checkout, "add", "hand.txt", "README.md")
    setup.behave("finished")
    assert drive.main([str(setup.configuration("confirmatory", [101]))]) == 0
    assert len(setup.commits()) == 2
    assert all("hand.txt" not in files and "README.md" not in files for _, files in setup.commits())
    assert git(setup.results_checkout, "diff", "--cached", "--name-only").split() == ["README.md", "hand.txt"]
    assert git(setup.results_checkout, "show", "HEAD:README.md") == "The results checkout of the tests.\n"


def test_a_finished_run_whose_copy_is_refused_stops_the_driver(setup, capsys):
    setup.behave("finished_with_another_task_seed", "finished")
    config = setup.configuration("confirmatory", [101, 102])
    assert drive.main([str(config)]) == drive.EXIT_STATUS_NOT_COPIED
    ended = setup.ended()[0]
    assert (ended["outcome"], ended["publish_exit_status"]) == ("finished", 2)
    expected_output = "refused: task_seed_101_search_seed_101: protocol.json names task seed 102 and search seed 102,"
    assert ended["publish_output"] == f"{expected_output} not 101 and 101"
    assert (
        "task seed 101: the run finished, but its copy was refused; the copy is made by hand as section 6 and the help"
        " of copy_run_files.py say, committed with named paths and listed in section 8.2 (section 7); the output of the"
        f" copy: {expected_output} not 101 and 101\n"
    ) in capsys.readouterr().err
    assert len(setup.calls()) == 1
    assert not (setup.results_checkout / "results/update_rules/runs").exists()
    assert setup.commits()[-1] == ("End attempt 1 of the confirmatory run at task seed 101: finished", [LEDGER])
    # started again after the run was examined, the driver goes on with the next task seed
    assert drive.main([str(config)]) == 0
    assert [call[2] for call in setup.calls()] == ["101", "102"]


def test_a_finished_run_whose_copy_ends_with_another_exit_status_stops_the_driver(setup, capsys):
    # a copy that ends with an exception or a signal has neither refused nor excluded the run
    failing_copy = setup.root / "failing_copy.py"
    failing_copy.write_text(
        "import sys\n\n\ndef expected_values_refusals(environment, arguments):\n    return []\n\n\n"
        "if __name__ == '__main__':\n    print('a fake failure of the copy', file=sys.stderr)\n    sys.exit(1)\n"
    )
    setup.behave("finished", "finished")
    config = setup.configuration("confirmatory", [101, 102], publish_script=str(failing_copy))
    assert drive.main([str(config)]) == drive.EXIT_STATUS_NOT_COPIED
    ended = setup.ended()[0]
    assert (ended["outcome"], ended["publish_exit_status"], ended["publish_output"]) == (
        "finished",
        1,
        "a fake failure of the copy",
    )
    assert (
        "task seed 101: the run finished, but its copy ended with exit status 1, which is neither a refusal (2) nor an"
        " exclusion (3); the cause is removed and listed in section 8.2, and then, as after a refused copy, the copy is"
        " made by hand as section 6 and the help of copy_run_files.py say, committed with named paths and listed in"
        " section 8.2 (section 7); the output of the copy: a fake failure of the copy\n"
    ) in capsys.readouterr().err
    assert not (setup.results_checkout / "results/update_rules/runs").exists()
    # started again, the driver goes on with the next task seed, as after a refused copy
    assert drive.main([str(config)]) == drive.EXIT_STATUS_NOT_COPIED
    assert [call[2] for call in setup.calls()] == ["101", "102"]


def test_the_exit_statuses_of_the_copy_are_those_of_copy_run_files():
    assert (drive.PUBLISH_REFUSED, drive.PUBLISH_EXCLUDED) == (
        copy_run_files.EXIT_STATUS_REFUSED,
        copy_run_files.EXIT_STATUS_EXCLUDED,
    )


def test_an_excluded_run_stops_the_driver_and_is_made_again_when_it_starts_again(setup, capsys):
    setup.behave("finished_with_another_source_file", "finished")
    config = setup.configuration("pilot", [101])
    assert drive.main([str(config)]) == drive.EXIT_STATUS_NOT_COPIED
    ended = setup.ended()[0]
    assert (ended["outcome"], ended["publish_exit_status"]) == ("excluded", 3)
    assert ended["publish_output"].startswith("excluded: task_seed_101_search_seed_101: code.source_file_sha256 names")
    assert (
        f"task seed 101: the run finished, but it is excluded; {CAUSE_BEFORE_THE_NEXT_START}; the output of the copy:"
        f" {ended['publish_output']}\n"
    ) in capsys.readouterr().err
    run_files_of_the_run = [
        "per_problem_log_ratios.json.gz",
        "protocol.json",
        "rules.pkl",
        "selection.json",
        "summary.json",
    ]
    copy = "artifacts/update_rules_stopped/task_seed_101_search_seed_101_1"
    assert ended["stopped_copy"] == {"copy": copy, "files": run_files_of_the_run}
    assert setup.commits()[-1] == ("End attempt 1 of the pilot run at task seed 101: excluded", [LEDGER])
    assert drive.main([str(config)]) == 0
    assert [entry["outcome"] for entry in setup.ended()] == ["excluded", "finished"]
    assert "--overwrite-output-dir" in setup.calls()[1]


def test_an_exclusion_counts_as_a_stop_of_kind_b(setup):
    setup.behave("finished_with_another_source_file", "killed", "killed", "killed", "finished")
    config = setup.configuration("pilot", [101])
    assert drive.main([str(config)]) == drive.EXIT_STATUS_NOT_COPIED
    assert drive.main([str(config)]) == 0
    assert [entry["outcome"] for entry in setup.ended()] == ["excluded"] + ["stopped_kind_b"] * 3
    assert len(setup.calls()) == 4


def test_after_a_fix_of_the_pilot_its_stops_are_counted_anew_and_its_log_numbers_go_on(setup):
    setup.behave(*["killed"] * 4, "traceback", "finished")
    assert drive.main([str(setup.configuration("pilot", [101]))]) == 0
    # the fix is a new commit of the runs
    (setup.runs_checkout / "evolve_update_rules.py").write_text("# the fixed file\n")
    git(setup.runs_checkout, "commit", "-q", "-a", "-m", "Fix the runs")
    setup.head = git(setup.runs_checkout, "rev-parse", "HEAD").strip()
    # a new run checkout holds no run directory of the first commit
    shutil.move(setup.runs_checkout / "artifacts/update_rules_pilot", setup.root / "pilot_of_the_first_commit")
    after_fix = "results/update_rules/pilot_after_fix_1"
    assert drive.main([str(setup.configuration("pilot", [101], results_root=after_fix))]) == 0
    ended = setup.ended()
    assert [entry["outcome"] for entry in ended] == ["stopped_kind_b"] * 4 + ["stopped_kind_a", "finished"]
    assert [entry["log_file"] for entry in ended] == [
        f"artifacts/update_rules_logs/task_seed_101_search_seed_101_{number}.log" for number in range(1, 7)
    ]
    assert ["--overwrite-output-dir" in call for call in setup.calls()] == [False, True, True, True, False, True]
    assert setup.commits()[-1][1] == sorted([LEDGER, *run_files(after_fix, 101)])


def test_an_attempt_at_another_commit_that_has_not_ended_is_not_judged(setup, capsys):
    commit_ledger_by_hand(
        setup, {"stage": "pilot", "task_seed": 101, "attempt": 1, "event": "started", "git_commit": "0" * 40}
    )
    setup.behave("finished")
    assert drive.main([str(setup.configuration("pilot", [101]))]) == drive.EXIT_STATUS_REFUSED
    message = (
        "refused: the last attempt at task seed 101 ran at another commit and has not ended; such an attempt is one of"
        " the pilot, since the confirmatory runs are made at one commit; the driver is started with the configuration"
        " of that commit and its run checkout and left to end, so that it judges the attempt by the rules of section"
        " 7, and this is listed in section 8.2; that driver goes on with the pilot at its commit as section 5 says,"
        " and only once it has ended is the driver at git_commit started again; if that driver ends again while an"
        " attempt of that commit has no end, for a cause that only a change of a file of that commit can remove, no"
        " confirmatory run starts and the pre-registration is revised, which is listed in section 8.2 (section 7)\n"
    )
    assert message in capsys.readouterr().err
    assert (setup.calls(), len(setup.ledger())) == ([], 1)


@pytest.mark.parametrize(
    "behaviour, label",
    [
        ("changes_a_tracked_file", "checkout/README.md"),
        ("adds_a_watched_file", "watched_0/added.py"),
        ("changes_a_watched_file_but_not_its_size_and_time", "watched_0/site.py"),
    ],
)
def test_a_file_that_changes_during_an_attempt_stops_the_driver(setup, behaviour, label):
    setup.behave(behaviour, "finished")
    assert drive.main([str(setup.configuration("pilot", [101, 102]))]) == drive.EXIT_STATUS_FILE_CHANGED
    ended = setup.ended()
    assert [(entry["outcome"], entry["files_changed_during_the_attempt"]) for entry in ended] == [
        ("stopped_kind_b", [label])
    ]
    assert len(setup.calls()) == 1


def test_the_bytecode_that_an_attempt_writes_under_a_watched_directory_is_no_change(setup):
    # the files under __pycache__ are not watched, so an import that writes bytecode changes no watched file
    bytecode = setup.fakes / "watched" / "package" / "__pycache__" / "module.cpython-312.pyc"
    bytecode.parent.mkdir(parents=True)
    bytecode.write_text("bytecode\n")
    setup.behave("finished_after_bytecode_was_written")
    assert drive.main([str(setup.configuration("pilot", [101]))]) == 0
    ended = setup.ended()[0]
    assert (ended["outcome"], ended["files_changed_during_the_attempt"]) == ("finished", [])
    assert (setup.fakes / "watched" / "__pycache__" / "site.cpython-312.pyc").exists()


RUN_FILES_OF_A_FAKE_RUN = [
    "per_problem_log_ratios.json.gz",
    "protocol.json",
    "rules.pkl",
    "selection.json",
    "summary.json",
]
# what the driver says of the cause of an exclusion, of a change or of a stop before protocol.json, as section 7
# says it
CAUSE_BEFORE_THE_NEXT_START = (
    "the cause is removed and listed in section 8.2 before the driver is started again (section 7); during the"
    " confirmatory runs, which are made at one commit, a cause that only a change of a file of the commit of the runs"
    " can remove is listed there and not removed, and the driver is started again"
)


def test_a_run_that_finishes_during_an_attempt_in_which_a_file_changed_is_excluded_and_not_copied(setup, capsys):
    setup.behave("finished_after_a_watched_file_changed", "finished")
    config = setup.configuration("pilot", [101])
    assert drive.main([str(config)]) == drive.EXIT_STATUS_FILE_CHANGED
    ended = setup.ended()[0]
    assert (ended["outcome"], ended["exclusion_reason"]) == ("excluded", "files changed during the attempt")
    assert ended["files_changed_during_the_attempt"] == ["watched_0/site.py"]
    assert "publish_exit_status" not in ended and "publish_output" not in ended
    copy = "artifacts/update_rules_stopped/task_seed_101_search_seed_101_1"
    assert ended["stopped_copy"] == {"copy": copy, "files": RUN_FILES_OF_A_FAKE_RUN}
    assert not (setup.results_checkout / "results/update_rules/pilot").exists()
    assert setup.commits()[-1] == ("End attempt 1 of the pilot run at task seed 101: excluded", [LEDGER])
    error = capsys.readouterr().err
    message = "task seed 101: 1 file changed during the attempt, so its finished run is excluded"
    assert f"{message}; {CAUSE_BEFORE_THE_NEXT_START}; the files: ['watched_0/site.py']\n" in error
    # started again after the cause was removed, the driver makes the run again, which counts the exclusion
    assert drive.main([str(config)]) == 0
    assert [entry["outcome"] for entry in setup.ended()] == ["excluded", "finished"]
    assert "--overwrite-output-dir" in setup.calls()[1]


def test_a_traceback_of_an_attempt_in_which_a_file_changed_is_a_stop_of_kind_b(setup, capsys):
    setup.behave("traceback_after_a_watched_file_changed", "finished")
    assert drive.main([str(setup.configuration("pilot", [101]))]) == drive.EXIT_STATUS_FILE_CHANGED
    ended = setup.ended()[0]
    assert (ended["outcome"], ended["last_log_lines"][-1]) == ("stopped_kind_b", "RuntimeError: a fake failure")
    message = "task seed 101: 1 file changed during the attempt, so it is a stop of kind (b)"
    assert f"{message}; {CAUSE_BEFORE_THE_NEXT_START}; the files: ['watched_0/site.py']\n" in capsys.readouterr().err


# the logs of a raise of update_rule_evaluation.CodeChangedDuringRun in the main process and in a worker process of a
# pool, with the paths of the checkout and of the library of Python made up
CODE_CHANGE_IN_THE_MAIN_PROCESS = [
    "Traceback (most recent call last):",
    '  File "/srv/checkout/raise_in_worker.py", line 14, in <module>',
    '    raise update_rule_evaluation.CodeChangedDuringRun("the code differs from the start record of the run")',
    "update_rule_evaluation.CodeChangedDuringRun: the code differs from the start record of the run",
]
CODE_CHANGE_IN_A_WORKER_PROCESS = [
    "multiprocessing.pool.RemoteTraceback: ",
    '"""',
    "Traceback (most recent call last):",
    '  File "/srv/python/multiprocessing/pool.py", line 125, in worker',
    "    result = (True, func(*args, **kwds))",
    "                    ^^^^^^^^^^^^^^^^^^^",
    '  File "/srv/python/multiprocessing/pool.py", line 48, in mapstar',
    "    return list(map(*args))",
    "           ^^^^^^^^^^^^^^^^",
    '  File "/srv/checkout/raise_in_worker.py", line 9, in task',
    '    raise update_rule_evaluation.CodeChangedDuringRun(f"a worker process loaded code that differs: file {index}")',
    "update_rule_evaluation.CodeChangedDuringRun: a worker process loaded code that differs: file 0",
    '"""',
    "",
    "The above exception was the direct cause of the following exception:",
    "",
    "Traceback (most recent call last):",
    '  File "/srv/checkout/raise_in_worker.py", line 16, in <module>',
    "    pool.map(task, range(4))",
    '  File "/srv/python/multiprocessing/pool.py", line 367, in map',
    "    return self._map_async(func, iterable, mapstar, chunksize).get()",
    "           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
    '  File "/srv/python/multiprocessing/pool.py", line 774, in get',
    "    raise self._value",
    "update_rule_evaluation.CodeChangedDuringRun: a worker process loaded code that differs: file 0",
]
# the end of a log in which another exception occurred while the exception before it was handled
ANOTHER_EXCEPTION_DURING_ITS_HANDLING = [
    "",
    "During handling of the above exception, another exception occurred:",
    "",
    *TRACEBACK_LOG_LINES,
    "OSError: a fake failure during the handling",
]
# the end of a log in which a warning of the interpreter at its shutdown follows the traceback, with the path of the
# library of Python made up
A_WARNING_AT_SHUTDOWN = [
    "/srv/python/multiprocessing/resource_tracker.py:254: UserWarning: resource_tracker: There appear to be 1 leaked"
    " semaphore objects to clean up at shutdown",
    "  warnings.warn('resource_tracker: There appear to be %d '",
]


@pytest.mark.parametrize("log", [None, CODE_CHANGE_IN_A_WORKER_PROCESS], ids=["main_process", "worker_process"])
def test_a_stop_for_a_code_change_is_of_kind_b_and_stops_the_driver(setup, capsys, log):
    if log is None:
        setup.behave("code_changed_during_run", "finished", "finished")
        last_line = "update_rule_evaluation.CodeChangedDuringRun: a fake change"
    else:
        (setup.fakes / "logs").mkdir()
        (setup.fakes / "logs" / "worker").write_text("\n".join(log) + "\n")
        setup.behave("prints_log worker", "finished", "finished")
        last_line = log[-1]
    config = setup.configuration("pilot", [101, 102])
    assert drive.main([str(config)]) == drive.EXIT_STATUS_FILE_CHANGED
    ended = setup.ended()
    assert [(entry["outcome"], entry["last_log_lines"][-1]) for entry in ended] == [("stopped_kind_b", last_line)]
    assert ended[0]["files_changed_during_the_attempt"] == []
    # the paths of the log stay out of the ledger
    assert "/srv/" not in (setup.results_checkout / LEDGER).read_text()
    message = (
        "task seed 101: the log of the run holds update_rule_evaluation.CodeChangedDuringRun, so its code changed while"
        " it ran (a stop of kind (b)); the cause is removed and listed in section 8.2 before the driver is started"
        " again (section 7); during the confirmatory runs, which are made at one commit, a cause that only a change of"
        " a file of the commit of the runs can remove is listed there and not removed, and the driver is started"
        " again\n"
    )
    assert message in capsys.readouterr().err
    assert len(setup.calls()) == 1
    # started again after the cause was removed, the driver makes the run again
    assert drive.main([str(config)]) == 0
    assert [entry["outcome"] for entry in setup.ended()] == ["stopped_kind_b", "finished", "finished"]


def test_a_code_change_followed_by_a_warning_is_a_stop_of_kind_b_that_stops_the_driver(setup, capsys):
    # the log does not end with the traceback, and the line of the exception before the warning stops the driver
    (setup.fakes / "logs").mkdir()
    log = [*CODE_CHANGE_IN_A_WORKER_PROCESS, *A_WARNING_AT_SHUTDOWN]
    (setup.fakes / "logs" / "warning").write_text("\n".join(log) + "\n")
    setup.behave("prints_log warning", "finished")
    config = setup.configuration("pilot", [101])
    assert drive.main([str(config)]) == drive.EXIT_STATUS_FILE_CHANGED
    assert [entry["outcome"] for entry in setup.ended()] == ["stopped_kind_b"]
    assert f"while it ran (a stop of kind (b)); {CAUSE_BEFORE_THE_NEXT_START}\n" in capsys.readouterr().err
    assert drive.main([str(config)]) == 0
    assert [entry["outcome"] for entry in setup.ended()] == ["stopped_kind_b", "finished"]


def test_a_code_change_followed_by_another_exception_is_a_stop_of_kind_a_that_stops_the_driver(setup, capsys):
    # the exception at the end of the log decides the kind, not one before it, and the line of the exception of a
    # code change anywhere in the log stops the driver
    (setup.fakes / "logs").mkdir()
    log = [*CODE_CHANGE_IN_THE_MAIN_PROCESS, *ANOTHER_EXCEPTION_DURING_ITS_HANDLING]
    (setup.fakes / "logs" / "chained").write_text("\n".join(log) + "\n")
    setup.behave("prints_log chained", "finished")
    config = setup.configuration("pilot", [101])
    assert drive.main([str(config)]) == drive.EXIT_STATUS_FILE_CHANGED
    assert [entry["outcome"] for entry in setup.ended()] == ["stopped_kind_a"]
    message = f"(a stop of kind (a), by the exception at the end of its log); {CAUSE_BEFORE_THE_NEXT_START}\n"
    assert message in capsys.readouterr().err
    assert drive.main([str(config)]) == 0
    assert [entry["outcome"] for entry in setup.ended()] == ["stopped_kind_a", "finished"]


@pytest.mark.parametrize(
    "behaviours, outcome, message",
    [
        (
            ["killed", "killed", "killed", "adds_a_watched_file"],
            "stopped_kind_b",
            "task seed 101: 1 file changed during the attempt, so it is a stop of kind (b);"
            f" {CAUSE_BEFORE_THE_NEXT_START}; the files: ['watched_0/added.py']\n",
        ),
        (
            ["traceback", "prints_log chained"],
            "stopped_kind_a",
            "task seed 101: the log of the run holds update_rule_evaluation.CodeChangedDuringRun, so its code changed"
            " while it ran (a stop of kind (a), by the exception at the end of its log);"
            f" {CAUSE_BEFORE_THE_NEXT_START}\n",
        ),
    ],
    ids=["file_change_at_the_last_stop_of_kind_b", "code_change_at_the_last_stop_of_kind_a"],
)
def test_a_change_at_the_last_stop_of_a_task_seed_stops_the_driver_before_the_next_task_seed(
    setup, capsys, behaviours, outcome, message
):
    # no rerun follows the stop that leaves the task seed without a rule: started again, the driver goes on with the
    # next task seed, so the cause is removed before that start (section 7)
    (setup.fakes / "logs").mkdir()
    log = [*CODE_CHANGE_IN_THE_MAIN_PROCESS, *ANOTHER_EXCEPTION_DURING_ITS_HANDLING]
    (setup.fakes / "logs" / "chained").write_text("\n".join(log) + "\n")
    setup.behave(*behaviours, "finished")
    config = setup.configuration("pilot", [101, 102])
    assert drive.main([str(config)]) == drive.EXIT_STATUS_FILE_CHANGED
    assert [entry["outcome"] for entry in setup.ended()] == [outcome] * len(behaviours)
    assert message in capsys.readouterr().err
    assert drive.has_no_more_attempts(drive.attempts_of(setup.ledger(), "pilot", 101))
    (setup.fakes / "watched" / "added.py").unlink(missing_ok=True)
    assert drive.main([str(config)]) == 0
    ended = [(entry["task_seed"], entry["outcome"]) for entry in setup.ended()]
    assert ended == [(101, outcome)] * len(behaviours) + [(102, "finished")]
    assert len(setup.calls()) == len(behaviours) + 1
    assert setup.calls()[-1][:3] == ["evolve_update_rules.py", "--task-seed", "102"]
    assert "--overwrite-output-dir" not in setup.calls()[-1]


@pytest.mark.parametrize(
    "last_behaviour, last_outcome, exit_status",
    [
        ("finished_with_another_source_file", "excluded", drive.EXIT_STATUS_NOT_COPIED),
        ("refused_arguments_before_the_protocol", "stopped_kind_b", drive.EXIT_STATUS_STOPPED_EARLY),
    ],
    ids=["exclusion_at_the_last_stop_of_kind_b", "stop_before_the_protocol_at_the_last_stop_of_kind_b"],
)
def test_no_rerun_follows_an_exclusion_or_an_early_stop_that_leaves_a_task_seed_without_a_rule(
    setup, last_behaviour, last_outcome, exit_status
):
    # as the help says: started again, the driver goes on with the next task seed
    setup.behave("killed", "killed", "killed", last_behaviour, "finished")
    config = setup.configuration("pilot", [101, 102])
    assert drive.main([str(config)]) == exit_status
    assert drive.has_no_more_attempts(drive.attempts_of(setup.ledger(), "pilot", 101))
    assert drive.main([str(config)]) == 0
    ended = [(entry["task_seed"], entry["outcome"]) for entry in setup.ended()]
    assert ended == [(101, "stopped_kind_b")] * 3 + [(101, last_outcome), (102, "finished")]
    assert len(setup.calls()) == 5
    assert setup.calls()[-1][:3] == ["evolve_update_rules.py", "--task-seed", "102"]
    assert "--overwrite-output-dir" not in setup.calls()[-1]


@pytest.mark.parametrize(
    "lines, expected",
    [
        (CODE_CHANGE_IN_THE_MAIN_PROCESS, True),
        (CODE_CHANGE_IN_A_WORKER_PROCESS, True),
        ([*CODE_CHANGE_IN_A_WORKER_PROCESS, *A_WARNING_AT_SHUTDOWN], True),
        ([*CODE_CHANGE_IN_THE_MAIN_PROCESS, *ANOTHER_EXCEPTION_DURING_ITS_HANDLING], True),
        ([*TRACEBACK_LOG_LINES, "update_rule_evaluation.CodeChangedDuringRun"], True),
        ([*TRACEBACK_LOG_LINES, "    raise update_rule_evaluation.CodeChangedDuringRun(message)", "OSError: x"], False),
        ([*TRACEBACK_LOG_LINES, "other_module.CodeChangedDuringRun: a fake change"], False),
        ([*TRACEBACK_LOG_LINES, "CodeChangedDuringRun: a fake change"], False),
        ([*TRACEBACK_LOG_LINES, "update_rule_evaluation.CodeChangedDuringRunAgain: a fake change"], False),
        ([], False),
    ],
    ids=[
        "main_process",
        "worker_process",
        "before_a_warning",
        "before_another_exception",
        "without_a_message",
        "a_line_of_the_source",
        "another_module",
        "without_its_module",
        "a_longer_name",
        "an_empty_log",
    ],
)
def test_a_code_change_is_named_only_by_the_line_of_its_exception(lines, expected):
    assert drive.names_a_code_change("\n".join(lines) + "\n") is expected


def test_the_name_of_the_exception_of_a_code_change_is_that_of_its_class():
    import update_rule_evaluation

    exception = update_rule_evaluation.CodeChangedDuringRun
    assert drive.CODE_CHANGED_DURING_RUN == f"{exception.__module__}.{exception.__qualname__}"


def test_the_traceback_of_a_real_code_change_in_the_main_process_is_a_stop_of_kind_b(tmp_path):
    script = tmp_path / "raise_in_the_main_process.py"
    script.write_text(
        f"import sys\nsys.path.insert(0, {str(REPOSITORY_ROOT)!r})\nimport update_rule_evaluation\n"
        'raise update_rule_evaluation.CodeChangedDuringRun("the code differs from the start record of the run")\n'
    )
    completed = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, cwd=tmp_path)
    assert completed.returncode == 1
    assert drive.log_ends_with_a_traceback(completed.stderr)
    assert drive.last_exception_name(completed.stderr) == drive.CODE_CHANGED_DURING_RUN
    assert drive.kind_of_stop(completed.stderr, ended_by_the_driver=False) == "stopped_kind_b"


def test_a_run_that_has_not_ended_at_the_time_limit_is_ended_by_sigterm_with_a_stop_of_kind_b(setup, monkeypatch):
    monkeypatch.setattr(drive, "RUN_TIME_LIMIT_SECONDS", 1)
    setup.behave("hangs_after_a_traceback", "finished")
    assert drive.main([str(setup.configuration("pilot", [101]))]) == 0
    first, second = setup.ended()
    assert (first["signal"], first["ended_by_the_driver"], first["outcome"]) == ("SIGTERM", True, "stopped_kind_b")
    assert first["last_log_lines"][-1] == "RuntimeError: a fake failure"
    assert second["outcome"] == "finished"
    # the worker process of the run, in the process group of the run, was ended too
    worker = int((setup.fakes / "worker").read_text())
    wait_for(lambda: not is_alive(worker), seconds=10)


CONFIGURATION_REFUSALS = {
    "a_missing_key": (lambda config: config.pop("push"), "missing keys: push"),
    "an_unknown_key": (lambda config: config.update(workers=4), "unknown keys: workers"),
    "a_value_of_another_type": (lambda config: config.update(task_seeds="101"), "task_seeds is not a list"),
    "a_task_seed_that_is_not_an_integer": (
        lambda config: config.update(task_seeds=[True]),
        "task_seeds is not a list of integers",
    ),
    "a_run_argument_that_is_not_a_string": (
        lambda config: config.update(run_arguments=["--population-size", 60]),
        "run_arguments is not a list of strings",
    ),
    "an_unknown_stage": (lambda config: config.update(stage="main"), "stage is 'main', not one of pilot, confirmatory"),
    "a_confirmatory_run_with_output_dir": (
        lambda config: config.update(pass_output_dir=True),
        "pass_output_dir must be true for the pilot and false for the confirmatory runs",
    ),
    "a_pilot_run_without_output_dir": (
        lambda config: config.update(stage="pilot", output_root="artifacts/update_rules"),
        "pass_output_dir must be true for the pilot and false for the confirmatory runs",
    ),
    "a_confirmatory_output_root_other_than_the_default": (
        lambda config: config.update(output_root="artifacts/update_rules_confirmatory"),
        "output_root must be artifacts/update_rules when pass_output_dir is false",
    ),
    "an_absolute_path": (lambda config: config.update(log_root="/var/log/runs"), "log_root is not a relative path"),
    "a_path_that_leaves_its_checkout": (
        lambda config: config.update(log_root="artifacts/../../logs"),
        "log_root leaves its checkout through ..",
    ),
    "an_environment_value_that_is_not_a_string": (
        lambda config: config.update(environment={"OMP_NUM_THREADS": 1}),
        "environment holds values that are not strings: OMP_NUM_THREADS",
    ),
    "a_run_argument_that_sets_the_task_seed": (
        lambda config: config.update(run_arguments=["--population-size", "60", "--task-seed", "7"]),
        "run_arguments set options that the driver sets: --task-seed",
    ),
    "abbreviations_of_options_that_the_driver_sets": (
        lambda config: config.update(run_arguments=["--output=elsewhere", "--overwrite"]),
        "run_arguments set options that the driver sets: --output, --overwrite",
    ),
    "no_task_seed": (lambda config: config.update(task_seeds=[]), "task_seeds is empty"),
    "a_confirmatory_task_seed_of_another_stage": (
        lambda config: config.update(task_seeds=[101, 60]),
        "task_seeds holds task seeds of the gate, the pilot or the cost estimate: [60]",
    ),
    "a_pilot_among_the_confirmatory_runs": (
        lambda config: config.update(stage="pilot", pass_output_dir=True),
        "output_root of the pilot must not be artifacts/update_rules, the root of the confirmatory runs",
    ),
    "a_push_without_a_target": (
        lambda config: config.update(push=True, push_target=""),
        "push_target is empty, but push is true",
    ),
}


@pytest.mark.parametrize("change, reason", CONFIGURATION_REFUSALS.values(), ids=list(CONFIGURATION_REFUSALS))
def test_a_configuration_that_is_not_as_the_help_says_is_refused(setup, capsys, change, reason):
    config = setup.configuration("confirmatory", [101], change=change)
    assert drive.main([str(config)]) == drive.EXIT_STATUS_REFUSED
    assert f"refused: {reason}\n" in capsys.readouterr().err
    assert (setup.ledger(), setup.calls()) == ([], [])


@pytest.mark.parametrize(
    "text, reason",
    [("[]", "the configuration is not a JSON object"), ("{", "the configuration is not a JSON file")],
    ids=["not_an_object", "not_json"],
)
def test_a_configuration_that_is_not_a_json_object_is_refused(setup, capsys, text, reason):
    config = setup.root / "configuration.json"
    config.write_text(text)
    assert drive.main([str(config)]) == drive.EXIT_STATUS_REFUSED
    assert f"refused: {reason}\n" in capsys.readouterr().err
    assert (setup.ledger(), setup.calls()) == ([], [])


CHECKOUT_REFUSALS = {
    "a_run_checkout_at_another_commit": (
        lambda setup, config: config.update(git_commit="0" * 40),
        "runs_checkout is not a git checkout at git_commit",
    ),
    "a_changed_tracked_file_of_the_run_checkout": (
        lambda setup, config: (setup.runs_checkout / "README.md").write_text("changed\n"),
        "runs_checkout has changed tracked files",
    ),
    "no_results_checkout": (
        lambda setup, config: config.update(results_checkout=str(setup.root / "missing")),
        "results_checkout is not a git checkout",
    ),
    "no_interpreter": (
        lambda setup, config: config.update(python_executable=str(setup.root / "missing")),
        "python_executable is not an executable file",
    ),
    "no_publish_script": (
        lambda setup, config: config.update(publish_script=str(setup.root / "missing.py")),
        "publish_script is not a file",
    ),
    "no_watched_directory": (
        lambda setup, config: config.update(watched_directories=[str(setup.root / "missing")]),
        "watched_directories[0] is not a directory",
    ),
    "an_ignored_ledger": (
        lambda setup, config: (setup.results_checkout / ".gitignore").write_text("*.jsonl\n"),
        "git ignores the ledger or results_root in results_checkout",
    ),
    "an_ignored_results_root": (
        lambda setup, config: (setup.results_checkout / ".gitignore").write_text("runs/\n"),
        "git ignores the ledger or results_root in results_checkout",
    ),
    "a_push_without_a_remote": (
        lambda setup, config: config.update(push=True),
        "results_checkout has no remote origin, but push is true",
    ),
    "expected_values_that_the_publish_script_refuses": (
        lambda setup, config: config.update(expected_environment={"python": "3.12.3"}),
        "publish_script refuses the expected values: --expected-environment gives no version of torch, numpy, scipy,"
        " neat_python",
    ),
}


@pytest.mark.parametrize("change, reason", CHECKOUT_REFUSALS.values(), ids=list(CHECKOUT_REFUSALS))
def test_the_driver_refuses_to_start_when_a_checkout_or_a_file_is_not_as_the_configuration_says(
    setup, capsys, change, reason
):
    config = setup.configuration("confirmatory", [101], change=lambda config: change(setup, config))
    assert drive.main([str(config)]) == drive.EXIT_STATUS_REFUSED
    assert f"refused: {reason}\n" in capsys.readouterr().err
    assert (setup.ledger(), setup.calls()) == ([], [])


def test_the_driver_refuses_to_start_when_git_has_no_identity_for_its_commits(setup, capsys):
    for name in ("user.name", "user.email"):
        git(setup.results_checkout, "config", "--unset", name)
    git(setup.results_checkout, "config", "user.useConfigOnly", "true")
    assert drive.main([str(setup.configuration("pilot", [101]))]) == drive.EXIT_STATUS_REFUSED
    reason = "git has no identity for a commit in results_checkout (git var GIT_COMMITTER_IDENT fails)"
    assert f"refused: {reason}\n" in capsys.readouterr().err
    assert (setup.ledger(), setup.calls()) == ([], [])


@pytest.mark.parametrize("checkout_name", ["runs_checkout", "results_checkout"])
def test_the_driver_refuses_to_start_while_another_driver_holds_the_lock_of_a_checkout(setup, capsys, checkout_name):
    checkout = getattr(setup, checkout_name)
    git_directory = Path(git(checkout, "rev-parse", "--absolute-git-dir").strip())
    setup.behave("finished")
    with open(git_directory / drive.LOCK_FILE_NAME, "a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert drive.main([str(setup.configuration("pilot", [101]))]) == drive.EXIT_STATUS_RUN_RUNNING
    assert (
        "another driver runs in runs_checkout or in results_checkout; not starting; the driver is started again once"
        " the other driver has ended (section 7)\n"
    ) in capsys.readouterr().err
    assert (setup.ledger(), setup.calls()) == ([], [])
    # the lock is the driver's only while it runs
    assert drive.main([str(setup.configuration("pilot", [101]))]) == 0


def test_a_ledger_that_differs_from_its_last_commit_is_refused_until_it_is_committed(setup, capsys):
    setup.behave("finished", "finished")
    assert drive.main([str(setup.configuration("pilot", [101]))]) == 0
    message = git(setup.results_checkout, "show", "-s", "--format=%B", "HEAD").strip()
    # as after a stop of the driver between the append of the end entry and its commit
    git(setup.results_checkout, "reset", "-q", "--soft", "HEAD~1")
    git(setup.results_checkout, "reset", "-q")
    config = setup.configuration("pilot", [101, 102])
    assert drive.main([str(config)]) == drive.EXIT_STATUS_REFUSED
    refusal = (
        "refused: the ledger differs from its last commit in results_checkout; commit it with the run files under"
        " results_root that its last entry added, by git add and git commit --only of these paths, and do not restore"
        " it with git checkout: after an end entry the driver would then judge the attempt again without its exit"
        " status, its signal and whether the driver ended it (section 7)\n"
    )
    assert refusal in capsys.readouterr().err
    assert len(setup.calls()) == 1
    # committed as section 7 says, the ledger is accepted, and its end entry stands: the attempt is not judged again
    paths = [LEDGER, f"results/update_rules/pilot/{drive.run_name(101)}"]
    git(setup.results_checkout, "add", "--", *paths)
    git(setup.results_checkout, "commit", "-q", "-m", message, "--only", "--", *paths)
    assert drive.main([str(config)]) == 0
    ended = setup.ended()
    assert [(entry["task_seed"], entry["outcome"]) for entry in ended] == [(101, "finished"), (102, "finished")]
    assert (ended[0]["exit_status"], "note" in ended[0]) == (0, False)
    assert len(setup.calls()) == 2
    assert setup.commits()[1] == (message, sorted([LEDGER, *run_files("results/update_rules/pilot", 101)]))
    assert git(setup.results_checkout, "status", "--porcelain") == ""


def test_an_attempt_whose_end_entry_was_not_committed_for_an_interrupt_is_judged_again(setup, monkeypatch):
    real_commit_paths = drive.commit_paths

    def commit_paths(results_checkout, message, paths):
        if message.startswith("End attempt"):
            raise KeyboardInterrupt
        real_commit_paths(results_checkout, message, paths)

    setup.behave("finished", "finished")
    config = setup.configuration("pilot", [101, 102])
    with monkeypatch.context() as patch:
        patch.setattr(drive, "commit_paths", commit_paths)
        with pytest.raises(KeyboardInterrupt):
            drive.main([str(config)])
    # the end entry is taken out of the ledger and the run files out of the index; the copy of the run stays
    run_directory = f"results/update_rules/pilot/{drive.run_name(101)}"
    assert [entry["event"] for entry in setup.ledger()] == ["started"]
    assert (setup.results_checkout / run_directory / "manifest.json").exists()
    assert git(setup.results_checkout, "ls-files", "--", run_directory) == ""
    # started again, the driver judges the attempt again, and the copy, made again, is accepted
    assert drive.main([str(config)]) == 0
    ended = setup.ended()
    assert [(entry["task_seed"], entry["outcome"]) for entry in ended] == [(101, "finished"), (102, "finished")]
    assert ended[0]["note"] == drive.JUDGED_AT_THE_NEXT_START
    assert ended[0]["publish_output"].startswith(f"the destination holds already {drive.run_name(101)}:")
    assert setup.commits()[1][1] == sorted([LEDGER, *run_files("results/update_rules/pilot", 101)])
    assert git(setup.results_checkout, "status", "--porcelain") == ""
    assert len(setup.calls()) == 2


@pytest.mark.parametrize("last_line", ['{"stage": "pilot", "task_se', "[]"], ids=["half_a_line", "a_list"])
def test_a_ledger_line_that_is_not_a_json_object_is_refused(setup, capsys, last_line):
    started = {"stage": "pilot", "task_seed": 101, "attempt": 1, "event": "started", "git_commit": setup.head}
    commit_ledger_by_hand(setup, started)
    with (setup.results_checkout / LEDGER).open("a") as ledger_file:
        ledger_file.write(last_line + "\n")
    git(setup.results_checkout, "commit", "-q", "-a", "-m", "A line by hand")
    assert drive.main([str(setup.configuration("pilot", [101]))]) == drive.EXIT_STATUS_REFUSED
    assert "refused: line 2 of the ledger is not a JSON object\n" in capsys.readouterr().err
    assert setup.calls() == []


def entry_of(event: str, attempt: int = 1, **values) -> Dict:
    return {"stage": "pilot", "task_seed": 101, "attempt": attempt, "event": event, **values}


LEDGER_REFUSALS = {
    "an_entry_without_a_stage": (
        lambda head: [{name: value for name, value in entry_of("started").items() if name != "stage"}],
        "line 1 of the ledger lacks stage",
    ),
    "an_entry_without_a_task_seed_and_an_event": (
        lambda head: [entry_of("started", git_commit=head), {"stage": "pilot", "attempt": 1}],
        "line 2 of the ledger lacks task_seed, event",
    ),
    "two_entries_of_the_same_event_of_an_attempt": (
        lambda head: [entry_of("started", git_commit=head), entry_of("started", git_commit=head)],
        "lines 1 and 2 of the ledger are the same event of one attempt",
    ),
    "an_attempt_without_an_end_before_the_last_attempt": (
        lambda head: [entry_of("started", 1, git_commit=head), entry_of("started", 2, git_commit=head)],
        "the ledger holds no ended entry of attempt 1 of the pilot run at task seed 101, which is not its last attempt",
    ),
    "an_event_other_than_started_and_ended": (
        lambda head: [entry_of("started", git_commit=head), entry_of("paused")],
        "line 2 of the ledger holds an event other than started and ended",
    ),
    "a_started_entry_without_its_commit": (
        lambda head: [entry_of("started")],
        "line 1 of the ledger lacks git_commit",
    ),
    "an_ended_entry_without_its_outcome": (
        lambda head: [entry_of("started", git_commit=head), entry_of("ended")],
        "line 2 of the ledger lacks outcome",
    ),
    "an_attempt_without_a_start": (
        lambda head: [entry_of("ended", outcome="stopped_kind_b")],
        "the ledger holds no started entry of attempt 1 of the pilot run at task seed 101",
    ),
    "attempt_numbers_with_a_gap": (
        lambda head: [
            entry_of("started", 1, git_commit=head),
            entry_of("ended", 1, outcome="stopped_kind_b"),
            entry_of("started", 3, git_commit=head),
        ],
        "the attempt numbers of the pilot run at task seed 101 in the ledger do not run from 1 without a gap",
    ),
}


@pytest.mark.parametrize("entries_of, reason", LEDGER_REFUSALS.values(), ids=list(LEDGER_REFUSALS))
def test_a_ledger_whose_entries_do_not_make_attempts_is_refused(setup, capsys, entries_of, reason):
    commit_ledger_by_hand(setup, *entries_of(setup.head))
    setup.behave("finished")
    assert drive.main([str(setup.configuration("pilot", [101]))]) == drive.EXIT_STATUS_REFUSED
    assert f"refused: {reason}\n" in capsys.readouterr().err
    assert setup.calls() == []


def test_a_ledger_whose_last_attempt_has_no_end_is_not_refused(setup):
    commit_ledger_by_hand(
        setup,
        entry_of("started", 1, git_commit=setup.head),
        entry_of("ended", 1, outcome="not_started"),
        entry_of("started", 2, git_commit=setup.head),
    )
    setup.behave("finished")
    assert drive.main([str(setup.configuration("pilot", [101]))]) == 0
    assert [(entry["attempt"], entry["outcome"]) for entry in setup.ended()] == [
        (1, "not_started"),
        (2, "not_started"),
        (3, "finished"),
    ]


def test_the_confirmatory_runs_are_not_made_again_at_another_commit(setup, capsys):
    setup.behave("finished", "finished")
    assert drive.main([str(setup.configuration("confirmatory", [101]))]) == 0
    (setup.runs_checkout / "evolve_update_rules.py").write_text("# another commit of the runs\n")
    git(setup.runs_checkout, "commit", "-q", "-a", "-m", "Another commit of the runs")
    setup.head = git(setup.runs_checkout, "rev-parse", "HEAD").strip()
    assert drive.main([str(setup.configuration("confirmatory", [101]))]) == drive.EXIT_STATUS_REFUSED
    message = "refused: the ledger holds confirmatory attempts at another commit than git_commit\n"
    assert message in capsys.readouterr().err
    assert len(setup.calls()) == 1


@pytest.mark.parametrize("not_started", [0, 1], ids=["first_attempt", "after_an_attempt_whose_process_never_started"])
def test_a_run_directory_that_exists_before_an_attempt_that_is_not_a_rerun_is_refused(setup, capsys, not_started):
    # an attempt after attempts at git_commit whose processes never started is no rerun (section 7)
    entries = []
    for attempt in range(1, not_started + 1):
        started = entry_of("started", attempt, git_commit=setup.head)
        ended = entry_of("ended", attempt, outcome="not_started")
        entries += [{**entry, "stage": "confirmatory"} for entry in (started, ended)]
    if entries:
        commit_ledger_by_hand(setup, *entries)
    run_directory = setup.runs_checkout / drive.DEFAULT_OUTPUT_ROOT / drive.run_name(101)
    run_directory.mkdir(parents=True)
    (run_directory / "summary.json").write_text("{}")
    setup.behave("finished")
    assert drive.main([str(setup.configuration("confirmatory", [101]))]) == drive.EXIT_STATUS_REFUSED
    message = (
        "refused: the run directory of task seed 101 exists before an attempt at git_commit that is not a rerun; it is"
        " moved away by hand and listed in section 8.2 (section 7)\n"
    )
    assert message in capsys.readouterr().err
    assert (setup.ledger(), setup.calls()) == (entries, [])


def test_an_attempt_whose_process_could_not_start_is_no_stop(setup):
    setup.behave("finished")
    with pytest.raises(ValueError, match="embedded null byte"):
        drive.main([str(setup.configuration("pilot", [101], environment={"A_NAME": "a\0b"}))])
    assert [(entry["event"], entry.get("outcome")) for entry in setup.ledger()] == [
        ("started", None),
        ("ended", "not_started"),
    ]
    assert setup.calls() == []
    assert drive.main([str(setup.configuration("pilot", [101]))]) == 0
    assert [(entry["attempt"], entry["outcome"]) for entry in setup.ended()] == [(1, "not_started"), (2, "finished")]
    assert "--overwrite-output-dir" not in setup.calls()[0]


def test_an_attempt_that_the_ledger_shows_as_started_before_its_process_started_is_no_stop(setup):
    # as after a stop of the driver between the commit of the start entry and the start of the run
    started = {"stage": "pilot", "task_seed": 101, "attempt": 1, "event": "started", "git_commit": setup.head}
    commit_ledger_by_hand(setup, started)
    setup.behave("finished")
    assert drive.main([str(setup.configuration("pilot", [101]))]) == 0
    ended = setup.ended()
    assert [(entry["attempt"], entry["outcome"]) for entry in ended] == [(1, "not_started"), (2, "finished")]
    assert ended[0]["note"] == drive.NOT_STARTED_AT_THE_NEXT_START
    assert len(setup.calls()) == 1 and "--overwrite-output-dir" not in setup.calls()[0]


def test_a_stop_before_the_run_wrote_its_protocol_stops_the_driver(setup, capsys):
    setup.behave("refused_arguments_before_the_protocol", "finished", "finished")
    config = setup.configuration("pilot", [101, 102])
    assert drive.main([str(config)]) == drive.EXIT_STATUS_STOPPED_EARLY
    assert [(entry["outcome"], entry["stopped_copy"]) for entry in setup.ended()] == [("stopped_kind_b", None)]
    end_of_the_log = setup.ended()[0]["last_log_lines"][-3:]
    assert end_of_the_log[-1] == "evolve_update_rules.py: error: a fake refusal of the arguments"
    assert (
        "task seed 101: the run stopped before it wrote protocol.json, as every run does after a fault of the setup of"
        f" the runs; {CAUSE_BEFORE_THE_NEXT_START}; the end of its log: {end_of_the_log}\n"
    ) in capsys.readouterr().err
    assert len(setup.calls()) == 1
    assert drive.main([str(config)]) == 0
    assert [entry["outcome"] for entry in setup.ended()] == ["stopped_kind_b", "finished", "finished"]


def test_an_attempt_after_an_exclusion_that_stops_before_it_writes_a_file_is_a_stop_before_the_protocol(setup):
    # the files of the excluded run stay in the run directory and are not those of the attempt
    setup.behave("finished_with_another_source_file", "traceback_before_the_protocol", "finished")
    config = setup.configuration("pilot", [101])
    assert drive.main([str(config)]) == drive.EXIT_STATUS_NOT_COPIED
    assert drive.main([str(config)]) == drive.EXIT_STATUS_STOPPED_EARLY
    assert drive.main([str(config)]) == 0
    ended = setup.ended()
    assert [entry["outcome"] for entry in ended] == ["excluded", "stopped_kind_b", "finished"]
    assert "publish_output" not in ended[1]
    assert ended[1]["last_log_lines"][-1] == "ImportError: a fake failure before the protocol"


def test_a_traceback_before_the_protocol_is_a_stop_of_kind_b(setup):
    # no rule is scored before protocol.json, so two such stops leave the task seed its rule
    setup.behave("traceback_before_the_protocol", "traceback_before_the_protocol", "finished")
    config = setup.configuration("pilot", [101])
    assert drive.main([str(config)]) == drive.EXIT_STATUS_STOPPED_EARLY
    assert drive.main([str(config)]) == drive.EXIT_STATUS_STOPPED_EARLY
    assert drive.main([str(config)]) == 0
    assert [entry["outcome"] for entry in setup.ended()] == ["stopped_kind_b", "stopped_kind_b", "finished"]
    assert len(setup.calls()) == 3


def test_the_copy_compares_the_run_with_the_expected_environment_and_arguments(setup):
    setup.behave("finished", "finished")
    config = setup.configuration("confirmatory", [101], expected_arguments={"population_size": 61})
    assert drive.main([str(config)]) == drive.EXIT_STATUS_NOT_COPIED
    ended = setup.ended()[0]
    assert ended["outcome"] == "excluded"
    assert ended["publish_output"].endswith("of the arguments that define the protocol: population_size")
    config = setup.configuration("confirmatory", [101], expected_environment={**EXPECTED_ENVIRONMENT, "torch": "0"})
    assert drive.main([str(config)]) == drive.EXIT_STATUS_NOT_COPIED
    assert setup.ended()[1]["publish_output"].endswith("other versions than the expected ones of: torch")


def test_a_commit_that_fails_after_git_add_leaves_neither_the_entry_nor_a_staged_change(setup):
    hook = setup.results_checkout / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\necho 'a fake hook refuses the commit' >&2\nexit 1\n")
    hook.chmod(0o755)
    setup.behave("finished")
    config = setup.configuration("pilot", [101])
    with pytest.raises(RuntimeError, match="a fake hook refuses the commit"):
        drive.main([str(config)])
    assert not (setup.results_checkout / LEDGER).exists()
    assert git(setup.results_checkout, "status", "--porcelain") == ""
    hook.unlink()
    assert drive.main([str(config)]) == 0
    assert [(entry["attempt"], entry["event"]) for entry in setup.ledger()] == [(1, "started"), (1, "ended")]


def test_a_commit_of_the_entry_that_a_person_made_meanwhile_counts_as_its_commit(setup, monkeypatch):
    real_run_git = drive.run_git
    hand_commits = []

    def run_git(checkout, *arguments):
        if arguments[0] == "add" and Path(checkout) == setup.results_checkout and not hand_commits:
            # a person commits every change of the results checkout just before the driver commits the start entry
            git(setup.results_checkout, "add", "--all")
            git(setup.results_checkout, "commit", "-q", "-m", "Commit everything by hand")
            hand_commits.append(arguments)
        return real_run_git(checkout, *arguments)

    monkeypatch.setattr(drive, "run_git", run_git)
    setup.behave("finished")
    assert drive.main([str(setup.configuration("pilot", [101]))]) == 0
    assert [(entry["attempt"], entry["event"]) for entry in setup.ledger()] == [(1, "started"), (1, "ended")]
    assert [message for message, _ in setup.commits()] == [
        "Commit everything by hand",
        "End attempt 1 of the pilot run at task seed 101: finished (run files added)",
    ]


def test_a_write_of_the_ledger_that_fails_leaves_nothing_of_the_entry(setup, monkeypatch):
    def failing_fsync(descriptor):
        raise OSError(errno.ENOSPC, "No space left on device")

    setup.behave("finished")
    config = setup.configuration("pilot", [101])
    with monkeypatch.context() as patch:
        patch.setattr(drive.os, "fsync", failing_fsync)
        with pytest.raises(OSError, match="No space left on device"):
            drive.main([str(config)])
    assert not (setup.results_checkout / LEDGER).exists()
    assert git(setup.results_checkout, "status", "--porcelain") == ""
    assert drive.main([str(config)]) == 0


def test_a_run_that_does_not_end_after_the_sigterm_of_the_time_limit_is_ended_by_sigkill(setup, monkeypatch):
    monkeypatch.setattr(drive, "RUN_TIME_LIMIT_SECONDS", 1)
    monkeypatch.setattr(drive, "KILL_WAIT_SECONDS", 0.5)
    setup.behave("ignores_sigterm", "finished")
    assert drive.main([str(setup.configuration("pilot", [101]))]) == 0
    first, second = setup.ended()
    assert (first["signal"], first["ended_by_the_driver"], first["sigkill_after_sigterm"]) == ("SIGKILL", True, True)
    assert (first["outcome"], second["outcome"]) == ("stopped_kind_b", "finished")


def test_a_git_failure_is_reported_by_its_standard_error_or_else_its_standard_output():
    # git commit prints "nothing to commit" on its standard output
    nothing_to_commit = subprocess.CompletedProcess([], 1, stdout="nothing to commit, working tree clean\n", stderr="")
    assert drive.failure_text(nothing_to_commit) == "nothing to commit, working tree clean"
    lock = subprocess.CompletedProcess(
        [], 128, stdout="", stderr="fatal: Unable to create 'index.lock': File exists.\n"
    )
    assert drive.failure_text(lock) == "fatal: Unable to create 'index.lock': File exists."


def test_a_signal_without_a_name_is_named_by_its_number():
    real_time_signal = signal.SIGRTMIN + 1
    assert drive.signal_name(-real_time_signal) == f"signal {real_time_signal}"
    assert (drive.signal_name(-signal.SIGTERM), drive.signal_name(0), drive.signal_name(1)) == ("SIGTERM", None, None)


def test_the_ledger_holds_neither_the_home_directory_nor_an_e_mail_address(tmp_path, monkeypatch):
    home = tmp_path / "a_user_name"
    monkeypatch.setenv("HOME", str(home))
    lines = [
        f"FileNotFoundError: [Errno 2] No such file or directory: '{home}'",
        f"HOME={home}",
        f"cache in ({home}) and {home}/.cache/torch",
        "written by someone@example.org",
    ]
    assert drive.without_absolute_paths({f"{home}/notes": lines}) == {
        "notes": [
            "FileNotFoundError: [Errno 2] No such file or directory: '~'",
            "HOME=~",
            "cache in (~) and torch",
            "written by <e-mail address>",
        ]
    }


def test_the_ledger_holds_no_address_without_a_domain_and_no_home_directory_after_a_flag(tmp_path, monkeypatch):
    home = tmp_path / "a_user_name"
    monkeypatch.setenv("HOME", str(home))
    lines = [
        "fatal: unable to auto-detect email address (got 'a_user_name@a-host.(none)')",
        "mail to a_user_name@localhost",
        f"c++ -I{home}/include -L{home}",
        f"{tmp_path}/a_user_name_old/notes",
    ]
    replaced = drive.without_absolute_paths(lines)
    assert replaced == [
        "fatal: unable to auto-detect email address (got '<e-mail address>.(none)')",
        "mail to <e-mail address>",
        "c++ -I~/include -L~",
        "notes",
    ]
    # the rest of a path after a "~" that replaced a home directory is the only absolute path that is left
    assert [drive.TEXT_ABSOLUTE_PATH.findall(line) for line in replaced] == [[], [], ["/include"], []]


@pytest.mark.parametrize(
    "path, replacement",
    [
        ("/home/alice", "~"),
        ("/home/alice/", "~"),
        ("/home/alice//", "~"),
        ("/home/alice)", "~)"),
        ("/home/alice:", "~:"),
        ("/home/alicebob", "alicebob"),
        ("/home/alice.d", "alice.d"),
        ("/home/alice-old", "alice-old"),
        ("/home/alice_old", "alice_old"),
        ("/home/alice/notes", "notes"),
        ("/home/alice)/notes", "notes"),
        ("/srv/alice", "alice"),
        ("/srv/alice/", "alice"),
        ("/home/alice/notes/", "notes"),
        ("/", ""),
        # the home directory at the end of a path that begins before it: the last component would be the user name
        ("/usr/bin:/home/alice", "~"),
        ("/usr/bin:/home/alice)", "~)"),
        ("/usr/bin:/home/alice:", "~:"),
        ("/usr/bin:/home/alice/", "~"),
        ("/a,/home/alice", "~"),
        ("/a;/home/alice", "~"),
        ("/a=/home/alice", "~"),
        ("/mnt/home/alice", "~"),
        ("/home/alice/home/alice", "~"),
        ("/usr/bin:/home/alicebob", "alicebob"),
        ("/usr/bin:/home/alice:/usr/local/bin", "bin"),
        ("/usr/bin:/home/alice)/notes", "notes"),
    ],
)
def test_the_home_directory_becomes_a_tilde_only_where_its_name_ends(path, replacement):
    assert drive.last_component(path, "/home/alice") == replacement


def test_no_path_becomes_a_tilde_when_the_home_directory_is_the_root():
    assert [drive.last_component(path, "/") for path in ("/", "/:x", "/srv/", "/a:/")] == ["", ":x", "srv", "a:"]


def test_the_ledger_holds_no_user_name_of_a_home_directory_at_the_end_of_a_path(tmp_path, monkeypatch):
    home = tmp_path / "someone"
    monkeypatch.setenv("HOME", str(home))
    lines = [f"PATH=/usr/bin:{home}", f"/usr/bin:{home})", f"/a,{home}", f"x{home}:/usr/bin:{home}/"]
    assert drive.without_absolute_paths(lines) == ["PATH=~", "~)", "~", "x~:~"]


def test_the_ledger_holds_no_e_mail_address_that_the_replacement_of_a_path_makes():
    lines = ["x@/y", "mail to a.b@/srv/example.org", "x@/y/z/", "x@/home/someone and x@y/srv/z"]
    replaced = drive.without_absolute_paths(lines, "/home/someone")
    assert replaced == ["<e-mail address>", "mail to <e-mail address>", "<e-mail address>", "x@~ and <e-mail address>z"]
    assert not any(drive.E_MAIL_ADDRESS.search(line) for line in replaced)


def test_a_home_directory_that_the_steps_before_the_last_leave_becomes_a_tilde():
    # a home directory that ends with a character other than a letter, a digit, ".", "_", "+" or "-": the address a@b,
    # which the replacement of /b makes, begins directly after it, so that its replacement leaves the home directory.
    # With /home/x~, the "~" that replaces it then makes the whole name x~, the user name, which becomes "~" as well
    assert drive.without_absolute_paths("x/home/x~a@/b", "/home/x~") == "~<e-mail address>"
    assert drive.without_absolute_paths(["x/home/x$a@/b c", "x/home/x$a"], "/home/x$") == [
        "x~<e-mail address> c",
        "x/home/x$a",
    ]
    # the "~" that replaces one occurrence completes another, which is replaced as well
    assert drive.without_absolute_paths("Q/x/x/x~", "/x~") == "Q~"
    assert drive.without_absolute_paths("Q/home/x/home/x~a@/b", "/home/x~") == "Q~<e-mail address>"


@pytest.mark.parametrize(
    "text, home_directory, replacement",
    [
        # a path begins inside the home directory, after a component that ends with a character other than a letter,
        # a digit, ".", "_" or "-", so that the replacement of the path leaves the user name
        ("x/home/c++/someone", "/home/c++/someone", "x/home/c++~"),
        ("a/home/x+/someone", "/home/x+/someone", "a/home/x+~"),
        ("x/srv/a~/someone:x", "/srv/a~/someone", "x/srv/a~~:x"),
        # a combining accent, which \w does not match, as in a name stored decomposed
        ("(x/srv/cafe\u0301/someone)", "/srv/cafe\u0301/someone", "(x/srv/cafe\u0301~)"),
        # the user name is an earlier component of the home directory as well: the path after a letter is kept, and so
        # is what the first replacement of the e-mail addresses leaves, but not the user name in them
        ("x/home/homex", "/home/home", "x/~/homex"),
        ("x/home/home@b", "/home/home", "x/~/<e-mail address>"),
        ("z/a/a/x/a/a/x/ab", "/a/a/x/a", "z~/~/x/ab"),
        # the string held the user name outside the home directory as well, so that it is not replaced
        ("x/home/c++/someone and someone", "/home/c++/someone", "x/home/c++someone and someone"),
        ("x/home/homex /home", "/home/home", "x/home/homex home"),
        # the user name in the text that replaces an e-mail address is kept
        ("a@b x/home/address", "/home/address", "<e-mail address> x~"),
    ],
)
def test_the_user_name_that_the_steps_before_the_last_leave_becomes_a_tilde(text, home_directory, replacement):
    assert drive.without_absolute_paths(text, home_directory) == replacement


@pytest.mark.parametrize(
    "text, home_directory, replacement",
    [
        # the string holds the user name outside the home directory only in an e-mail address, which the first step
        # replaces, or in a part of an absolute path that the second step drops
        ("someone@example.org x/home/c++/someone", "/home/c++/someone", "<e-mail address> x/home/c++~"),
        ("/srv/someone/x x/home/c++/someone", "/home/c++/someone", "x x/home/c++~"),
        ("home@host x/home/homex", "/home/home", "<e-mail address> x/~/homex"),
        # the first step drops only a part of the occurrence: the address x@a ends at the "+" of a+b, and the address
        # b@c begins after the "!" of a!b, so that one character dropped, not every character or the first, is enough
        ("x@a+b x/home/c++/a+b", "/home/c++/a+b", "<e-mail address>+b x/home/c++~"),
        ("a!b@c x/home/c++/a!b", "/home/c++/a!b", "a!<e-mail address> x/home/c++~"),
        # the occurrence of the home directory that holds the user name overlaps the address: an address replaced by
        # a mask of its length would cut that occurrence, and the string would become x/home/<e-mail address>
        ("x/home/home@host", "/home/home", "x/~/<e-mail address>"),
        # the second step keeps the user name as the last component of a path, so that it is not replaced
        ("/srv/x/someone x/home/c++/someone", "/home/c++/someone", "someone x/home/c++someone"),
    ],
)
def test_an_occurrence_of_the_user_name_that_the_first_two_steps_drop_does_not_stop_the_last_step(
    text, home_directory, replacement
):
    assert drive.without_absolute_paths(text, home_directory) == replacement


@pytest.mark.parametrize(
    "text, dropped",
    [
        # an address, a path with a "/" at its end and a path that ends with the home directory and a rest
        ("a@b /srv/x/ /usr/bin:/home/someone)", {*range(3), *range(4, 9), 10, *range(12, 34)}),
        # the path of the text that the replacement of the address makes ends inside the text <e-mail address>, whose
        # characters have no position in the string
        ("/srv/a@b", set(range(8))),
        # x@ is no address, and the path /y keeps y
        ("x@/y", {2}),
        ("no path", set()),
    ],
)
def test_the_first_two_steps_drop_the_e_mail_addresses_and_the_parts_of_the_paths_that_they_do_not_keep(text, dropped):
    assert drive.dropped_positions(text, "/home/someone") == dropped


def test_occurrences_of_the_home_directory_that_overlap_become_one_tilde():
    # the home directory /a/a occurs twice in /a/a/a, so that one "~" for the first occurrence would leave "/a"
    assert drive.without_the_home_directory("x/a/a/a:x/a/ab/a/a", "/a/a") == "x~:x/a/ab~"
    assert drive.without_absolute_paths(["-I/home/home/home/include", "/a/home/home/home"], "/home/home") == [
        "-I~/include",
        "~",
    ]
    assert drive.without_the_home_directory("/a/a/a", "/") == "/a/a/a"


# --------------------------------------------------------------------------------------------------
# The user name in the ledger and in the committed copies: a bounded fuzz of both tools
# --------------------------------------------------------------------------------------------------
# The home directory /someone has one component, so that every path that ends with /someone, such as /srv/someone,
# ends with the home directory. The user name of /home/home and /a/a is an earlier component of the home directory as
# well, and the home directory occurs twice, overlapping, in /home/home/home and /a/a/a. A component of
# /home/c++/someone before the last ends with a character other than a letter, a digit, ".", "_" or "-", so that an
# absolute path can begin inside the home directory. The user name of /home/c++/a!b holds a character that an e-mail
# address does not, so that the first step can drop a part of an occurrence of it: its first character in x@a!b and
# its last in a!b@b.org. No user name is a word of "<e-mail address>" or of "untracked file <k>".
FUZZ_HOME_DIRECTORIES = (
    "/home/someone",
    "/someone",
    "/Users/some.one",
    "/srv/u1-x_y",
    "/home/home",
    "/a/a",
    "/home/c++/someone",
    "/home/c++/a!b",
)


def fuzz_strings(home_directory: str, count: int) -> List[str]:
    """``count`` strings, the same at every call, that each join 1 to 8 pieces: the home directory, its components
    with and without a "/" before them, other paths, characters that end an absolute path or that may begin one,
    characters of a name, parts of e-mail addresses and other characters, among them "+" and "~"."""
    random_generator = random.Random(f"fuzz strings for {home_directory}")
    components = home_directory.split("/")[1:]
    pieces = [home_directory, f"{home_directory}/", *components, *(f"/{component}" for component in components)]
    pieces += ["/", "//", ":", ",", ";", "=", "(", ")", " ", "'", '"', "@", "~", ".", "-", "_", "x", "1"]
    pieces += ["+", "$", "#", "%", "!", "&"]
    pieces += ["/usr/bin", "/srv", "a@", "@b.org", "-I", "PATH="]
    return ["".join(random_generator.choices(pieces, k=random_generator.randint(1, 8))) for _ in range(count)]


def fuzz_strings_with_a_dropped_user_name(home_directory: str, count: int) -> List[str]:
    """``count`` strings, the same at every call: the first ``count`` strings of fuzz_strings, each with a " " and a
    piece before or after it that holds the user name where a replacement drops it or keeps it: in an e-mail address,
    which the driver drops, after the "@" of one, where the driver drops the user name in part when it holds a
    character that an address does not, in a component of an absolute path before its last, which both tools drop,
    and in x/<user name>, which the copy drops as the name of an untracked file and the driver keeps."""
    random_generator = random.Random(f"fuzz strings with a dropped user name for {home_directory}")
    user_name = os.path.basename(home_directory)
    pieces = [f"{user_name}@b.org", f"a.{user_name}@b", f"x@{user_name}", f"/srv/{user_name}/x", f"/{user_name}//x"]
    pieces.append(f"x/{user_name}")
    joined = []
    for text in fuzz_strings(home_directory, count):
        piece = random_generator.choice(pieces)
        joined.append(f"{piece} {text}" if random_generator.random() < 0.5 else f"{text} {piece}")
    return joined


def whole_name(name: str) -> re.Pattern:
    """``name`` with no letter, digit, ".", "_" or "-" directly before or after it."""
    return re.compile(rf"(?<![\w.-]){re.escape(name)}(?![\w.-])")


def user_names_outside_the_home_directory(text: str, home_directory: str) -> List[re.Match]:
    """The occurrences of the user name, the last component of the home directory, as a whole name in ``text`` that lie
    inside no occurrence of the home directory, overlapping occurrences and those that a letter, a digit, ".", "_" or
    "-" follows included."""
    length = len(home_directory)
    starts = [occurrence.start() for occurrence in re.finditer(f"(?={re.escape(home_directory)})", text)]
    return [
        name
        for name in whole_name(os.path.basename(home_directory)).finditer(text)
        if not any(start <= name.start() and name.end() <= start + length for start in starts)
    ]


def holds_the_user_name_only_in_the_home_directory(text: str, home_directory: str) -> bool:
    """Whether every occurrence of the user name as a whole name in ``text`` lies inside an occurrence of the home
    directory, the earlier rule of both tools, which did not count an occurrence that the replacement drops; True for a
    text without one."""
    return not user_names_outside_the_home_directory(text, home_directory)


def holds_the_user_name_only_in_the_home_directory_or_dropped(
    text: str, home_directory: str, dropped: Callable[[], Set[int]]
) -> bool:
    """Whether every occurrence of the user name as a whole name in ``text`` lies inside an occurrence of the home
    directory or has a character at a position that ``dropped`` gives, which is called only for a text with an
    occurrence outside the home directory; True for a text without one."""
    outside = user_names_outside_the_home_directory(text, home_directory)
    positions = dropped() if outside else set()
    return all(not positions.isdisjoint(range(name.start(), name.end())) for name in outside)


def replaced_and_dropped(
    text: str, first_step: Optional[re.Pattern], written: Callable[[str], str], replaced_path: Callable[[str], str]
) -> Tuple[str, Set[int]]:
    """The text that a replacement makes of ``text`` that replaces every match of ``first_step`` by ``written`` of it
    and then every absolute path of the result by ``replaced_path`` of it, and the positions in ``text`` of the
    characters that it drops: those of every match and those of every path but the part that its replacement keeps,
    the last component of the path without the "/" at its end or, for a replacement "~" and a rest, that rest."""
    after_the_first_step, position = "", 0
    origin: List[Optional[int]] = []
    dropped: Set[int] = set()
    for match in first_step.finditer(text) if first_step is not None else ():
        after_the_first_step += text[position : match.start()] + written(match[0])
        origin += [*range(position, match.start()), *[None] * len(written(match[0]))]
        dropped.update(range(match.start(), match.end()))
        position = match.end()
    after_the_first_step += text[position:]
    origin += range(position, len(text))
    replaced, position = "", 0
    for path in re.finditer(r"(?<![\w.-])/[^\s\"']*", after_the_first_step):
        replacement = replaced_path(path[0])
        without_the_end = path[0].rstrip("/")
        last_component = without_the_end.split("/")[-1]
        if replacement != last_component:
            assert replacement.startswith("~") and without_the_end.endswith(replacement[1:]), path[0]
        kept_end = path.start() + len(without_the_end)
        kept_start = kept_end - (len(last_component) if replacement == last_component else len(replacement) - 1)
        dropped.update(
            origin[index]
            for index in range(path.start(), path.end())
            if not kept_start <= index < kept_end and origin[index] is not None
        )
        replaced += after_the_first_step[position : path.start()] + replacement
        position = path.end()
    return replaced + after_the_first_step[position:], dropped


def dropped_by_the_driver(text: str, home_directory: str) -> Set[int]:
    """The positions in ``text`` of the characters that the first two steps of the replacement of the driver drop,
    found by making that replacement anew."""
    replaced, dropped = replaced_and_dropped(
        text,
        drive.E_MAIL_ADDRESS,
        lambda _: "<e-mail address>",
        lambda path: drive.last_component(path, home_directory),
    )
    first_step = drive.E_MAIL_ADDRESS.sub("<e-mail address>", text)
    assert replaced == drive.TEXT_ABSOLUTE_PATH.sub(
        lambda path: drive.last_component(path[0], home_directory), first_step
    )
    return dropped


def dropped_by_the_copy(text: str, names: List[str], check) -> Set[int]:
    """The positions in ``text`` of the characters that the replacement of the copy drops with the names ``names`` of
    untracked files, found by making that replacement anew; none for a string that the check does not list, which the
    copy keeps."""
    if not check.is_listed(text):
        return set()
    sorted_names = sorted(set(names))
    longer_names_first = "|".join(map(re.escape, sorted(sorted_names, key=len, reverse=True)))
    name = re.compile(rf"(?<![\w.-])(?:{longer_names_first})(?![\w.-])") if names else None
    replaced, dropped = replaced_and_dropped(
        text, name, lambda match: f"untracked file {sorted_names.index(match) + 1}", check.last_component
    )
    assert replaced == check.replaced(text), text
    return dropped


@pytest.mark.parametrize("home_directory", FUZZ_HOME_DIRECTORIES)
def test_a_fuzz_of_the_strings_of_an_entry_leaves_no_user_name_home_directory_or_e_mail_address(home_directory):
    user_name = whole_name(os.path.basename(home_directory))
    home = re.compile(re.escape(home_directory) + r"(?![\w.-])")
    for text in [*fuzz_strings(home_directory, 10000), *fuzz_strings_with_a_dropped_user_name(home_directory, 3000)]:
        replaced = drive.without_absolute_paths(text, home_directory)
        # the last step replaces the user name where every occurrence of it lies inside the home directory or is
        # dropped by the first two steps, and so wherever every occurrence lies inside the home directory
        only_inside_or_dropped = holds_the_user_name_only_in_the_home_directory_or_dropped(
            text, home_directory, lambda: dropped_by_the_driver(text, home_directory)
        )
        assert drive.holds_the_user_name_only_inside_the_home_directory_or_dropped(text, home_directory) == (
            only_inside_or_dropped
        ), text
        assert only_inside_or_dropped or not holds_the_user_name_only_in_the_home_directory(text, home_directory), text
        if only_inside_or_dropped:
            assert user_name.search(replaced.replace("<e-mail address>", "\0")) is None, (text, replaced)
        assert drive.E_MAIL_ADDRESS.search(replaced) is None, (text, replaced)
        assert home.search(replaced) is None, (text, replaced)
        # the only absolute path that is left is the rest of a path after a "~" that replaced a home directory or the
        # user name
        for absolute_path in drive.TEXT_ABSOLUTE_PATH.finditer(replaced):
            assert replaced[absolute_path.start() - 1 : absolute_path.start()] == "~", (text, replaced)


@pytest.mark.parametrize("home_directory", FUZZ_HOME_DIRECTORIES)
def test_a_fuzz_of_the_strings_of_a_run_file_leaves_no_user_name_in_its_committed_copy(home_directory, monkeypatch):
    monkeypatch.setenv("HOME", home_directory)
    monkeypatch.setattr(copy_run_files, "compressed", lambda data: data)
    user_name = whole_name(os.path.basename(home_directory))
    first_component = home_directory.split("/")[1]
    # no untracked file, one whose name is a component of the home directory, one whose name overlaps it and one whose
    # name holds the user name
    for names in (
        [],
        [first_component],
        [f"x/{first_component}", "notes.md"],
        [f"x/{os.path.basename(home_directory)}"],
    ):
        check = copy_run_files.PathCheck([], [{"git_untracked_files": names}])
        for text in [*fuzz_strings(home_directory, 1500), *fuzz_strings_with_a_dropped_user_name(home_directory, 500)]:
            # the copy is refused where the replacement leaves the user name while every occurrence of it lies inside
            # the home directory or is dropped by the replacement, and so wherever every occurrence lies inside the
            # home directory
            only_inside_or_dropped = holds_the_user_name_only_in_the_home_directory_or_dropped(
                text, home_directory, lambda: dropped_by_the_copy(text, names, check)
            )
            if check.is_listed(text):
                assert check.holds_the_user_name_only_inside_the_home_directory_or_dropped(text) == (
                    only_inside_or_dropped
                ), text
            assert only_inside_or_dropped or not holds_the_user_name_only_in_the_home_directory(
                text, home_directory
            ), text
            for as_key in (False, True):
                parsed = {text: "a value"} if as_key else {"note": text}
                try:
                    committed, _ = copy_run_files.committed_copy("protocol.json", b"", parsed, check)
                except copy_run_files.Refused:
                    continue
                copy = json.loads(committed) if committed else parsed
                replacement = next(iter(copy)) if as_key else copy["note"]
                if only_inside_or_dropped:
                    outside_the_replaced_names = copy_run_files.REPLACED_NAME.sub("\0", replacement)
                    assert user_name.search(outside_the_replaced_names) is None, (text, replacement)
                assert home_directory not in replacement, (text, replacement)
                assert copy_run_files.NAMED_ABSOLUTE_PATH.search(replacement) is None, (text, replacement)


@pytest.mark.parametrize("home_directory", [*FUZZ_HOME_DIRECTORIES, "/"])
def test_the_driver_and_the_copy_replace_every_absolute_path_alike(home_directory, monkeypatch):
    assert drive.TEXT_ABSOLUTE_PATH.pattern == copy_run_files.ABSOLUTE_PATH.pattern
    assert drive.NAME_CHARACTER == copy_run_files.NAME_CHARACTER == r"[\w.-]"
    monkeypatch.setenv("HOME", home_directory)
    check = copy_run_files.PathCheck([], [])
    texts = [text for directory in FUZZ_HOME_DIRECTORIES for text in fuzz_strings(directory, 1000)]
    texts += [
        text for directory in FUZZ_HOME_DIRECTORIES for text in fuzz_strings_with_a_dropped_user_name(directory, 300)
    ]
    paths = {match[0] for text in texts for match in drive.TEXT_ABSOLUTE_PATH.finditer(text)}
    for path in sorted(paths):
        assert drive.last_component(path, home_directory) == check.last_component(path), path
        assert drive.kept_part(path, home_directory) == check.kept_part(path), path
    # where the two replacements drop the same characters, in a string without an e-mail address, which the copy does
    # not replace, and with a check without names of untracked files, which the driver does not replace, the two tools
    # judge alike whether every occurrence of the user name lies inside the home directory or is dropped; each says
    # that it does wherever every occurrence lies inside the home directory
    for text in texts:
        only_inside_or_dropped = drive.holds_the_user_name_only_inside_the_home_directory_or_dropped(
            text, home_directory
        )
        if drive.E_MAIL_ADDRESS.search(text) is None:
            assert drive.dropped_positions(text, home_directory) == check.dropped_positions(text), text
            assert only_inside_or_dropped == check.holds_the_user_name_only_inside_the_home_directory_or_dropped(
                text
            ), text
        if home_directory != "/" and holds_the_user_name_only_in_the_home_directory(text, home_directory):
            assert only_inside_or_dropped, text
            assert check.holds_the_user_name_only_inside_the_home_directory_or_dropped(text), text


def test_the_help_says_that_no_rerun_follows_the_stop_that_leaves_a_task_seed_without_a_rule():
    completed = subprocess.run([sys.executable, str(DRIVER), "--help"], capture_output=True, text=True, check=True)
    help_text = " ".join(completed.stdout.split())
    assert (
        "Started again, the driver goes on: it makes the rerun after an exclusion or a stop and the next task seed"
        " after a refused or failed copy. After the exclusion or the stop that leaves the task seed without a rule"
        " (above), its LARGEST_STOPS_OF_KIND_B-th stop of kind (b) or its LARGEST_STOPS_OF_KIND_A-th of kind (a), it"
        " makes no rerun and goes on with the next task seed."
    ) in help_text
    assert (drive.LARGEST_STOPS_OF_KIND_A, drive.LARGEST_STOPS_OF_KIND_B) == (2, 4)


def test_the_default_output_root_is_the_parent_of_the_default_output_directory_of_a_run():
    import evolve_update_rules

    parser = evolve_update_rules.build_argument_parser()
    arguments = evolve_update_rules.resolve_arguments(
        parser, parser.parse_args(["--task-seed", "101", "--search-seed", "101"])
    )
    assert Path(arguments.output_dir) == Path(drive.DEFAULT_OUTPUT_ROOT) / drive.run_name(101)


def test_an_attempt_that_the_driver_did_not_end_is_judged_when_the_driver_starts_again(setup):
    setup.behave("waits_for_release", "finished")
    config = setup.configuration("pilot", [101, 102])
    try:
        kill_the_driver_while_the_run_waits(setup, config)
        # the run goes on without the driver, and the driver refuses to start beside it
        run_process = int((setup.fakes / "waiting").read_text())
        assert drive.running_runs(setup.runs_checkout) == [run_process]
        assert drive.main([str(config)]) == drive.EXIT_STATUS_RUN_RUNNING
        assert [entry["event"] for entry in setup.ledger()] == ["started"]
    finally:
        (setup.fakes / "release").touch()
    wait_for(lambda: not drive.running_runs(setup.runs_checkout))
    assert drive.main([str(config)]) == 0
    ledger = setup.ledger()
    events = [(entry["task_seed"], entry["attempt"], entry["event"]) for entry in ledger]
    assert events == [(101, 1, "started"), (101, 1, "ended"), (102, 1, "started"), (102, 1, "ended")]
    started, ended = ledger[0], ledger[1]
    assert started["command"] == ["python", *setup.calls()[0]]
    assert started["log_file"] == ended["log_file"] == f"artifacts/update_rules_logs/{drive.run_name(101)}_1.log"
    assert (ended["outcome"], ended["note"]) == ("finished", drive.JUDGED_AT_THE_NEXT_START)
    assert ended["files_changed_during_the_attempt"] == []
    assert len(setup.calls()) == 2


# a run whose command line names evolve_update_rules.py and that forks a child that never calls exec, so that the child
# keeps the command line and the working directory of the run; the run prints the process id of the child
RUN_THAT_FORKS = (
    "import os, time\n"
    "child = os.fork()\n"
    "if child == 0:\n"
    "    time.sleep(60)\n"
    "    os._exit(0)\n"
    "print(child, flush=True)\n"
    "time.sleep(60)\n"
)


def test_a_process_that_a_run_forked_is_part_of_the_run_until_the_run_ends(setup, capsys):
    # as a worker process of the start method spawn is between its fork and its exec, and as the child that the fake
    # interpreter forks for sleep is before its exec
    def start(code: str, **options) -> subprocess.Popen:
        command = [sys.executable, "-c", code, "evolve_update_rules.py"]
        return subprocess.Popen(command, cwd=setup.runs_checkout, start_new_session=True, **options)

    run = start(RUN_THAT_FORKS, stdout=subprocess.PIPE, text=True)
    other_run = start("import time\ntime.sleep(60)\n")
    try:
        child = int(run.stdout.readline())
        assert Path(f"/proc/{child}/cmdline").read_bytes() == Path(f"/proc/{run.pid}/cmdline").read_bytes()
        assert sorted(drive.running_runs(setup.runs_checkout)) == sorted([run.pid, other_run.pid])
        # once its run has ended, the process is a run of its own, beside which the driver does not start
        run.kill()
        run.wait()
        drive.kill_process_group(other_run.pid, signal.SIGKILL)
        other_run.wait()
        assert drive.running_runs(setup.runs_checkout) == [child]
        assert drive.main([str(setup.configuration("pilot", [101]))]) == drive.EXIT_STATUS_RUN_RUNNING
        assert (
            f"a run is running in runs_checkout (process ids [{child}]); not starting; the driver is started again once"
            " the run has ended, and the time limit of a run that goes on after its driver stopped is kept by hand"
            " (section 7)\n"
        ) in capsys.readouterr().err
        assert (setup.ledger(), setup.calls()) == ([], [])
    finally:
        for process in (run, other_run):
            drive.kill_process_group(process.pid, signal.SIGKILL)
            process.wait()
        run.stdout.close()


def test_a_file_that_changes_while_the_driver_is_stopped_during_an_attempt_is_found_at_the_next_start(setup):
    setup.behave("waits_for_release", "finished")
    config = setup.configuration("pilot", [101, 102])
    try:
        kill_the_driver_while_the_run_waits(setup, config)
        (setup.fakes / "watched" / "added_meanwhile.py").write_text("# added while the driver was stopped\n")
    finally:
        (setup.fakes / "release").touch()
    wait_for(lambda: not drive.running_runs(setup.runs_checkout))
    assert drive.main([str(config)]) == drive.EXIT_STATUS_FILE_CHANGED
    ended = setup.ended()
    assert [entry["files_changed_during_the_attempt"] for entry in ended] == [["watched_0/added_meanwhile.py"]]
    # the run finished, but a file changed during its attempt: it is excluded and not copied to the results checkout
    assert (ended[0]["outcome"], ended[0]["exclusion_reason"]) == ("excluded", drive.FILES_CHANGED_DURING_THE_ATTEMPT)
    assert ended[0]["note"] == drive.JUDGED_AT_THE_NEXT_START and "publish_output" not in ended[0]
    copy = "artifacts/update_rules_stopped/task_seed_101_search_seed_101_1"
    assert ended[0]["stopped_copy"] == {"copy": copy, "files": RUN_FILES_OF_A_FAKE_RUN}
    assert not (setup.results_checkout / "results/update_rules/pilot").exists()
    assert len(setup.calls()) == 1


def test_a_run_that_ends_with_a_traceback_after_the_driver_stopped_is_a_stop_of_kind_a(setup):
    setup.behave("waits_then_traceback", "finished")
    config = setup.configuration("pilot", [101])
    try:
        kill_the_driver_while_the_run_waits(setup, config)
    finally:
        (setup.fakes / "release").touch()
    wait_for(lambda: not drive.running_runs(setup.runs_checkout))
    assert drive.main([str(config)]) == 0
    first, second = setup.ended()
    assert (first["outcome"], first["note"]) == ("stopped_kind_a", drive.JUDGED_AT_THE_NEXT_START)
    assert first["last_log_lines"][-1] == "RuntimeError: a fake failure after the driver stopped"
    copy = f"artifacts/update_rules_stopped/{drive.run_name(101)}_1"
    assert first["stopped_copy"] == {"copy": copy, "files": ["protocol.json"]}
    assert "--overwrite-output-dir" in setup.calls()[1]
    assert second["outcome"] == "finished"


def test_a_git_command_that_fails_for_a_while_is_tried_again(setup, monkeypatch, capsys):
    monkeypatch.setattr(drive, "GIT_WAIT_SECONDS", (0.5,) * 8)
    lock = setup.results_checkout / ".git" / "index.lock"
    lock.touch()
    remover = threading.Timer(1.0, lock.unlink)
    remover.start()
    try:
        setup.behave("finished")
        assert drive.main([str(setup.configuration("pilot", [101]))]) == 0
    finally:
        remover.join()
    assert [entry["event"] for entry in setup.ledger()] == ["started", "ended"]
    assert len(setup.commits()) == 2
    assert "git add failed, trying again" in capsys.readouterr().err


def test_a_git_command_that_keeps_failing_stops_the_driver_and_leaves_no_entry(setup):
    lock = setup.results_checkout / ".git" / "index.lock"
    lock.touch()
    setup.behave("finished")
    config = setup.configuration("pilot", [101])
    with pytest.raises(RuntimeError, match="git add -- results/update_rules/ledger.jsonl failed"):
        drive.main([str(config)])
    assert not (setup.results_checkout / LEDGER).exists()
    assert setup.calls() == []
    lock.unlink()
    assert drive.main([str(config)]) == 0
    assert [(entry["attempt"], entry["event"]) for entry in setup.ledger()] == [(1, "started"), (1, "ended")]


def test_every_commit_of_the_ledger_is_pushed(setup):
    origin = setup.root / "origin.git"
    git(setup.root, "init", "-q", "--bare", str(origin))
    git(setup.results_checkout, "remote", "add", "origin", str(origin))
    setup.behave("finished")
    assert drive.main([str(setup.configuration("pilot", [101], push=True))]) == 0
    assert git(origin, "log", "--format=%s", "main").splitlines() == [
        "End attempt 1 of the pilot run at task seed 101: finished (run files added)",
        "Start attempt 1 of the pilot run at task seed 101",
        "Start the results",
    ]


def test_a_push_that_fails_does_not_stop_the_driver_but_shows_in_its_exit_status(setup, capsys):
    git(setup.results_checkout, "remote", "add", "origin", str(setup.root / "missing.git"))
    setup.behave("finished", "finished")
    assert drive.main([str(setup.configuration("pilot", [101, 102], push=True))]) == drive.EXIT_STATUS_NOT_PUSHED
    assert len(setup.ledger()) == 4
    error = capsys.readouterr().err
    # after the start of a run, after an end entry and before the driver ends
    assert "; the next push carries this commit\n" in error
    after_an_end_entry = (
        "; the next push carries this commit; the driver pushes once more when it has gone through the task seeds or"
        " stopped at one of them, but not when an exception, an interrupt or another signal ends it\n"
    )
    assert after_an_end_entry in error
    assert error.rstrip().endswith("; origin lacks commits of results_checkout, which are pushed by hand")


def test_a_push_that_does_not_end_is_ended_and_does_not_stop_the_driver(setup, monkeypatch, capsys):
    monkeypatch.setattr(drive, "PUSH_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(drive, "PUSH_WAIT_SECONDS", ())
    for name in ("GIT_SSH", "GIT_SSH_COMMAND"):
        monkeypatch.delenv(name, raising=False)
    # a push over ssh whose ssh command never ends, as when a host asks for a password or does not answer
    git(setup.results_checkout, "remote", "add", "origin", "ssh://git.invalid/results.git")
    git(setup.results_checkout, "config", "core.sshCommand", "sleep 30 #")
    setup.behave("finished")
    started = time.monotonic()
    assert drive.main([str(setup.configuration("pilot", [101], push=True))]) == drive.EXIT_STATUS_NOT_PUSHED
    assert time.monotonic() - started < 20
    assert [entry["event"] for entry in setup.ledger()] == ["started", "ended"]
    assert "git push failed: no end after 0.5 s" in capsys.readouterr().err


def test_a_check_of_the_end_of_a_run_that_fails_stops_the_driver_without_judging_the_attempt(setup):
    (setup.runs_checkout / "scripts" / "summarize_update_rule_runs.py").write_text("raise ImportError('a fake one')\n")
    git(setup.runs_checkout, "commit", "-q", "-a", "-m", "Break the summary script")
    setup.head = git(setup.runs_checkout, "rev-parse", "HEAD").strip()
    setup.behave("finished")
    with pytest.raises(RuntimeError, match="the check whether the run of task seed 101 finished failed"):
        drive.main([str(setup.configuration("pilot", [101]))])
    assert [entry["event"] for entry in setup.ledger()] == ["started"]


@pytest.mark.parametrize(
    "lines, ended_by_the_driver, outcome",
    [
        ([*TRACEBACK_LOG_LINES, "    main()", "RuntimeError: a fake failure"], False, "stopped_kind_a"),
        (
            [*TRACEBACK_LOG_LINES, "    main()", "torch.OutOfMemoryError: out of memory", "", ""],
            False,
            "stopped_kind_a",
        ),
        ([*TRACEBACK_LOG_LINES, "MemoryError"], False, "stopped_kind_a"),
        (
            [
                *TRACEBACK_LOG_LINES,
                "ValueError: one",
                "",
                "During handling of the above exception, another exception occurred:",
            ]
            + ["", *TRACEBACK_LOG_LINES, "    ^^^^^^", "KeyError: 'two'"],
            False,
            "stopped_kind_a",
        ),
        ([*TRACEBACK_LOG_LINES, "    main()", "RuntimeError: a fake failure"], True, "stopped_kind_b"),
        ([*TRACEBACK_LOG_LINES, "    main()", "KeyboardInterrupt"], False, "stopped_kind_b"),
        (CODE_CHANGE_IN_THE_MAIN_PROCESS, False, "stopped_kind_b"),
        (CODE_CHANGE_IN_A_WORKER_PROCESS, False, "stopped_kind_b"),
        ([*CODE_CHANGE_IN_THE_MAIN_PROCESS, *ANOTHER_EXCEPTION_DURING_ITS_HANDLING], False, "stopped_kind_a"),
        ([*TRACEBACK_LOG_LINES, "KeyboardInterrupt", *ANOTHER_EXCEPTION_DURING_ITS_HANDLING], False, "stopped_kind_a"),
        ([*TRACEBACK_LOG_LINES, "another_module.CodeChangedDuringRun: a message"], False, "stopped_kind_a"),
        ([*TRACEBACK_LOG_LINES, "CodeChangedDuringRun: a message"], False, "stopped_kind_a"),
        (
            [*TRACEBACK_LOG_LINES, "RuntimeError: a fake failure", "warnings.py:1: ResourceWarning: a warning"],
            False,
            "stopped_kind_b",
        ),
        ([*TRACEBACK_LOG_LINES, "RuntimeError: a message", "over two lines"], False, "stopped_kind_b"),
        ([*TRACEBACK_LOG_LINES, "    main()"], False, "stopped_kind_b"),
        (["Traceback (most recent call last):", "RuntimeError: no lines of the traceback"], False, "stopped_kind_b"),
        (["generation 3 of 40"], False, "stopped_kind_b"),
        ([], False, "stopped_kind_b"),
    ],
    ids=[
        "a_traceback",
        "a_traceback_and_empty_lines",
        "a_memory_error",
        "a_chained_traceback",
        "a_traceback_of_a_run_that_the_driver_ended",
        "a_keyboard_interrupt",
        "a_code_change_in_the_main_process",
        "a_code_change_in_a_worker_process",
        "another_exception_during_the_handling_of_a_code_change",
        "another_exception_during_the_handling_of_a_keyboard_interrupt",
        "an_exception_of_another_module_with_the_name_of_the_class",
        "an_exception_with_the_name_of_the_class_without_its_module",
        "a_warning_after_the_traceback",
        "an_exception_over_two_lines",
        "a_log_cut_off_inside_its_traceback",
        "a_traceback_without_its_lines",
        "no_traceback",
        "an_empty_log",
    ],
)
def test_the_kind_of_a_stop_is_read_from_the_end_of_its_log(lines, ended_by_the_driver, outcome):
    assert drive.kind_of_stop("\n".join(lines) + "\n", ended_by_the_driver) == outcome


def test_a_run_is_judged_by_the_read_run_of_the_run_checkout(small_update_rule_run, tmp_path):
    source = small_update_rule_run.output_directory
    protocol = json.loads((source / "protocol.json").read_text())
    setup = make_setup(
        tmp_path,
        summary_script=REPOSITORY_ROOT / "scripts" / "summarize_update_rule_runs.py",
        source_files=[*protocol["code"]["source_file_sha256"], copy_run_files.CONFIG_FILE],
    )
    # the small run as it would be after a run in the run checkout; a copy whose summary.json holds another
    # selection.json, which read_run refuses
    protocol, selection, summary = (json.loads((source / name).read_text()) for name in JSON_FILE_NAMES)
    for code in (protocol["code"], summary["code_at_end"]):
        code.update(git_commit=setup.head, git_changed_tracked_files=[], git_untracked_files=[])
    summary.update(code_changed_during_run=False, code_differences=[], protocol=protocol, selection=selection)
    for template, summary_selection in (("finished", selection), ("refused", {})):
        directory = setup.fakes / "templates" / template
        directory.mkdir(parents=True)
        files = (protocol, selection, {**summary, "selection": summary_selection})
        for name, content in zip(JSON_FILE_NAMES, files):
            (directory / name).write_text(json.dumps(content, indent=1, allow_nan=False))
        shutil.copyfile(source / "per_problem_log_ratios.json.gz", directory / "per_problem_log_ratios.json.gz")
    setup.behave("copies_template refused", "copies_template finished")
    compared = copy_run_files.LIBRARY_NAMES + copy_run_files.BUILD_ENTRIES
    expected_environment = {name: protocol["environment"][name] for name in compared}
    expected_arguments = {
        name: value
        for name, value in protocol["arguments"].items()
        if name not in copy_run_files.ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL
    }
    config = setup.configuration(
        "confirmatory", [3], expected_environment=expected_environment, expected_arguments=expected_arguments
    )
    assert drive.main([str(config)]) == 0
    assert [entry["outcome"] for entry in setup.ended()] == ["stopped_kind_b", "finished"]
    manifest = json.loads(
        (setup.results_checkout / "results/update_rules/runs/task_seed_3_search_seed_3/manifest.json").read_text()
    )
    template_protocol = (setup.fakes / "templates" / "finished" / "protocol.json").read_bytes()
    assert manifest["files"][0]["original_sha256"] == hashlib.sha256(template_protocol).hexdigest()


def test_the_help_names_every_key_of_the_configuration():
    completed = subprocess.run([sys.executable, str(DRIVER), "--help"], capture_output=True, text=True, check=True)
    for key in drive.CONFIGURATION_KEYS:
        assert f"\n  {key} " in completed.stdout
