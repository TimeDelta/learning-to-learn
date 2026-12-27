"""Make the pilot or the confirmatory runs of evolve_update_rules.py one after another, rerun the runs that stop as
section 7 of docs/preregistration_update_rules.md says, commit the files of every finished run and record every
attempt in a committed ledger.

    python scripts/drive_update_rule_runs.py CONFIG.json

CONFIG.json is a JSON object with exactly these keys (CONFIGURATION_KEYS):

  stage                "pilot" or "confirmatory"
  runs_checkout        the run checkout of section 7, a detached git worktree at the commit of the runs; every run
                       starts in its top directory
  python_executable    the interpreter of the runs
  run_arguments        the arguments of evolve_update_rules.py that follow --task-seed <t> --search-seed <t> in the
                       command of section 5, a list of strings; none of them may be an option that the driver sets
                       (OPTIONS_SET_BY_THE_DRIVER) or an abbreviation of one, which argparse would take for it
  task_seeds           the task seeds of the stage in the order of their runs, a list of integers that is not empty;
                       the search seed of a run is its task seed. The confirmatory runs take none of the task seeds
                       of the gate, the pilot and the cost estimate (TASK_SEEDS_OF_OTHER_STAGES)
  output_root          the parent of the run directories, relative to runs_checkout: artifacts/update_rules_pilot for
                       the pilot, which may not use DEFAULT_OUTPUT_ROOT; for the confirmatory runs DEFAULT_OUTPUT_ROOT,
                       artifacts/update_rules, the parent of the default output directory that resolve_arguments of
                       evolve_update_rules.py gives a run
  pass_output_dir      true for the pilot, whose command adds --output-dir <output_root>/<run name>, and false for the
                       confirmatory runs (section 5)
  stopped_root         where the copies of the directories of stopped and excluded runs go, relative to
                       runs_checkout (artifacts/update_rules_stopped)
  log_root             where the logs go, relative to runs_checkout (artifacts/update_rules_logs)
  results_checkout     the results checkout of section 7, where the ledger and the files of the runs are committed
  ledger               the ledger, relative to results_checkout, with one JSON object per line
  results_root         where copy_run_files.py run puts the files of each finished run, relative to
                       results_checkout: results/update_rules/pilot for the pilot,
                       results/update_rules/pilot_after_fix_<m> for a pilot made again after a fix (section 5) and
                       results/update_rules/runs for the confirmatory runs
  git_commit           the commit of the runs, as git rev-parse HEAD prints it in runs_checkout
  push                 whether every commit of the ledger is pushed
  push_target          the refspec of that push to the remote origin of results_checkout, not empty when push is true
  commit_trailer       lines added as they are to the message of every commit of the ledger, or ""
  environment          variables added to the environment of every run, names and values strings, normally {}
  expected_environment the version of each library and the value of each build entry that section 4 gives, a JSON
                       object as --expected-environment of copy_run_files.py run takes it
  expected_arguments   the value of every argument that defines the protocol (sections 4 and 5), a JSON object as
                       --expected-arguments of copy_run_files.py run takes it
  publish_script       the path of scripts/copy_run_files.py
  watched_directories  directories, besides the tracked files of runs_checkout, whose files must not change during an
                       attempt, for example the site-packages directory of the interpreter

No path relative to a checkout holds the component "..", so that each stays inside its checkout.

What the driver does
--------------------
For each task seed t in turn it makes attempts until the run has finished or the task seed is without a rule. Attempt k
starts, in runs_checkout, the command of section 5: python_executable evolve_update_rules.py --task-seed t --search-seed
t, then run_arguments, then --output-dir <output_root>/<run name> for the pilot and --overwrite-output-dir for a rerun.
Its standard output and standard error go together to <log_root>/task_seed_<t>_search_seed_<t>_<k>.log. The attempts of
a task seed are numbered over all entries of the stage in the ledger, and its stops and its finished run count among the
attempts at git_commit alone. So after a fix of the pilot, which is a new commit of the runs with a new runs_checkout
and a new results_root, the log numbers go on and the stops are counted anew (section 5); a rerun is an attempt after
an attempt at git_commit whose run started. The run starts in a session of its own and goes on when the driver stops,
so that neither a signal to the terminal of the driver nor its end stops the run. A run whose process has not ended
RUN_TIME_LIMIT_SECONDS after its start is ended by SIGTERM to its process group, which holds its process and its worker
processes, and by SIGKILL to that group when it has not ended KILL_WAIT_SECONDS later.

The rules of section 7. The run has finished when the attempt wrote summary.json (its state, below, differs from the
state before the attempt) and read_run of scripts/summarize_update_rule_runs.py in runs_checkout accepts its directory,
whatever the exit status of the process; a check that fails for another reason than a refusal of read_run stops the
driver without judging the attempt. So the files of an earlier run in the directory never make an attempt that stopped
early look finished. Otherwise the run has stopped. The stop is of kind (a) when the log ends with a Python traceback
(log_ends_with_a_traceback) whose exception is not one of EXCEPTIONS_OF_STOPS_OF_KIND_B (KeyboardInterrupt and
update_rule_evaluation.CodeChangedDuringRun, the stop of a run whose code changed while it ran), the attempt wrote
protocol.json, the driver did not end the run and no file changed during the attempt (below); every other stop is of
kind (b), a stop before protocol.json among them, since no rule is scored before the run writes it. A finished run is
copied to <results_root>/task_seed_<t>_search_seed_<t> of results_checkout with python_executable -I publish_script run,
with expected_environment and expected_arguments, and committed in the same commit as the end entry of its attempt. The
copy also checks the exclusion rule of section 7 as the files of the run show it, and a run that it excludes counts as
a stop of kind (b). A run that finished during an attempt in which a file changed is excluded and not copied to
results_checkout, and it counts so too. After each stop and each exclusion the whole run directory, when there is one,
is copied to <stopped_root>/<directory name>_<n>, n being the smallest number from 1 on for which no copy exists. The
task seed is without a rule once it has LARGEST_STOPS_OF_KIND_A stops of kind (a) or LARGEST_STOPS_OF_KIND_B stops of
kind (b); until then the run is made again.

An attempt whose process never started is no stop: its end entry has the outcome not_started, and the next attempt has
the next number. It is recorded so when the start of the process fails and, at the next start of the driver, for an
attempt that the ledger shows as started without the file that the driver writes once the process has started.

The driver stops, so that a person examines the attempt before another run starts, after a run that the copy excludes or
refuses or whose copy ends with an exit status other than 0, 2 and 3, as after an exception (a failed copy; exit status
3), after an attempt during which a file changed or whose log holds the line of the exception
update_rule_evaluation.CodeChangedDuringRun anywhere, also before a warning or another exception (names_a_code_change;
exit status 4) and after a stop before the run wrote protocol.json, the stop that a fault of the setup of the runs gives
every run (exit status 6). Before the driver is started again, the cause of an exclusion, of a change or of a stop
before protocol.json is removed and listed in section 8.2 (section 7). During the confirmatory runs, which are made at
one commit (below), a cause that only a change of a file of the commit of the runs can remove is listed there and not
removed: the driver is started again, and the stops of the task seed count as above. After a refused copy, the copy is
made by hand as section 6 and the help of copy_run_files.py say, committed with named paths and listed in section 8.2
(section 7); after a failed copy, which section 7 does not name, the cause is removed and listed in section 8.2 and the
copy is then made by hand in the same way. For the changed files, the driver records before each attempt the state
(size, modification time and change time, st_ctime_ns, which os.utime cannot set, unlike the modification time; a
program that may set the system clock can set it back) of every tracked file of runs_checkout and of every file under
watched_directories outside __pycache__ directories, with the state of protocol.json and summary.json of the run
directory (with the inode number), and compares it after the attempt. The end entry names every file that changed,
appeared or disappeared, as checkout/<path> or watched_<i>/<path>. Once the process of an attempt has started, the
state from before it is written beside its log, as task_seed_<t>_search_seed_<t>_<k>.state.json in log_root, so that
an attempt judged at the next start is checked as well. Started again, the driver goes on: it makes the rerun after an
exclusion or a stop and the next task seed after a refused or failed copy. After the exclusion or the stop that leaves
the task seed without a rule (above), its LARGEST_STOPS_OF_KIND_B-th stop of kind (b) or its LARGEST_STOPS_OF_KIND_A-th
of kind (a), it makes no rerun and goes on with the next task seed.

An attempt that the ledger shows as started and not ended (the driver or the machine stopped during it) is judged by
these rules when the driver starts again; when it started at another commit than git_commit (an attempt of the pilot:
the driver refuses to start when the ledger holds confirmatory attempts at another commit, below), the driver refuses to
go on (exit status 2) when it reaches its task seed, so that it is judged with the configuration of its commit. The
driver refuses to start (exit status 5) while another driver holds the lock of runs_checkout or of results_checkout
(LOCK_FILE_NAME in the git directory of each, taken with flock for the life of the driver) or while a process whose
command line names evolve_update_rules.py runs in runs_checkout, which it finds in /proc; the time limit of such a run
is kept by hand. It also refuses to start (exit status 2) when the configuration is not as above, when runs_checkout is
not at git_commit or has changed tracked files, when results_checkout, python_executable, publish_script or a watched
directory is missing, when git in results_checkout has no identity for a commit, ignores the ledger or results_root or,
with push, has no remote origin, when publish_script refuses the expected values, when the ledger differs from its last
commit in results_checkout or holds what no driver writes (a line that is not a JSON object, an entry without a key of
LEDGER_ENTRY_KEYS or of KEYS_OF_AN_EVENT, an event other than started and ended, two entries of the same event of an
attempt, attempt numbers of a stage and task seed that do not run from 1 without a gap, an attempt without a started
entry or an attempt without an ended entry before the last attempt of its stage and task seed) and when the ledger holds
confirmatory attempts at another commit than git_commit (the confirmatory runs are made at one commit). It also refuses
to go on (exit status 2) when it reaches a task seed whose run directory exists before an attempt at git_commit that is
not a rerun (above): the first attempt of the task seed at git_commit or one after attempts at git_commit that all have
the outcome not_started. When it refuses to go on, every task seed before that one has a finished run or is without a
rule at git_commit.

The ledger
----------
The driver appends an entry with the event "started" before an attempt and one with the event "ended" after it, and
commits the ledger after each. A start entry records the commit, the command, with the interpreter written as python,
the variables of environment and the log. An end entry records the command, the exit status, the name of the signal that
ended the process, whether the driver ended it and whether that took SIGKILL, the seconds, the log, the outcome
(finished, excluded, stopped_kind_a, stopped_kind_b or not_started), the number of tracked files of runs_checkout and of
files under watched_directories outside __pycache__ directories whose state the driver recorded before the attempt
(watched_file_count, which leaves out protocol.json and summary.json of the run directory), the files that changed and
the output of the copy, or, for a run that finished during an attempt in which a file changed, the exclusion_reason
FILES_CHANGED_DURING_THE_ATTEMPT in place of that output; after a stop it records the last LAST_LOG_LINE_COUNT lines of
the log and, after a stop or an exclusion, the copy of the run directory with the names of its files. The end entry of
an attempt judged at the next start holds a note in place of the command, which its start entry holds, and of the exit
status, the signal and the seconds, which the driver cannot know then. Every commit names its paths (git commit --only),
so that changes staged by hand in results_checkout stay out of it. When git add or git commit fails, both are tried
again after each wait of GIT_WAIT_SECONDS, and a commit of the paths that a person made meanwhile counts as the commit;
when they still fail or the driver is interrupted, the entry is taken out of the ledger and out of the index and the
driver stops with an error. A driver that is killed between the append and the commit leaves the entry uncommitted, and
the next start refuses (above). A push has no terminal to ask on and is ended when it takes longer than
PUSH_TIMEOUT_SECONDS; one that fails is tried again after each wait of PUSH_WAIT_SECONDS and then left to the next push,
so the push never stops the driver. When the driver has gone through the task seeds or stopped at one of them
(make_the_runs), it pushes once more and ends with exit status 7 when that push fails and nothing else went wrong; it
makes no last push when it refuses to start before its first task seed (exit status 2 or 5) or when an exception, an
interrupt or another signal ends it. In the strings of an entry, every e-mail address (E_MAIL_ADDRESS, also one without
a domain) is replaced by <e-mail address>. Then every absolute path (TEXT_ABSOLUTE_PATH: a "/" that follows no letter,
digit, ".", "_" or "-" (NAME_CHARACTER), up to the next whitespace character or quote, as section 6 defines an absolute
path) is replaced as last_component says: with every "/" at its end taken off, by "~" and a rest when it ends with the
home directory and a rest that is empty or begins with a character other than a letter, a digit, ".", "_" or "-" (a
parenthesis or a colon, for example) and holds no "/", wherever the home directory begins in the path; otherwise by its
last component. So the home directory is not replaced by its last component, the user name, also after another path, as
in PATH=/usr/bin:<home directory>; a path below the home directory, such as <home directory>/x, is replaced by its last
component, x, as in section 6. A home directory that is still left, after a letter, a digit, ".", "_" or "-"
(-I<home directory>/include, for example), is then replaced by "~" as well, and occurrences of it that overlap (/a/a/a
holds the home directory /a/a twice) by one "~". Then every e-mail address is replaced by <e-mail address> once more:
one that the replacement of a path made, such as x@y from x@/y. Last, until the string no longer changes, every home
directory that is still left is replaced by "~" and then, when every occurrence of the user name, the last component of
the home directory, as a whole name (with no letter, digit, ".", "_" or "-" directly before or after it) in the string
of the entry lies inside an occurrence of the home directory or has a character that the first two steps drop, so is
every occurrence of the user name as a whole name outside the texts <e-mail address> (without_the_user_name). The first
two steps drop every character of an e-mail address and, of an absolute path of the string that the first step makes,
the part before the suffix that last_component keeps and every "/" that it takes off at its end (dropped_positions). In
the examples, <user name> stands for a user name that the rest of the example does not hold as a whole name, such as
someone: the user name of <user name>@example.org is dropped, and so is that of /srv/<user name>/x, which the second
step makes x.
The steps before leave the home directory when a "~" that replaces one occurrence completes another, as in Q/x/x/x~ with
the home directory /x~, which becomes Q~, or when the second replacement of the e-mail addresses leaves one without such
a character after it, as in x/home/x~a@/b with the home directory /home/x~. They leave the user name when a path begins
inside the home directory, after a component of it before the last that ends with a character other than a letter, a
digit, ".", "_" or "-", as in x/home/c++/<user name> with the home directory /home/c++/<user name>, which becomes
x/home/c++~, and when the user name is an earlier component of the home directory as well: with the home directory
/home/home, x/home/homex becomes x/~/homex. An occurrence of the user name that the first two steps drop does not stop
the last step: with the home directory /home/c++/<user name>, the string "/srv/<user name>/x x/home/c++/<user name>"
becomes "x x/home/c++~" and, with the home directory /home/home, "home@host x/home/homex" becomes
"<e-mail address> x/~/homex". A "~" that replaces a home directory can complete the user name as well: x/home/x~a@/b
becomes x~<e-mail address> and then ~<e-mail address>. No step writes a "~" when the home directory is "/". So the
ledger holds no home directory other than "/", no e-mail address and no absolute path as section 6 defines it except the
rest of a path after a "~" that replaced a home directory or the user name, such as /include in -I~/include, and a
string of it holds the user name as a whole name outside the texts <e-mail address> only when the string of the entry
held it as a whole name outside the home directory with no character that the first two steps drop. A path outside the
home directory that follows a letter, digit, ".", "_" or "-", such as /usr/include in -I/usr/include, is kept but for
the user name that the last step replaces, and so is the rest of a path after a whitespace character, where an absolute
path ends.

Exit status 0: every task seed of the stage has a finished run or is without a rule.
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

STAGES = ("pilot", "confirmatory")
# the parent of the output directory that resolve_arguments of evolve_update_rules.py gives a run without --output-dir
DEFAULT_OUTPUT_ROOT = "artifacts/update_rules"
CONFIGURATION_KEYS = {
    "stage": str,
    "runs_checkout": str,
    "python_executable": str,
    "run_arguments": list,
    "task_seeds": list,
    "output_root": str,
    "pass_output_dir": bool,
    "stopped_root": str,
    "log_root": str,
    "results_checkout": str,
    "ledger": str,
    "results_root": str,
    "git_commit": str,
    "push": bool,
    "push_target": str,
    "commit_trailer": str,
    "environment": dict,
    "expected_environment": dict,
    "expected_arguments": dict,
    "publish_script": str,
    "watched_directories": list,
}
RELATIVE_PATH_KEYS = ("output_root", "stopped_root", "log_root", "ledger", "results_root")
OPTIONS_SET_BY_THE_DRIVER = ("--task-seed", "--search-seed", "--output-dir", "--overwrite-output-dir")
# the task seeds of the gate, the pilot and the cost estimate (section 5)
TASK_SEEDS_OF_OTHER_STAGES = (40, 60, 61, 70, 71, 72)
TRACEBACK_LINE = "Traceback (most recent call last):"
EXCEPTION_LINE = re.compile(r"[A-Za-z_][\w.]*(?::.*)?")
# the exception of a run whose code changed while it ran (update_rule_evaluation, which imports torch; a test checks
# the name against the class)
CODE_CHANGED_DURING_RUN = "update_rule_evaluation.CodeChangedDuringRun"
# the exceptions at the end of a log that make a stop of kind (b), not (a) (section 7)
EXCEPTIONS_OF_STOPS_OF_KIND_B = ("KeyboardInterrupt", CODE_CHANGED_DURING_RUN)
# the reason of the exclusion of a run that finished during an attempt in which a file changed
FILES_CHANGED_DURING_THE_ATTEMPT = "files changed during the attempt"
# the keys that every entry of the ledger holds
LEDGER_ENTRY_KEYS = ("stage", "task_seed", "attempt", "event")
# the events of an attempt and the keys that an entry of each holds besides, which the driver reads again
KEYS_OF_AN_EVENT = {"started": ("git_commit",), "ended": ("outcome",)}
LARGEST_STOPS_OF_KIND_A = 2
LARGEST_STOPS_OF_KIND_B = 4
RUN_TIME_LIMIT_SECONDS = 6 * 60 * 60
KILL_WAIT_SECONDS = 60
LAST_LOG_LINE_COUNT = 15
GIT_WAIT_SECONDS = (2, 5, 10, 20, 30, 60, 60, 120, 120, 300, 300, 300)
PUSH_WAIT_SECONDS = (4, 8, 16, 32)
PUSH_TIMEOUT_SECONDS = 300
# a character of a name (section 6): an absolute path begins with a "/" that no such character is directly before, the
# home directory is replaced only where no such character follows it and the user name only where none is directly
# before or after it (NAME_CHARACTER of scripts/copy_run_files.py; a test checks that they agree)
NAME_CHARACTER = r"[\w.-]"
TEXT_ABSOLUTE_PATH = re.compile(rf"(?<!{NAME_CHARACTER})/[^\s\"']*")
# also an address without a domain, as git gives one that it made up from the user name and the host name
E_MAIL_ADDRESS = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*")
# the text that replaces an e-mail address
E_MAIL_REPLACEMENT = "<e-mail address>"
LOCK_FILE_NAME = "drive_update_rule_runs.lock"
# the files of the run directory whose state shows what an attempt wrote
STATE_FILE_NAMES = ("protocol.json", "summary.json")
# read_run refuses a directory by raising RunsRefused; this exit status of the check says so
READ_RUN_REFUSED = 3
READ_RUN_CODE = (
    "import sys\nsys.path.insert(0, 'scripts')\nimport summarize_update_rule_runs as summary\n"
    f"try:\n    summary.read_run(sys.argv[1])\nexcept summary.RunsRefused:\n    sys.exit({READ_RUN_REFUSED})\n"
)
# the exit statuses of copy_run_files.py for a refused copy and for an excluded run (EXIT_STATUS_REFUSED and
# EXIT_STATUS_EXCLUDED there; a test checks that they agree)
PUBLISH_REFUSED = 2
PUBLISH_EXCLUDED = 3
OUTCOME_DESCRIPTIONS = {
    "finished": "finished",
    "excluded": "excluded",
    "stopped_kind_a": "stopped with a traceback",
    "stopped_kind_b": "stopped",
    "not_started": "not started",
}
JUDGED_AT_THE_NEXT_START = "the ledger showed no end of this attempt when the driver was started again"
NOT_STARTED_AT_THE_NEXT_START = (
    "the ledger showed no end of this attempt when the driver was started again, and its process had not started"
)
# what becomes of the cause of an exclusion, of a change or of a stop before protocol.json before the driver is started
# again (section 7), also after the stop that leaves the task seed without a rule, which no rerun follows
CAUSE_BEFORE_THE_NEXT_START = (
    "the cause is removed and listed in section 8.2 before the driver is started again (section 7); during the"
    " confirmatory runs, which are made at one commit, a cause that only a change of a file of the commit of the runs"
    " can remove is listed there and not removed, and the driver is started again"
)
# what becomes of a finished run whose copy was refused and that the copy did not exclude (section 7); the help of the
# copy says that a string whose replacement leaves the user name is replaced by hand as well, which section 6 does not
COPY_BY_HAND = (
    "the copy is made by hand as section 6 and the help of copy_run_files.py say, committed with named paths and listed"
    " in section 8.2 (section 7)"
)
# what becomes of the cause of an exit status of the copy that is neither 0 nor a refusal nor an exclusion, as after an
# exception, before the copy is made by hand as after a refused copy; section 7 names no such exit status
CAUSE_OF_A_FAILED_COPY = "the cause is removed and listed in section 8.2"
EXIT_STATUS_REFUSED = 2
EXIT_STATUS_NOT_COPIED = 3
EXIT_STATUS_FILE_CHANGED = 4
EXIT_STATUS_RUN_RUNNING = 5
EXIT_STATUS_STOPPED_EARLY = 6
EXIT_STATUS_NOT_PUSHED = 7


def now_text() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_name(task_seed: int) -> str:
    return f"task_seed_{task_seed}_search_seed_{task_seed}"


def sets_an_option_of_the_driver(argument: str) -> bool:
    """Whether ``argument`` is an option of OPTIONS_SET_BY_THE_DRIVER or an abbreviation of one, with or without
    "=<value>"."""
    name = argument.split("=", 1)[0]
    return (
        name.startswith("--") and len(name) > 2 and any(option.startswith(name) for option in OPTIONS_SET_BY_THE_DRIVER)
    )


def configuration_refusals(config) -> List[str]:
    if not isinstance(config, dict):
        return ["the configuration is not a JSON object"]
    missing_keys = sorted(set(CONFIGURATION_KEYS) - set(config))
    unknown_keys = sorted(set(config) - set(CONFIGURATION_KEYS))
    refusals = [f"missing keys: {', '.join(missing_keys)}"] if missing_keys else []
    refusals += [f"unknown keys: {', '.join(unknown_keys)}"] if unknown_keys else []
    if refusals:
        return refusals
    refusals = [
        f"{key} is not a {kind.__name__}" for key, kind in CONFIGURATION_KEYS.items() if type(config[key]) is not kind
    ]
    if refusals:
        return refusals
    if not all(isinstance(argument, str) for argument in config["run_arguments"]):
        refusals.append("run_arguments is not a list of strings")
    else:
        options = sorted(
            {
                argument.split("=", 1)[0]
                for argument in config["run_arguments"]
                if sets_an_option_of_the_driver(argument)
            }
        )
        if options:
            refusals.append(f"run_arguments set options that the driver sets: {', '.join(options)}")
    if not all(type(task_seed) is int for task_seed in config["task_seeds"]):
        refusals.append("task_seeds is not a list of integers")
    elif not config["task_seeds"]:
        refusals.append("task_seeds is empty")
    elif config["stage"] == "confirmatory" and set(config["task_seeds"]) & set(TASK_SEEDS_OF_OTHER_STAGES):
        taken = sorted(set(config["task_seeds"]) & set(TASK_SEEDS_OF_OTHER_STAGES))
        refusals.append(f"task_seeds holds task seeds of the gate, the pilot or the cost estimate: {taken}")
    not_strings = sorted(name for name, value in config["environment"].items() if not isinstance(value, str))
    if not_strings:
        refusals.append(f"environment holds values that are not strings: {', '.join(not_strings)}")
    refusals += [f"{key} is not a relative path" for key in RELATIVE_PATH_KEYS if os.path.isabs(config[key])]
    refusals += [
        f"{key} leaves its checkout through .." for key in RELATIVE_PATH_KEYS if ".." in Path(config[key]).parts
    ]
    if config["push"] and not config["push_target"]:
        refusals.append("push_target is empty, but push is true")
    if config["stage"] not in STAGES:
        refusals.append(f"stage is {config['stage']!r}, not one of {', '.join(STAGES)}")
    elif config["pass_output_dir"] != (config["stage"] == "pilot"):
        refusals.append("pass_output_dir must be true for the pilot and false for the confirmatory runs")
    if not config["pass_output_dir"] and Path(config["output_root"]) != Path(DEFAULT_OUTPUT_ROOT):
        # without --output-dir a run writes to its default directory (resolve_arguments), so the driver looks there
        refusals.append(f"output_root must be {DEFAULT_OUTPUT_ROOT} when pass_output_dir is false")
    if config["stage"] == "pilot" and Path(config["output_root"]) == Path(DEFAULT_OUTPUT_ROOT):
        refusals.append(
            f"output_root of the pilot must not be {DEFAULT_OUTPUT_ROOT}, the root of the confirmatory runs"
        )
    return refusals


def run_git(checkout, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *arguments], cwd=checkout, stdin=subprocess.DEVNULL, capture_output=True, text=True)


def failure_text(completed: subprocess.CompletedProcess) -> str:
    """What a command that failed printed: its standard error or, when that is empty, its standard output."""
    return completed.stderr.strip() or completed.stdout.strip()


def expected_values_refusals(config: Dict) -> List[str]:
    """What publish_script refuses of expected_environment and expected_arguments (expected_values_refusals there),
    so that a mistake shows before the first run and not after it."""
    specification = importlib.util.spec_from_file_location("publish_script", config["publish_script"])
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    refusals = module.expected_values_refusals(config["expected_environment"], config["expected_arguments"])
    return [f"publish_script refuses the expected values: {refusal}" for refusal in refusals]


def checkout_refusals(config: Dict) -> List[str]:
    """What keeps the runs from starting in the checkouts and with the files that the configuration names."""

    def git_output(checkout: str, *arguments: str) -> Optional[str]:
        if not Path(checkout).is_dir():
            return None
        completed = run_git(checkout, *arguments)
        return completed.stdout.strip() if completed.returncode == 0 else None

    refusals = []
    if git_output(config["runs_checkout"], "rev-parse", "HEAD") != config["git_commit"]:
        refusals.append("runs_checkout is not a git checkout at git_commit")
    elif git_output(config["runs_checkout"], "status", "--porcelain", "--untracked-files=no"):
        refusals.append("runs_checkout has changed tracked files")
    results_checkout = config["results_checkout"]
    if git_output(results_checkout, "rev-parse", "--git-dir") is None:
        refusals.append("results_checkout is not a git checkout")
    else:
        if git_output(results_checkout, "var", "GIT_COMMITTER_IDENT") is None:
            refusals.append("git has no identity for a commit in results_checkout (git var GIT_COMMITTER_IDENT fails)")
        # a file of a run directory too, since a pattern of a directory does not match a directory that does not exist
        run_file = f"{config['results_root']}/{run_name(config['task_seeds'][0])}/manifest.json"
        ignored = run_git(results_checkout, "check-ignore", "--", config["ledger"], config["results_root"], run_file)
        if ignored.returncode == 0:
            refusals.append("git ignores the ledger or results_root in results_checkout")
        if config["push"] and git_output(results_checkout, "remote", "get-url", "origin") is None:
            refusals.append("results_checkout has no remote origin, but push is true")
    if shutil.which(config["python_executable"]) is None:
        refusals.append("python_executable is not an executable file")
    if not Path(config["publish_script"]).is_file():
        refusals.append("publish_script is not a file")
    else:
        refusals += expected_values_refusals(config)
    refusals += [
        f"watched_directories[{index}] is not a directory"
        for index, directory in enumerate(config["watched_directories"])
        if not Path(directory).is_dir()
    ]
    return refusals


def lock_checkouts(config: Dict) -> Optional[List]:
    """Take the lock of runs_checkout and of results_checkout, LOCK_FILE_NAME in the git directory of each, which
    the driver holds until it ends; None when another process holds one. A checkout that is not a git checkout is
    left to checkout_refusals."""
    lock_files = {}
    for checkout in (config["runs_checkout"], config["results_checkout"]):
        completed = run_git(checkout, "rev-parse", "--absolute-git-dir") if Path(checkout).is_dir() else None
        if completed is None or completed.returncode != 0:
            continue
        lock_path = Path(completed.stdout.strip()) / LOCK_FILE_NAME
        if lock_path in lock_files:
            continue
        lock_file = lock_path.open("a")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock_file.close()
            for other in lock_files.values():
                other.close()
            return None
        lock_files[lock_path] = lock_file
    return list(lock_files.values())


def paths_are_committed(results_checkout: Path, paths: Sequence[str]) -> bool:
    """Whether the paths in results_checkout, the index included, are as HEAD holds them."""
    status = run_git(results_checkout, "status", "--porcelain", "--untracked-files=all", "--", *paths)
    return status.returncode == 0 and not status.stdout.strip()


def commit_paths(results_checkout: Path, message: str, paths: Sequence[str]) -> None:
    """git add and git commit --only of ``paths``. When one fails, both are tried again after each wait of
    GIT_WAIT_SECONDS, so that a commit or a merge made by hand in the same checkout does not stop the driver; when
    the paths are as HEAD holds them by then, a person committed them, and that commit counts."""
    for wait_seconds in (*GIT_WAIT_SECONDS, None):
        for arguments in (("add", "--", *paths), ("commit", "-q", "-m", message, "--only", "--", *paths)):
            completed = run_git(results_checkout, *arguments)
            if completed.returncode != 0:
                break
        else:
            return
        if paths_are_committed(results_checkout, paths):
            return
        if wait_seconds is None:
            raise RuntimeError(f"git {' '.join(arguments)} failed: {failure_text(completed)}")
        print(
            f"git {arguments[0]} failed, trying again in {wait_seconds} s: {failure_text(completed)}", file=sys.stderr
        )
        time.sleep(wait_seconds)


def kill_process_group(process_id: int, signal_number: int) -> None:
    try:
        os.killpg(process_id, signal_number)
    except ProcessLookupError:  # the group has ended
        pass


def push_failure(results_checkout: Path, push_target: str) -> Optional[str]:
    """One try of the push to origin, in a session of its own and without a terminal to ask on; None when it
    succeeded, else what went wrong. A push that takes longer than PUSH_TIMEOUT_SECONDS is ended by SIGKILL to its
    process group."""
    process = subprocess.Popen(
        ["git", "push", "-q", "origin", push_target],
        cwd=results_checkout,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        start_new_session=True,
    )
    try:
        output, error = process.communicate(timeout=PUSH_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        kill_process_group(process.pid, signal.SIGKILL)
        process.communicate()
        return f"no end after {PUSH_TIMEOUT_SECONDS} s"
    except BaseException:
        kill_process_group(process.pid, signal.SIGKILL)
        process.wait()
        raise
    if process.returncode == 0:
        return None
    return error.strip() or output.strip() or f"exit status {process.returncode}"


def push(results_checkout: Path, push_target: str, after_the_last_try: str) -> bool:
    """Push to origin, trying again after each wait of PUSH_WAIT_SECONDS; whether the push succeeded. When it still
    fails, ``after_the_last_try`` is printed."""
    for wait_seconds in (*PUSH_WAIT_SECONDS, None):
        failure = push_failure(results_checkout, push_target)
        if failure is None:
            return True
        if wait_seconds is None:
            print(f"git push failed: {failure}; {after_the_last_try}", file=sys.stderr)
            return False
        print(f"git push failed, trying again in {wait_seconds} s: {failure}", file=sys.stderr)
        time.sleep(wait_seconds)


def kept_part(path: str, home_directory: str) -> Tuple[str, int, int]:
    """The text that last_component writes in place of the absolute path ``path`` before the part of the path that it
    keeps, and the start and the end of that part in ``path``: "~" and the rest after the home directory or "" and the
    last component, as last_component says. last_component drops the part of the path before that part and every "/"
    at the end of the path."""
    without_the_end = path.rstrip("/")
    end = len(without_the_end)
    if home_directory != os.sep:
        # the rest after the home directory holds no "/", so the home directory ends at the last component of the path
        at_the_end = re.search(re.escape(home_directory) + rf"(?!{NAME_CHARACTER})([^/]*)\Z", without_the_end)
        if at_the_end is not None:
            return "~", at_the_end.start(1), end
    return "", end - len(os.path.basename(without_the_end)), end


def last_component(path: str, home_directory: str) -> str:
    """The replacement of an absolute path (section 6). Every "/" at the end of the path is taken off first. Unless the
    home directory is "/", the path then becomes "~" and a rest when it ends with the home directory and that rest: a
    rest that is empty or begins with a character other than a letter, a digit, ".", "_" or "-" (a parenthesis or a
    colon, for example) and holds no "/". The home directory may begin the path or follow any of its characters, as in
    /usr/bin:<home directory> or /mnt<home directory>; since the rest holds no "/", at most one occurrence of the home
    directory is followed by such a rest. So the home directory, alone or followed by such a rest, is never replaced by
    its last component, the user name. Every other path becomes its last component, os.path.basename of the path
    without the "/" at its end: the part after its last "/", which is "" for a path that holds nothing but "/". So
    <home directory>) becomes ~), and so does /usr/bin:<home directory>); a path below the home directory, such as
    <home directory>/x, becomes x, and so does <home directory>)/x; /srv/alice/ becomes alice (kept_part)."""
    written, start, end = kept_part(path, home_directory)
    return written + path[start:end]


def without_the_home_directory(text: str, home_directory: str) -> str:
    """``text`` with every occurrence of the home directory that no letter, digit, ".", "_" or "-" follows replaced by
    "~", occurrences that overlap (/a/a/a holds the home directory /a/a twice) by one "~", so that no part of one of
    them is left; ``text`` itself when the home directory is "/"."""
    if home_directory == os.sep:
        return text
    spans: List[List[int]] = []
    for occurrence in re.finditer(f"(?={re.escape(home_directory)}(?!{NAME_CHARACTER}))", text):
        start, end = occurrence.start(), occurrence.start() + len(home_directory)
        if spans and start < spans[-1][1]:
            spans[-1][1] = end
        else:
            spans.append([start, end])
    pieces, position = [], 0
    for start, end in spans:
        pieces += [text[position:start], "~"]
        position = end
    return "".join(pieces) + text[position:]


def whole_user_name(home_directory: str) -> re.Pattern:
    """The user name, the last component of the home directory, as a whole name: with no letter, digit, ".", "_" or
    "-" directly before or after it."""
    user_name = re.escape(os.path.basename(home_directory))
    return re.compile(rf"(?<!{NAME_CHARACTER}){user_name}(?!{NAME_CHARACTER})")


def dropped_positions(text: str, home_directory: str) -> Set[int]:
    """The positions in ``text`` of the characters that the first two steps of without_absolute_paths drop: those of
    every e-mail address (E_MAIL_ADDRESS) and, in the text that the replacement of the e-mail addresses makes, those of
    every absolute path (TEXT_ABSOLUTE_PATH) that last_component does not keep, before the part that it keeps or among
    the "/" that it takes off at its end (kept_part), given as their positions in ``text``; a character of a text
    <e-mail address> that the first step wrote has none."""
    dropped: Set[int] = set()
    # origin[i]: the position in text of character i of the text that the replacement of the e-mail addresses makes;
    # None for a character of a text <e-mail address> that it wrote
    origin: List[Optional[int]] = []
    position = 0
    for address in E_MAIL_ADDRESS.finditer(text):
        origin += [*range(position, address.start()), *[None] * len(E_MAIL_REPLACEMENT)]
        dropped.update(range(address.start(), address.end()))
        position = address.end()
    origin += range(position, len(text))
    for path in TEXT_ABSOLUTE_PATH.finditer(E_MAIL_ADDRESS.sub(E_MAIL_REPLACEMENT, text)):
        _, start, end = kept_part(path[0], home_directory)
        for index in (*range(start), *range(end, len(path[0]))):
            if origin[path.start() + index] is not None:
                dropped.add(origin[path.start() + index])
    return dropped


def holds_the_user_name_only_inside_the_home_directory_or_dropped(text: str, home_directory: str) -> bool:
    """Whether every occurrence of the user name as a whole name (whole_user_name) in ``text`` lies inside an
    occurrence of the home directory, overlapping occurrences and those that a letter, a digit, ".", "_" or "-"
    follows included, or is dropped: has a character that the first two steps of without_absolute_paths drop
    (dropped_positions), as the occurrences in someone@example.org and in /srv/someone/x have with the home directory
    /home/c++/someone; also when ``text`` holds no such occurrence; False for the home directory "/". As
    PathCheck.holds_the_user_name_only_inside_the_home_directory_or_dropped of scripts/copy_run_files.py where the two
    replacements drop the same characters, as for a text without an e-mail address and a check without names of
    untracked files (a test compares the two)."""
    if home_directory == os.sep:
        return False
    length = len(home_directory)
    starts = [occurrence.start() for occurrence in re.finditer(f"(?={re.escape(home_directory)})", text)]
    outside = [
        name
        for name in whole_user_name(home_directory).finditer(text)
        if not any(start <= name.start() and name.end() <= start + length for start in starts)
    ]
    dropped = dropped_positions(text, home_directory) if outside else set()
    return all(not dropped.isdisjoint(range(name.start(), name.end())) for name in outside)


def without_the_user_name(original: str, text: str, home_directory: str) -> str:
    """``text``, the replacement of the string ``original``, with the home directory replaced as
    without_the_home_directory replaces it until none is left and then, when every occurrence of the user name as a
    whole name in ``original`` lies inside the home directory or is dropped by the first two steps of
    without_absolute_paths (holds_the_user_name_only_inside_the_home_directory_or_dropped), every occurrence of the user
    name as a whole name (whole_user_name) outside the texts <e-mail address> replaced by "~"; both again until the text
    no longer changes, since each replacement can make another occurrence; ``text`` itself when the home directory is
    "/". The steps of without_absolute_paths before this one can leave the home directory, as in Q/x/x~, which they make
    of Q/x/x/x~ with the home directory /x~: the "~" that replaces one occurrence completes another. They can leave the
    user name where a path begins inside the home directory, after a component of it before the last that ends with a
    character other than a letter, a digit, ".", "_" or "-", as in x/home/c++someone, which they make of
    x/home/c++/someone with the home directory /home/c++/someone, and where the user name is an earlier component of the
    home directory as well, as in x/home/homex with the home directory /home/home, which they keep. A "~" that replaces
    a home directory, here or before, can complete the user name: x/home/x~a@/b becomes x~<e-mail address> with the home
    directory /home/x~. This step makes Q~, x/home/c++~, x/~/homex and ~<e-mail address> of these. An occurrence of the
    user name that the first two steps drop, as in someone@example.org or in /srv/someone/x, does not stop this step:
    with the home directory /home/c++/someone, they make "x x/home/c++someone" of "/srv/someone/x x/home/c++/someone",
    and this step makes "x x/home/c++~" of it."""
    if home_directory == os.sep:
        return text
    replaces_the_user_name = holds_the_user_name_only_inside_the_home_directory_or_dropped(original, home_directory)
    # a replacement of an e-mail address is matched first, so that the user name is never replaced inside it
    user_name = re.compile(f"{re.escape(E_MAIL_REPLACEMENT)}|{whole_user_name(home_directory).pattern}")
    while True:
        replaced = without_the_home_directory(text, home_directory)
        if replaced == text and replaces_the_user_name:
            replaced = user_name.sub(lambda match: match[0] if match[0] == E_MAIL_REPLACEMENT else "~", text)
        if replaced == text:
            return text
        text = replaced


def without_absolute_paths(value, home_directory: Optional[str] = None):
    """``value`` with, in its strings, every e-mail address (E_MAIL_ADDRESS) replaced by <e-mail address>; then every
    absolute path (TEXT_ABSOLUTE_PATH) replaced as last_component says; then the home directory, where it is left after
    a letter, a digit, ".", "_" or "-" (-I<home directory>/include, for example), replaced by "~"
    (without_the_home_directory); then every e-mail address replaced by <e-mail address> once more: one that the
    replacement of a path made, such as x@y from x@/y; last the home directory that is still left and, where every
    occurrence of the user name as a whole name in the string lay inside the home directory or had a character that the
    first two steps drop (dropped_positions), the user name replaced by "~" until the text no longer changes
    (without_the_user_name). The first replacement of the e-mail addresses leaves none; the second makes no absolute
    path, since no "/" follows an address that the replacement of a path made; the last step makes no e-mail address and
    no absolute path other than the rest of a path after a "~" that it wrote."""
    if home_directory is None:
        home_directory = os.path.abspath(os.path.expanduser("~"))
    if isinstance(value, dict):
        return {
            without_absolute_paths(key, home_directory): without_absolute_paths(item, home_directory)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [without_absolute_paths(item, home_directory) for item in value]
    if isinstance(value, str):
        text = E_MAIL_ADDRESS.sub(E_MAIL_REPLACEMENT, value)
        text = TEXT_ABSOLUTE_PATH.sub(lambda match: last_component(match[0], home_directory), text)
        text = without_the_home_directory(text, home_directory)
        text = E_MAIL_ADDRESS.sub(E_MAIL_REPLACEMENT, text)
        return without_the_user_name(value, text, home_directory)
    return value


def read_ledger(config: Dict) -> List[Dict]:
    path = Path(config["results_checkout"]) / config["ledger"]
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ledger_refusals(config: Dict) -> List[str]:
    """What keeps the driver from going on from the ledger: a ledger that differs from its last commit (a stop of
    the driver between the append of an entry and its commit) or that holds what no driver writes, so that a ledger
    changed by hand is refused and not read wrongly: a line that is not a JSON object, an entry without a key of
    LEDGER_ENTRY_KEYS or of KEYS_OF_AN_EVENT, an event other than those of KEYS_OF_AN_EVENT, two entries of the same
    event of an attempt, attempt numbers of a stage and task seed that do not run from 1 without a gap, an attempt
    without a started entry or an attempt without an ended entry before the last attempt of its stage and task
    seed."""
    status = run_git(
        config["results_checkout"], "status", "--porcelain", "--untracked-files=all", "--", config["ledger"]
    )
    if status.returncode != 0:
        return [f"git status of the ledger failed: {failure_text(status)}"]
    if status.stdout.strip():
        return [
            "the ledger differs from its last commit in results_checkout; commit it with the run files under"
            " results_root that its last entry added, by git add and git commit --only of these paths, and do not"
            " restore it with git checkout: after an end entry the driver would then judge the attempt again without"
            " its exit status, its signal and whether the driver ended it (section 7)"
        ]
    path = Path(config["results_checkout"]) / config["ledger"]
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    line_of_event: Dict[str, int] = {}
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            entry = None
        if not isinstance(entry, dict):
            return [f"line {line_number} of the ledger is not a JSON object"]
        missing_keys = [key for key in LEDGER_ENTRY_KEYS if key not in entry]
        if not missing_keys and entry["event"] not in KEYS_OF_AN_EVENT:
            return [f"line {line_number} of the ledger holds an event other than {' and '.join(KEYS_OF_AN_EVENT)}"]
        if not missing_keys:
            missing_keys = [key for key in KEYS_OF_AN_EVENT[entry["event"]] if key not in entry]
        if missing_keys:
            return [f"line {line_number} of the ledger lacks {', '.join(missing_keys)}"]
        event = json.dumps([entry[key] for key in LEDGER_ENTRY_KEYS])
        if event in line_of_event:
            return [f"lines {line_of_event[event]} and {line_number} of the ledger are the same event of one attempt"]
        line_of_event[event] = line_number
    entries = read_ledger(config)
    for stage, task_seed in sorted({(entry["stage"], entry["task_seed"]) for entry in entries}, key=str):
        run = f"the {stage} run at task seed {task_seed}"
        numbers = {entry["attempt"] for entry in entries if (entry["stage"], entry["task_seed"]) == (stage, task_seed)}
        if numbers != set(range(1, len(numbers) + 1)):
            return [f"the attempt numbers of {run} in the ledger do not run from 1 without a gap"]
        attempts = attempts_of(entries, stage, task_seed)
        for attempt_number, attempt in enumerate(attempts, start=1):
            if "started" not in attempt:
                return [f"the ledger holds no started entry of attempt {attempt_number} of {run}"]
            if "ended" not in attempt and attempt_number < len(attempts):
                return [
                    f"the ledger holds no ended entry of attempt {attempt_number} of {run}, which is not its last"
                    " attempt"
                ]
    if config["stage"] == "confirmatory":
        commits = {entry.get("git_commit") for entry in entries if entry.get("stage") == "confirmatory"}
        if commits - {None, config["git_commit"]}:
            return ["the ledger holds confirmatory attempts at another commit than git_commit"]
    return []


def take_out_of_the_ledger(ledger_path: Path, size_before: Optional[int]) -> None:
    if size_before is None:
        ledger_path.unlink(missing_ok=True)
    else:
        with ledger_path.open("r+b") as ledger_file:
            ledger_file.truncate(size_before)


def append_and_commit(
    config: Dict, entry: Dict, message: str, run_files: Sequence[str] = (), push_now: bool = True
) -> None:
    """Append ``entry`` to the ledger in one write, commit the ledger and ``run_files`` alone and, with push and
    ``push_now``, push. When the commit still fails after its tries or the driver is interrupted before it, the entry
    is taken out of the ledger and the paths out of the index, so that the ledger and the index stay as the last
    commit holds them."""
    results_checkout = Path(config["results_checkout"])
    ledger_path = results_checkout / config["ledger"]
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    size_before = ledger_path.stat().st_size if ledger_path.exists() else None
    paths = [config["ledger"], *run_files]
    trailer = f"\n\n{config['commit_trailer']}" if config["commit_trailer"] else ""
    try:
        line = json.dumps(without_absolute_paths(entry), sort_keys=True) + "\n"
        with ledger_path.open("a", encoding="utf-8") as ledger_file:
            ledger_file.write(line)
            ledger_file.flush()
            os.fsync(ledger_file.fileno())
        commit_paths(results_checkout, message + trailer, paths)
    except BaseException:
        if not paths_are_committed(results_checkout, paths):
            take_out_of_the_ledger(ledger_path, size_before)
            run_git(results_checkout, "reset", "-q", "--", *paths)
        raise
    if config["push"] and push_now:
        after_the_last_try = (
            "the next push carries this commit; the driver pushes once more when it has gone through the task seeds"
            " or stopped at one of them, but not when an exception, an interrupt or another signal ends it"
        )
        push(results_checkout, config["push_target"], after_the_last_try)


def attempts_of(entries: List[Dict], stage: str, task_seed: int) -> List[Dict]:
    """The attempts of a task seed in a stage, in order: for each, its started entry and, once it has ended, its
    ended entry, under their events."""
    attempts = {}
    for entry in entries:
        if entry["stage"] == stage and entry["task_seed"] == task_seed:
            attempts.setdefault(entry["attempt"], {})[entry["event"]] = entry
    return [attempts[number] for number in sorted(attempts)]


def has_no_more_attempts(attempts: List[Dict]) -> bool:
    """Whether the run of the task seed has finished or the task seed is without a rule (section 7); an exclusion
    counts as a stop of kind (b), and an attempt whose process never started counts as nothing."""
    outcomes = [attempt["ended"]["outcome"] for attempt in attempts if "ended" in attempt]
    stops_of_kind_b = outcomes.count("stopped_kind_b") + outcomes.count("excluded")
    return (
        "finished" in outcomes
        or outcomes.count("stopped_kind_a") >= LARGEST_STOPS_OF_KIND_A
        or stops_of_kind_b >= LARGEST_STOPS_OF_KIND_B
    )


def path_state(path: Path, with_inode: bool = False) -> Optional[List[int]]:
    """[size, modification time, change time] of a path, with its inode number when ``with_inode``; None for a path
    that cannot be read."""
    try:
        status = os.lstat(path)
    except OSError:
        return None
    state = [status.st_size, status.st_mtime_ns, status.st_ctime_ns]
    return state + [status.st_ino] if with_inode else state


def file_state(runs_checkout: Path, watched_directories: Sequence[str]) -> Dict:
    """The state (path_state) of every tracked file of ``runs_checkout`` and every file under ``watched_directories``
    outside __pycache__ directories, by label."""
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=runs_checkout, capture_output=True, check=True).stdout
    labelled_paths = [
        (f"checkout/{name}", runs_checkout / name) for name in tracked.decode("utf-8").split("\0") if name
    ]
    for directory_index, directory in enumerate(watched_directories):
        for root, directory_names, file_names in os.walk(directory):
            directory_names[:] = [name for name in directory_names if name != "__pycache__"]
            for file_name in file_names:
                path = Path(root) / file_name
                labelled_paths.append((f"watched_{directory_index}/{path.relative_to(directory).as_posix()}", path))
    return {label: path_state(path) for label, path in labelled_paths}


def changed_files(state_before: Dict, state_after: Dict) -> List[str]:
    """The labels whose entry differs between two file states or that only one of them holds."""
    return sorted(
        label
        for label in set(state_before) | set(state_after)
        if state_before.get(label, "absent") != state_after.get(label, "absent")
    )


def log_ends_with_a_traceback(log_text: str) -> bool:
    """Whether the log ends with a Python traceback (section 7): empty lines left out, it ends with the line
    "Traceback (most recent call last):", the lines of the traceback (indented, a line "  File ..." among them) and
    one line of the exception. A line after the line of the exception, of a message over several lines or of a
    warning, makes the stop one of kind (b)."""
    lines = [line for line in log_text.splitlines() if line.strip()]
    if TRACEBACK_LINE not in lines:
        return False
    last_traceback_line = len(lines) - 1 - lines[::-1].index(TRACEBACK_LINE)
    traceback_lines, exception_line = lines[last_traceback_line + 1 : -1], lines[-1]
    return (
        any(line.startswith("  File ") for line in traceback_lines)
        and all(line.startswith((" ", "\t")) for line in traceback_lines)
        and EXCEPTION_LINE.fullmatch(exception_line) is not None
    )


def last_exception_name(log_text: str) -> str:
    """What the last line of the log that is not empty holds before its first ":", stripped: the name of the
    exception when the log ends with a traceback; "" for a log without such a line."""
    lines = [line.strip() for line in log_text.splitlines() if line.strip()]
    return lines[-1].split(":")[0] if lines else ""


def names_a_code_change(log_text: str) -> bool:
    """Whether a line of the log, stripped, is the line of the exception CODE_CHANGED_DURING_RUN: its name alone or
    its name, ":" and its message. The run raised it in its own process or got it from a worker process, also when
    a warning or another exception follows it; a line of the source in a traceback, which begins with "raise" or
    another word, is no such line."""
    return any(
        line.strip() == CODE_CHANGED_DURING_RUN or line.strip().startswith(f"{CODE_CHANGED_DURING_RUN}:")
        for line in log_text.splitlines()
    )


def kind_of_stop(log_text: str, ended_by_the_driver: bool) -> str:
    """The outcome of a stop by its log: kind (a) for a log that ends with a traceback, unless the driver ended the
    run or the exception is one of EXCEPTIONS_OF_STOPS_OF_KIND_B; kind (b) otherwise (section 7). end_attempt makes
    a stop during which a file changed or before the run wrote protocol.json one of kind (b) as well."""
    kind_a = (
        log_ends_with_a_traceback(log_text)
        and last_exception_name(log_text) not in EXCEPTIONS_OF_STOPS_OF_KIND_B
        and not ended_by_the_driver
    )
    return "stopped_kind_a" if kind_a else "stopped_kind_b"


def running_runs(runs_checkout: Path) -> List[int]:
    """The process ids of the runs in ``runs_checkout``: of each process whose working directory is ``runs_checkout``
    and whose command line names evolve_update_rules.py, unless its parent is such a process as well. A process that
    a run forked has the command line and the working directory of the run; an exec replaces its command line and
    keeps its working directory. So a worker process of the start method spawn is such a process between its fork and
    its exec, and it is part of that run and not another run; after its exec its command line no longer names
    evolve_update_rules.py. Once the parent of such a process has ended, the process is listed as a run of its own."""
    parents = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if Path(os.readlink(entry / "cwd")).resolve() != runs_checkout.resolve():
                continue
            if b"evolve_update_rules.py" in (entry / "cmdline").read_bytes():
                # the fields of stat after the name of the command, which is in parentheses and may hold parentheses
                # itself: the state, then the parent
                parents[int(entry.name)] = int((entry / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except OSError:
            continue
    return [process_id for process_id, parent in parents.items() if parent not in parents]


def run_directory_of(config: Dict, task_seed: int) -> Path:
    """The run directory, relative to runs_checkout."""
    return Path(config["output_root"]) / run_name(task_seed)


def log_path_of(config: Dict, task_seed: int, attempt_number: int) -> Path:
    """The log of an attempt, relative to runs_checkout."""
    return Path(config["log_root"]) / f"{run_name(task_seed)}_{attempt_number}.log"


def state_path_of(config: Dict, task_seed: int, attempt_number: int) -> Path:
    """The file beside the log of an attempt with the state from before the attempt, relative to runs_checkout."""
    return Path(config["log_root"]) / f"{run_name(task_seed)}_{attempt_number}.state.json"


def state_before_an_attempt(config: Dict, task_seed: int) -> Dict:
    runs_checkout = Path(config["runs_checkout"])
    run_directory = runs_checkout / run_directory_of(config, task_seed)
    return {
        "files": file_state(runs_checkout, config["watched_directories"]),
        "run_files": {name: path_state(run_directory / name, with_inode=True) for name in STATE_FILE_NAMES},
    }


def save_state(config: Dict, task_seed: int, attempt_number: int, state: Dict) -> None:
    """Write the state from before an attempt beside its log, once its process has started."""
    path = Path(config["runs_checkout"]) / state_path_of(config, task_seed, attempt_number)
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(json.dumps(state), encoding="utf-8")
    os.replace(partial, path)


def saved_state(config: Dict, task_seed: int, attempt_number: int) -> Optional[Dict]:
    """The state that save_state wrote for an attempt; None when it wrote none, so that the process never started."""
    path = Path(config["runs_checkout"]) / state_path_of(config, task_seed, attempt_number)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def written_by_the_attempt(config: Dict, task_seed: int, state_before: Dict) -> Dict[str, bool]:
    """For each file of STATE_FILE_NAMES, whether it exists and differs from its state before the attempt."""
    run_directory = Path(config["runs_checkout"]) / run_directory_of(config, task_seed)
    written = {}
    for name in STATE_FILE_NAMES:
        state = path_state(run_directory / name, with_inode=True)
        written[name] = state is not None and state != state_before["run_files"].get(name)
    return written


def run_is_finished(config: Dict, task_seed: int) -> bool:
    """Whether read_run of the summary script of runs_checkout accepts the run directory."""
    if not (Path(config["runs_checkout"]) / run_directory_of(config, task_seed)).is_dir():
        return False
    completed = subprocess.run(
        [config["python_executable"], "-c", READ_RUN_CODE, str(run_directory_of(config, task_seed))],
        cwd=config["runs_checkout"],
        env={**os.environ, **config["environment"], "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
    )
    if completed.returncode not in (0, READ_RUN_REFUSED):
        raise RuntimeError(f"the check whether the run of task seed {task_seed} finished failed: {completed.stderr}")
    return completed.returncode == 0


def copy_stopped_directory(config: Dict, task_seed: int) -> Optional[Dict]:
    """Copy the directory of a stopped or excluded run to <stopped_root>/<directory name>_<n>; None when the run
    left none."""
    runs_checkout = Path(config["runs_checkout"])
    run_directory = runs_checkout / run_directory_of(config, task_seed)
    if not run_directory.exists():
        return None
    stopped_root = runs_checkout / config["stopped_root"]
    stopped_root.mkdir(parents=True, exist_ok=True)
    number = 1
    while (stopped_root / f"{run_directory.name}_{number}").exists():
        number += 1
    destination = stopped_root / f"{run_directory.name}_{number}"
    shutil.copytree(run_directory, destination, symlinks=True)
    return {
        "copy": destination.relative_to(runs_checkout).as_posix(),
        "files": sorted(path.relative_to(destination).as_posix() for path in destination.rglob("*") if path.is_file()),
    }


def command_of(config: Dict, task_seed: int, is_rerun: bool) -> List[str]:
    """The command of section 5."""
    command = [config["python_executable"], "evolve_update_rules.py", "--task-seed", str(task_seed)]
    command += ["--search-seed", str(task_seed), *config["run_arguments"]]
    if config["pass_output_dir"]:
        command += ["--output-dir", run_directory_of(config, task_seed).as_posix()]
    if is_rerun:
        command += ["--overwrite-output-dir"]
    return command


def signal_name(exit_status: int) -> Optional[str]:
    """The name of the signal that ended a process, from its exit status as subprocess gives it; None when no signal
    ended it."""
    if exit_status >= 0:
        return None
    try:
        return signal.Signals(-exit_status).name
    except ValueError:  # a real-time signal without a name
        return f"signal {-exit_status}"


def start_run(config: Dict, command: List[str], log_path: Path) -> Tuple[subprocess.Popen, float]:
    """Start the run in a session of its own; the process and the time of its start (time.monotonic)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log_file:
        # not subprocess.run, which kills the run when the driver is interrupted
        process = subprocess.Popen(
            command,
            cwd=config["runs_checkout"],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env={**os.environ, **config["environment"]},
            start_new_session=True,
        )
    return process, time.monotonic()


def wait_for_run(process: subprocess.Popen, started: float) -> Dict:
    """Wait for the run and end it at RUN_TIME_LIMIT_SECONDS after its start."""
    sigkill_after_sigterm = False
    try:
        remaining_seconds = max(0.0, RUN_TIME_LIMIT_SECONDS - (time.monotonic() - started))
        exit_status, ended_by_the_driver = process.wait(timeout=remaining_seconds), False
    except subprocess.TimeoutExpired:
        # the run started a session of its own, so its process group holds its process and its worker processes
        kill_process_group(process.pid, signal.SIGTERM)
        ended_by_the_driver = True
        try:
            exit_status = process.wait(timeout=KILL_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            kill_process_group(process.pid, signal.SIGKILL)
            exit_status, sigkill_after_sigterm = process.wait(), True
    return {
        "exit_status": exit_status,
        "signal": signal_name(exit_status),
        "ended_by_the_driver": ended_by_the_driver,
        "sigkill_after_sigterm": sigkill_after_sigterm,
        "seconds": round(time.monotonic() - started, 1),
    }


def publish(config: Dict, task_seed: int) -> Tuple[int, str]:
    """Copy the files of a finished run to results_checkout; (exit status, messages)."""
    completed = subprocess.run(
        [
            config["python_executable"],
            "-I",
            config["publish_script"],
            "run",
            str(Path(config["runs_checkout"]) / run_directory_of(config, task_seed)),
            str(Path(config["results_checkout"]) / config["results_root"]),
            "--task-seed",
            str(task_seed),
            "--search-seed",
            str(task_seed),
            "--git-commit",
            config["git_commit"],
            "--run-checkout",
            config["runs_checkout"],
            "--results-checkout",
            config["results_checkout"],
            "--expected-environment",
            json.dumps(config["expected_environment"]),
            "--expected-arguments",
            json.dumps(config["expected_arguments"]),
        ],
        capture_output=True,
        text=True,
    )
    return completed.returncode, (completed.stdout + completed.stderr).strip()


def record_not_started(config: Dict, task_seed: int, attempt_number: int, note: str) -> None:
    stage = config["stage"]
    entry = {"stage": stage, "task_seed": task_seed, "attempt": attempt_number, "event": "ended", "time": now_text()}
    entry.update(outcome="not_started", note=note, log_file=log_path_of(config, task_seed, attempt_number).as_posix())
    message = f"End attempt {attempt_number} of the {stage} run at task seed {task_seed}: not started"
    append_and_commit(config, entry, message)


def end_attempt(config: Dict, task_seed: int, attempt_number: int, result: Dict, state_before: Dict) -> int:
    """Judge, record and commit the end of an attempt whose process started; the exit status of the driver, 0 to go
    on. ``state_before`` is the state from before the attempt (state_before_an_attempt). An attempt during which a
    file changed and a stop before the run wrote protocol.json are stops of kind (b) whatever the log says, and a run
    that finished during an attempt in which a file changed is excluded and not copied to results_checkout."""
    stage = config["stage"]
    runs_checkout = Path(config["runs_checkout"])
    result["log_file"] = log_path_of(config, task_seed, attempt_number).as_posix()
    result["watched_file_count"] = len(state_before["files"])
    state_after = file_state(runs_checkout, config["watched_directories"])
    changed = result["files_changed_during_the_attempt"] = changed_files(state_before["files"], state_after)
    written = written_by_the_attempt(config, task_seed, state_before)
    run_files = []
    log_text = ""
    finished = written["summary.json"] and run_is_finished(config, task_seed)
    if finished and changed:
        result["outcome"], result["exclusion_reason"] = "excluded", FILES_CHANGED_DURING_THE_ATTEMPT
    elif finished:
        result["outcome"] = "finished"
        result["publish_exit_status"], result["publish_output"] = publish(config, task_seed)
        if result["publish_exit_status"] == 0:
            run_files.append((Path(config["results_root"]) / run_name(task_seed)).as_posix())
        elif result["publish_exit_status"] == PUBLISH_EXCLUDED:
            result["outcome"] = "excluded"
    else:
        log_path = runs_checkout / log_path_of(config, task_seed, attempt_number)
        log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
        kind = kind_of_stop(log_text, result.get("ended_by_the_driver", False))
        result["outcome"] = "stopped_kind_b" if changed or not written["protocol.json"] else kind
        result["last_log_lines"] = log_text.splitlines()[-LAST_LOG_LINE_COUNT:]
    if result["outcome"] != "finished":
        result["stopped_copy"] = copy_stopped_directory(config, task_seed)
    message = f"End attempt {attempt_number} of the {stage} run at task seed {task_seed}: "
    message += OUTCOME_DESCRIPTIONS[result["outcome"]] + (" (run files added)" if run_files else "")
    entry = {"stage": stage, "task_seed": task_seed, "attempt": attempt_number, "event": "ended", "time": now_text()}
    append_and_commit(config, {**entry, **result}, message, run_files)
    if changed:
        consequence = "its finished run is excluded" if result["outcome"] == "excluded" else "it is a stop of kind (b)"
        files = "1 file" if len(changed) == 1 else f"{len(changed)} files"
        print(
            f"task seed {task_seed}: {files} changed during the attempt, so {consequence};"
            f" {CAUSE_BEFORE_THE_NEXT_START}; the files: {changed}",
            file=sys.stderr,
        )
        return EXIT_STATUS_FILE_CHANGED
    if names_a_code_change(log_text):
        kind = "(b)" if result["outcome"] == "stopped_kind_b" else "(a), by the exception at the end of its log"
        print(
            f"task seed {task_seed}: the log of the run holds {CODE_CHANGED_DURING_RUN}, so its code changed while it"
            f" ran (a stop of kind {kind}); {CAUSE_BEFORE_THE_NEXT_START}",
            file=sys.stderr,
        )
        return EXIT_STATUS_FILE_CHANGED
    if "publish_exit_status" in result and not run_files:
        if result["outcome"] == "excluded":
            reason = f"it is excluded; {CAUSE_BEFORE_THE_NEXT_START}"
        elif result["publish_exit_status"] == PUBLISH_REFUSED:
            reason = f"its copy was refused; {COPY_BY_HAND}"
        else:
            reason = (
                f"its copy ended with exit status {result['publish_exit_status']}, which is neither a refusal"
                f" ({PUBLISH_REFUSED}) nor an exclusion ({PUBLISH_EXCLUDED}); {CAUSE_OF_A_FAILED_COPY}, and then, as"
                f" after a refused copy, {COPY_BY_HAND}"
            )
        output = result["publish_output"]
        print(
            f"task seed {task_seed}: the run finished, but {reason}; the output of the copy: {output}", file=sys.stderr
        )
        return EXIT_STATUS_NOT_COPIED
    # every stop before protocol.json is of kind (b), above
    if result["outcome"] == "stopped_kind_b" and not written["protocol.json"]:
        print(
            f"task seed {task_seed}: the run stopped before it wrote protocol.json, as every run does after a fault of"
            f" the setup of the runs; {CAUSE_BEFORE_THE_NEXT_START}; the end of its log:"
            f" {result['last_log_lines'][-3:]}",
            file=sys.stderr,
        )
        return EXIT_STATUS_STOPPED_EARLY
    return 0


def make_attempt(config: Dict, task_seed: int, attempt_number: int, is_rerun: bool) -> int:
    stage = config["stage"]
    command = command_of(config, task_seed, is_rerun)
    log_file = log_path_of(config, task_seed, attempt_number)
    # before the start entry, so that the run starts right after its commit
    state_before = state_before_an_attempt(config, task_seed)
    entry = {"stage": stage, "task_seed": task_seed, "attempt": attempt_number, "event": "started"}
    entry.update(time=now_text(), git_commit=config["git_commit"], command=["python", *command[1:]])
    entry.update(environment=config["environment"], log_file=log_file.as_posix())
    message = f"Start attempt {attempt_number} of the {stage} run at task seed {task_seed}"
    append_and_commit(config, entry, message, push_now=False)
    try:
        process, started = start_run(config, command, Path(config["runs_checkout"]) / log_file)
    except Exception as error:
        note = f"the process of the run could not be started: {type(error).__name__}: {error}"
        record_not_started(config, task_seed, attempt_number, note)
        raise
    save_state(config, task_seed, attempt_number, state_before)
    if config["push"]:
        push(Path(config["results_checkout"]), config["push_target"], "the next push carries this commit")
    result = wait_for_run(process, started)
    result["command"] = ["python", *command[1:]]
    return end_attempt(config, task_seed, attempt_number, result, state_before)


def make_the_runs(config: Dict) -> int:
    """Make the attempts of every task seed in turn; the exit status of the driver."""
    for task_seed in config["task_seeds"]:
        while True:
            attempts = attempts_of(read_ledger(config), config["stage"], task_seed)
            # the log numbers go on over the commits of the runs, and the stops are counted anew at each (section 5)
            attempts_at_the_commit = [
                entry for entry in attempts if entry["started"]["git_commit"] == config["git_commit"]
            ]
            if attempts and "ended" not in attempts[-1]:
                if attempts[-1]["started"]["git_commit"] != config["git_commit"]:
                    print(
                        f"refused: the last attempt at task seed {task_seed} ran at another commit and has not ended;"
                        " such an attempt is one of the pilot, since the confirmatory runs are made at one commit; the"
                        " driver is started with the configuration of that commit and its run checkout and left to"
                        " end, so that it judges the attempt by the rules of section 7, and this is listed in section"
                        " 8.2; that driver goes on with the pilot at its commit as section 5 says, and only once it has"
                        " ended is the driver at git_commit started again; if that driver ends again while an attempt"
                        " of that commit has no end, for a cause that only a change of a file of that commit can"
                        " remove, no confirmatory run starts and the pre-registration is revised, which is listed in"
                        " section 8.2 (section 7)",
                        file=sys.stderr,
                    )
                    return EXIT_STATUS_REFUSED
                state_before = saved_state(config, task_seed, len(attempts))
                if state_before is None:
                    record_not_started(config, task_seed, len(attempts), NOT_STARTED_AT_THE_NEXT_START)
                    exit_status = 0
                else:
                    result = {"note": JUDGED_AT_THE_NEXT_START}
                    exit_status = end_attempt(config, task_seed, len(attempts), result, state_before)
            elif has_no_more_attempts(attempts_at_the_commit):
                break
            else:
                is_rerun = any(attempt["ended"]["outcome"] != "not_started" for attempt in attempts_at_the_commit)
                if not is_rerun and (Path(config["runs_checkout"]) / run_directory_of(config, task_seed)).exists():
                    print(
                        f"refused: the run directory of task seed {task_seed} exists before an attempt at git_commit"
                        " that is not a rerun; it is moved away by hand and listed in section 8.2 (section 7)",
                        file=sys.stderr,
                    )
                    return EXIT_STATUS_REFUSED
                exit_status = make_attempt(config, task_seed, len(attempts) + 1, is_rerun)
            if exit_status:
                return exit_status
    return 0


def drive(config) -> int:
    refusals = configuration_refusals(config)
    if refusals:
        for refusal in refusals:
            print(f"refused: {refusal}", file=sys.stderr)
        return EXIT_STATUS_REFUSED
    lock_files = lock_checkouts(config)
    if lock_files is None:
        print(
            "another driver runs in runs_checkout or in results_checkout; not starting; the driver is started again"
            " once the other driver has ended (section 7)",
            file=sys.stderr,
        )
        return EXIT_STATUS_RUN_RUNNING
    try:
        still_running = running_runs(Path(config["runs_checkout"]))
        if still_running:
            print(
                f"a run is running in runs_checkout (process ids {still_running}); not starting; the driver is started"
                " again once the run has ended, and the time limit of a run that goes on after its driver stopped is"
                " kept by hand (section 7)",
                file=sys.stderr,
            )
            return EXIT_STATUS_RUN_RUNNING
        refusals = checkout_refusals(config)
        refusals = refusals or ledger_refusals(config)
        if refusals:
            for refusal in refusals:
                print(f"refused: {refusal}", file=sys.stderr)
            return EXIT_STATUS_REFUSED
        exit_status = make_the_runs(config)
        if config["push"]:
            after_the_last_try = "origin lacks commits of results_checkout, which are pushed by hand"
            if not push(Path(config["results_checkout"]), config["push_target"], after_the_last_try):
                exit_status = exit_status or EXIT_STATUS_NOT_PUSHED
        return exit_status
    finally:
        for lock_file in lock_files:
            lock_file.close()


def main(argument_list: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="the configuration, a JSON file with the keys above")
    with open(parser.parse_args(argument_list).config, encoding="utf-8") as config_file:
        try:
            config = json.load(config_file)
        except ValueError:
            print("refused: the configuration is not a JSON file", file=sys.stderr)
            return EXIT_STATUS_REFUSED
    return drive(config)


if __name__ == "__main__":
    sys.exit(main())
