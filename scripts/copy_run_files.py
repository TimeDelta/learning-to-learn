"""Make the committed copies of the files of a finished run of evolve_update_rules.py and of the output of the
benchmark gate, as sections 6, 5 and 3 of docs/preregistration_update_rules.md describe them, and restore the files of
a run from their copy.

    python scripts/copy_run_files.py run RUN_DIRECTORY DESTINATION_ROOT --task-seed T --search-seed S \\
        --git-commit HASH --expected-environment JSON --expected-arguments JSON \\
        --run-checkout PATH --results-checkout PATH
    python scripts/copy_run_files.py gate ORIGINAL COPY --git-commit HASH \\
        --expected-environment JSON --expected-arguments JSON --run-checkout PATH --results-checkout PATH
    python scripts/copy_run_files.py restore COPY_DIRECTORY RUN_DIRECTORY

Each writes nothing when a check fails. They print one line per reason and end with exit status 2 (refused) or, for
a run or a gate output that its exclusion rule excludes, 3 (excluded). Their messages never name a path, because
scripts/drive_update_rule_runs.py stores the messages of run in its ledger, which is committed: where a message names
a key path, a key that holds a path is written as <path>.

The check of section 6 lists every string of a parsed file, keys included, that begins with "/", holds the absolute
path of the run checkout, of the results checkout or of the home directory or holds an entry of
code.git_untracked_files or code_at_end.git_untracked_files as a whole name: with no NAME_CHARACTER (a letter, a digit,
".", "_" or "-") directly before or after it, so that the name x is found in max(x, y) and in /repo/x but not in
max_x, x-ray or x.orig. In a listed string each such name of an untracked file is replaced by "untracked file <k>",
k being the position of the name in the sorted list of the names of both lists (1, 2, ...); the names are replaced in
one pass, longer names first, so that no name is replaced inside another name or inside a replacement. Then each
absolute path (ABSOLUTE_PATH: a "/" at the start of the string or after a character that is not a NAME_CHARACTER, up to
the next whitespace character or quote) is replaced as PathCheck.last_component says: with every "/" at its end taken
off, by "~" and a rest when the home directory is not "/" and the path ends with the home directory and a rest that is
empty or begins with a character that is not a NAME_CHARACTER and holds no "/", wherever the home directory begins in it
(the home directory alone or before a parenthesis or a colon, also after another path, as in /usr/bin:<home directory>);
otherwise by its last component, os.path.basename of the path. So the home directory is never replaced by its last
component, the user name. The copy is checked again with the paths and names of the first check, leaving out the texts
"untracked file <k>" that the replacement wrote (REPLACED_NAME), and refused when that check still lists a string or
when a string holds an absolute path that names a file or a directory (NAMED_ABSOLUTE_PATH), which the check of section
6 does not list everywhere, so that no absolute path of the work machine is committed. It is refused as well when a
replaced string holds the user name as a whole name outside those texts while every occurrence of it as a whole name in
the string of the run lies inside an occurrence of the home directory or has a character that the replacement drops
(PathCheck.leaves_the_user_name), as when the name of an untracked file is a component of the home directory, such as
home in /home/<user name> (in the examples, <user name> stands for a user name that the rest of the example does not
hold as a whole name, such as someone), or when an absolute path begins inside the home directory, after a component of
it before the last that ends with a character that is not a NAME_CHARACTER, as /<user name> does in
x/home/c++/<user name> and in "/srv/<user name>/x x/home/c++/<user name>", whose replacement "x x/home/c++<user name>"
drops the user name of /srv/<user name>/x. Such a string is replaced by hand. The replacement drops every character of a
name of an untracked file that it replaces and, of an absolute path of the string that the replacement of these names
makes, the part before the suffix that PathCheck.last_component keeps and every "/" that it takes off at its end
(PathCheck.dropped_positions). As in section 6, no e-mail address is replaced: an address that a string of the run holds
outside an absolute path is kept, and the replacement of a path can make one of the text before the path and its last
component, as x@y from x@<home directory>/y.

run (sections 5, 6 and 7)
-------------------------
Copies the finished run in RUN_DIRECTORY to DESTINATION_ROOT/task_seed_<T>_search_seed_<S>/:

  protocol.json.gz, selection.json.gz, summary.json.gz   the files of the run compressed with gzip --no-name --best
  per_problem_log_ratios.json.gz                         the file of the run
  candidates.json.gz                                     the file of the run, when the run directory holds it
  manifest.json                                          for every committed file the SHA-256 and the size of the
                                                         original and of the committed file and the key path of
                                                         every replaced string, as the copy holds it

rules.pkl and the other files of the run directory are not copied; the manifest names them. candidates.json.gz
(OPTIONAL_RUN_FILE_NAMES), the record of the handed-over candidates, is copied when the run directory holds it. A run
of an earlier version of evolve_update_rules.py, such as a confirmatory run, holds none and is copied without it; the
manifest shows whether the copy holds it. A file with a replaced string is written from the parsed file as the run
writes it (WRITE_OPTIONS: json.dumps with indent=1 for protocol.json, selection.json and summary.json, with separators
"," and ":" for the content of per_problem_log_ratios.json.gz and of candidates.json.gz) and compressed with gzip
--no-name --best, without the options that the environment variable GZIP would add. The files are written to a
directory beside the destination, which is then renamed, so that a copy that fails leaves no destination. A
destination that holds the files of the copy already is accepted, so that a copy made again after an interruption
ends as the first one did.

protocol_json_sha256, selection_json_sha256 and rules_pkl_sha256 of candidates.json.gz name the files as the run wrote
them. When the copy replaced strings of protocol.json or selection.json, the committed and the restored file have
other bytes: the link from candidates.json.gz to such a copy is the original_sha256 of the file's entry in
manifest.json. rules.pkl is not committed, so the copy holds its SHA-256 only in candidates.json.gz and in
summary.json (file_sha256_before_the_held_out_problems).

--expected-environment is a JSON object with the version of each library of LIBRARY_NAMES, a string, and the value of
each build entry of BUILD_ENTRIES (the commit of neat-python, the BLAS, LAPACK, MKL and MKL-DNN of torch, the BLAS of
NumPy and the environment variables that choose instruction sets), any JSON value, null included, that section 4
gives. The entries that only another processor changes (PROCESSOR_ENTRIES of scripts/summarize_update_rule_runs.py)
and the model name of the processor are not compared. --expected-arguments is a JSON object with the value of every
argument that defines the protocol (sections 4 and 5), as the arguments of protocol.json record them: every argument
but those of ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL.

The run is refused when the run directory is missing, when a file of RUN_FILE_NAMES is missing or is not a standard
JSON file (protocol.json and summary.json: a JSON object), when the run directory holds a candidates.json.gz that is
not a gzipped standard JSON object, whose protocol_json_sha256 or selection_json_sha256 is not a SHA-256 (64 lowercase
hexadecimal digits) or not the SHA-256 of that file of the run, whose rules_pkl_sha256 is not the SHA-256 of rules.pkl
of the run directory (rules.pkl is hashed, never loaded) or that names a rules_pkl_sha256 while the run directory
holds no rules.pkl (candidates_file_refusals; a file whose recording_error is a text that is not empty may hold null
for a SHA-256 that the run could not compute), when the destination exists and holds other files, when
protocol.json names another task seed or search seed than the options, when the run checkout is not a directory or
does not hold the commit of --git-commit, when an expected value is not as above and when a copy fails the check. It
is excluded when its files record what the exclusion rule of section 7 names: another commit than --git-commit or
changed tracked files at the start of the run (code.git_commit, code.git_changed_tracked_files), an entry of
code.source_file_sha256 for a file that the commit does not hold or holds with another SHA-256, a commit that does not
hold CONFIG_FILE or a code.config_file_sha256 that is not the SHA-256 of CONFIG_FILE at the commit (git cat-file blob
in the run checkout), other library versions or other values of the build entries (environment) or other values of
the arguments that define the protocol (arguments) than the expected ones and a change of the code during the run
(summary.json: code_changed_during_run not false or code_differences not empty). A run that is excluded and refused at
once ends as excluded, since it is made again.

gate (section 3, "The output is committed ...")
-----------------------------------------------
Copies ORIGINAL, the output of scripts/check_problem_families.py, to COPY, whose file name must be
check_problem_families.json (GATE_COPY_NAME), with the value of arguments.output, the path given to --output, replaced
by that file name. The replacement is made in the bytes, so that every other byte stays as the gate wrote it. The
parsed copy is checked to differ from the parsed original in arguments.output only, and the check of section 6 is
made on it with the checkout in which the gate ran as the run checkout. The copy is refused when COPY exists, when
ORIGINAL cannot be read or is not a standard JSON file, lacks a key of GATE_OUTPUT_KEYS (section 3: a gate run has
finished only when its output holds every key of OUTPUT_KEYS), holds no arguments.output or holds its value more than
once, when an expected value is not as for run (--expected-arguments names no argument of
GATE_ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL, output and workers), when the run checkout is not a directory or does
not hold the commit of --git-commit and when that check lists a string of the copy, keys included, or a string of
the copy holds a NAMED_ABSOLUTE_PATH. Nothing else is replaced. The output is excluded by the exclusion rule of the
gate, which is that of run with --git-commit the commit that adds the pre-registration, the code and the environment
of the output in place of those of protocol.json, its code_changed_during_run and code_differences in place of those
of summary.json and its arguments compared without output and workers; an output that is excluded and refused at once
ends as excluded. The script prints the SHA-256 and the size of the original and of the copy, which are entered in
results/benchmark/README.md (section 8.1).

restore (section 6)
-------------------
Restores the files of RUN_FILE_NAMES of a run from COPY_DIRECTORY, a copy that run wrote, to RUN_DIRECTORY, and
candidates.json.gz when manifest.json lists it: protocol.json.gz, selection.json.gz and summary.json.gz are
decompressed, and per_problem_log_ratios.json.gz and candidates.json.gz are copied. Each committed file is checked
against manifest.json (its SHA-256 and its size) and each restored file of a copy that replaced no string against the
original that manifest.json describes. The files are written to a directory beside RUN_DIRECTORY, which is then
renamed. The restore is refused when COPY_DIRECTORY holds no manifest.json that can be read or one that is not the
manifest of a copy of a run (each file of RUN_FILE_NAMES once, candidates.json.gz at most once and no other file),
when it holds a file that manifest.json does not list, when a file that it lists is missing, differs from
manifest.json or does not decompress and when RUN_DIRECTORY exists. For each file whose copy replaced strings, it
prints their key paths as manifest.json gives them: the restored file holds the replacements, not the strings of the
run. The copy tool of the commit of the confirmatory runs takes only a manifest of four files and refuses one that
lists candidates.json.gz, so a copy that holds candidates.json.gz is restored with this version or a later one. A copy
without it, such as that of a confirmatory run, is restored by both versions in the same way.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

# the names of the files of a run, as in evolve_update_rules.py, which imports torch (a test checks that they agree)
JSON_FILE_NAMES = ("protocol.json", "selection.json", "summary.json")
PER_PROBLEM_FILE_NAME = "per_problem_log_ratios.json.gz"
CANDIDATES_FILE_NAME = "candidates.json.gz"
RULES_FILE_NAME = "rules.pkl"
# the files that every run has, and those that a run may lack (runs of earlier versions of evolve_update_rules.py)
RUN_FILE_NAMES = JSON_FILE_NAMES + (PER_PROBLEM_FILE_NAME,)
OPTIONAL_RUN_FILE_NAMES = (CANDIDATES_FILE_NAME,)
# the files that the run writes gzipped, which the copy holds as the run wrote them
GZIPPED_FILE_NAMES = (PER_PROBLEM_FILE_NAME, CANDIDATES_FILE_NAME)
# the name of the committed file of each file of a run
COMMITTED_NAMES = {
    name: name if name in GZIPPED_FILE_NAMES else f"{name}.gz" for name in RUN_FILE_NAMES + OPTIONAL_RUN_FILE_NAMES
}
# the keys of candidates.json.gz that name the SHA-256 of a file of the run, and that file, as in evolve_update_rules.py
# (a test checks that they agree)
FILE_NAME_BY_CANDIDATES_SHA256_KEY = {
    "protocol_json_sha256": "protocol.json",
    "selection_json_sha256": "selection.json",
    "rules_pkl_sha256": RULES_FILE_NAME,
}
SHA256_TEXT = re.compile(r"[0-9a-f]{64}")
MANIFEST_NAME = "manifest.json"
# the keys of an entry of the manifest that restore reads
MANIFEST_ENTRY_KEYS = (
    "original",
    "original_sha256",
    "original_bytes",
    "committed",
    "committed_sha256",
    "committed_bytes",
    "replaced_strings",
)
# how evolve_update_rules.py writes the content of each file (write_json, write_gzipped_json and run)
WRITE_OPTIONS = {
    **{name: {"indent": 1} for name in JSON_FILE_NAMES},
    **{name: {"separators": (",", ":")} for name in GZIPPED_FILE_NAMES},
}
GZIP_COMMAND = ("gzip", "--no-name", "--best")
ABSOLUTE_PATH = re.compile(r"(?<![\w.-])/[^\s\"']*")
NAMED_ABSOLUTE_PATH = re.compile(r"(?<![\w.-])/[\w.~-]")
# a character of a name: a name of an untracked file and the user name are matched only where no such character is
# directly before or after them, and the home directory only where no such character follows it (NAME_CHARACTER of
# scripts/drive_update_rule_runs.py; a test checks that they agree)
NAME_CHARACTER = r"[\w.-]"
# the text that the replacement writes for a name of an untracked file
REPLACED_NAME = re.compile(rf"(?<!{NAME_CHARACTER})untracked file \d+(?!{NAME_CHARACTER})")
# as in scripts/summarize_update_rule_runs.py, which imports torch; a test checks that they agree
LIBRARY_NAMES = ("python", "torch", "numpy", "scipy", "neat_python")
# the entries of the environment record that the exclusion rule compares besides the versions of LIBRARY_NAMES:
# ENVIRONMENT_ENTRIES_COMPARED of scripts/summarize_update_rule_runs.py without its PROCESSOR_ENTRIES (a test checks
# that they agree)
BUILD_ENTRIES = (
    "neat_python_commit",
    "torch_blas_info",
    "torch_lapack_info",
    "torch_mkl_version",
    "torch_mkldnn_version",
    "numpy_blas_name",
    "numpy_blas_version",
    "instruction_set_variables",
)
# the NEAT config of the runs and of the gate in the checkout, DEFAULT_CONFIG_FILE of evolve_update_rules.py (which
# imports torch; a test checks that they agree)
CONFIG_FILE = "neat-config-update-rules"
ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL = (
    "task_seed",
    "search_seed",
    "random_seed",
    "generations",
    "workers",
    "overwrite_output_dir",
    "output_directory_name",
    "config_file_name",
)
# the arguments of the gate that its exclusion rule does not compare (section 3)
GATE_ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL = ("output", "workers")
GATE_COPY_NAME = "check_problem_families.json"
# OUTPUT_KEYS of scripts/check_problem_families.py, which imports torch; a test checks that they agree
GATE_OUTPUT_KEYS = (
    "arguments",
    "code",
    "code_at_end",
    "code_changed_during_run",
    "code_differences",
    "environment",
    "thresholds",
    "problem_sets",
    "results",
    "eligible_training_families",
    "eligible_held_out_families",
    "seconds",
)
EXIT_STATUS_REFUSED = 2
EXIT_STATUS_EXCLUDED = 3


class Refused(Exception):
    """A check of a file failed; the message names no path."""


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def gzip_environment() -> Dict[str, str]:
    """The environment of gzip, without GZIP, whose options gzip would add to those of GZIP_COMMAND."""
    return {name: value for name, value in os.environ.items() if name != "GZIP"}


def compressed(data: bytes) -> bytes:
    """``data`` compressed with GZIP_COMMAND, checked to decompress to ``data``."""
    command = [*GZIP_COMMAND, "--stdout"]
    result = subprocess.run(command, input=data, capture_output=True, check=True, env=gzip_environment()).stdout
    if gzip.decompress(result) != data:
        raise RuntimeError("the output of gzip does not decompress to its input")
    return result


def refuse_constant(constant: str):
    raise ValueError(f"{constant} is not standard JSON")


def parsed_json(data: bytes):
    """The parsed JSON text ``data``; ``ValueError`` for NaN and infinities, which are not standard JSON."""
    return json.loads(data, parse_constant=refuse_constant)


def parsed_or_none(text: str):
    """The parsed JSON text ``text`` of an option; None when it is not standard JSON."""
    try:
        return parsed_json(text.encode("utf-8"))
    except ValueError:
        return None


def strings_with_key_paths(value, key_path: tuple = ()) -> Iterator[Tuple[str, tuple, bool]]:
    """(string, key path, whether the string is a key) for every string of a parsed JSON value."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, key_path + (key,), True
            yield from strings_with_key_paths(item, key_path + (key,))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from strings_with_key_paths(item, key_path + (index,))
    elif isinstance(value, str):
        yield value, key_path, False


def with_strings_replaced(value, replacements: Dict[str, str]):
    """``value`` with every string, keys included, that ``replacements`` holds replaced by its replacement;
    ``Refused`` when a replacement makes two keys of an object equal, which would lose one of its entries."""
    if isinstance(value, dict):
        result = {replacements.get(key, key): with_strings_replaced(item, replacements) for key, item in value.items()}
        if len(result) != len(value):
            raise Refused("a replacement makes two keys of an object equal")
        return result
    if isinstance(value, list):
        return [with_strings_replaced(item, replacements) for item in value]
    if isinstance(value, str):
        return replacements.get(value, value)
    return value


class PathCheck:
    """The check of section 6 for the checkouts of a run and the names of its untracked files."""

    def __init__(self, checkouts: Sequence[str], code_records: Sequence[Dict]):
        self.home_directory = os.path.abspath(os.path.expanduser("~"))
        # a home directory "/" would list every string that holds a "/"
        paths = [os.path.abspath(path) for path in checkouts] + [self.home_directory]
        self.paths = [path for path in paths if path != os.sep]
        names = sorted(
            {
                name
                for code in code_records
                if isinstance(code, dict)
                for name in (code.get("git_untracked_files") or [])
                if isinstance(name, str) and name
            }
        )
        self.position_of_name = {name: position for position, name in enumerate(names, start=1)}
        longer_names_first = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
        whole_name = rf"(?<!{NAME_CHARACTER})(?:{longer_names_first})(?!{NAME_CHARACTER})"
        self.untracked_name = re.compile(whole_name) if names else None
        # the last component of the home directory, the user name, as a whole name and the start of every occurrence of
        # the home directory, overlapping ones included; None for the home directory "/"
        self.user_name = self.home_directory_start = None
        if self.home_directory != os.sep:
            user_name = re.escape(os.path.basename(self.home_directory))
            self.user_name = re.compile(rf"(?<!{NAME_CHARACTER}){user_name}(?!{NAME_CHARACTER})")
            self.home_directory_start = re.compile(f"(?={re.escape(self.home_directory)})")

    def holds_an_untracked_name(self, text: str, replaced: bool = False) -> bool:
        """Whether ``text`` holds a name of an untracked file as a whole name; with ``replaced``, the texts
        "untracked file <k>" that the replacement wrote are left out."""
        if self.untracked_name is None:
            return False
        if replaced:
            # NUL, which is in no name of a file and is not a character of a name
            text = REPLACED_NAME.sub("\0", text)
        return self.untracked_name.search(text) is not None

    def is_listed(self, text: str, replaced: bool = False) -> bool:
        return (
            text.startswith("/")
            or any(path in text for path in self.paths)
            or self.holds_an_untracked_name(text, replaced)
        )

    def holds_a_path(self, text: str, replaced: bool = False) -> bool:
        """Whether no committed copy may hold the string: the check lists it or it holds a NAMED_ABSOLUTE_PATH; with
        ``replaced``, the check of a copy, which leaves out the texts that the replacement wrote."""
        return self.is_listed(text, replaced) or NAMED_ABSOLUTE_PATH.search(text) is not None

    def replaced_name(self, name: str) -> str:
        """The text "untracked file <k>" that replaces the name ``name`` of an untracked file."""
        return f"untracked file {self.position_of_name[name]}"

    def without_untracked_names(self, text: str) -> str:
        """``text`` with every name of an untracked file as a whole name replaced (replaced_name), the first step of
        ``replaced``."""
        if self.untracked_name is None:
            return text
        return self.untracked_name.sub(lambda match: self.replaced_name(match[0]), text)

    def replaced(self, text: str) -> str:
        return ABSOLUTE_PATH.sub(lambda match: self.last_component(match[0]), self.without_untracked_names(text))

    def kept_part(self, path: str) -> Tuple[str, int, int]:
        """The text that last_component writes in place of the absolute path ``path`` before the part of the path that
        it keeps, and the start and the end of that part in ``path``: "~" and the rest after the home directory or ""
        and the last component, as last_component says and as kept_part of scripts/drive_update_rule_runs.py gives
        them (a test compares the two). last_component drops the part of the path before that part and every "/" at
        the end of the path."""
        without_the_end = path.rstrip("/")
        end = len(without_the_end)
        if self.home_directory != os.sep:
            # the rest after the home directory holds no "/", so the home directory ends at the last component
            at_the_end = re.search(re.escape(self.home_directory) + rf"(?!{NAME_CHARACTER})([^/]*)\Z", without_the_end)
            if at_the_end is not None:
                return "~", at_the_end.start(1), end
        return "", end - len(os.path.basename(without_the_end)), end

    def last_component(self, path: str) -> str:
        """The replacement of the absolute path ``path`` (section 6), as last_component of
        scripts/drive_update_rule_runs.py makes it (a test compares the two). Every "/" at the end of the path is taken
        off first. Unless the home directory is "/", the path then becomes "~" and a rest when it ends with the home
        directory and that rest: a rest that is empty or begins with a character that is not a NAME_CHARACTER (a
        parenthesis or a colon, for example) and holds no "/". The home directory may begin the path or follow any of
        its characters, as in /usr/bin:<home directory> or /mnt<home directory>; since the rest holds no "/", at most
        one occurrence of the home directory is followed by such a rest. So the home directory, alone or followed by
        such a rest, is never replaced by its last component, the user name. Every other path becomes its last
        component, os.path.basename of the path without the "/" at its end: the part after its last "/", which is ""
        for a path that holds nothing but "/". So <home directory>) becomes ~), and so does
        /usr/bin:<home directory>); a path below the home directory, such as <home directory>/x, becomes x, and so
        does <home directory>)/x; /srv/alice/ becomes alice (kept_part)."""
        written, start, end = self.kept_part(path)
        return written + path[start:end]

    def dropped_positions(self, text: str) -> Set[int]:
        """The positions in ``text`` of the characters that ``replaced`` drops: those of every name of an untracked file
        that it replaces and, in the text that the replacement of these names makes, those of every absolute path
        (ABSOLUTE_PATH) that last_component does not keep, before the part that it keeps or among the "/" that it takes
        off at its end (kept_part), given as their positions in ``text``; a character of a text "untracked file <k>"
        that the replacement wrote has none."""
        dropped: Set[int] = set()
        # origin[i]: the position in text of character i of the text that the replacement of the names makes; None for
        # a character of a text "untracked file <k>" that it wrote
        origin: List[Optional[int]] = []
        position = 0
        for name in self.untracked_name.finditer(text) if self.untracked_name is not None else ():
            origin += [*range(position, name.start()), *[None] * len(self.replaced_name(name[0]))]
            dropped.update(range(name.start(), name.end()))
            position = name.end()
        origin += range(position, len(text))
        for path in ABSOLUTE_PATH.finditer(self.without_untracked_names(text)):
            _, start, end = self.kept_part(path[0])
            for index in (*range(start), *range(end, len(path[0]))):
                if origin[path.start() + index] is not None:
                    dropped.add(origin[path.start() + index])
        return dropped

    def holds_the_user_name_only_inside_the_home_directory_or_dropped(self, text: str) -> bool:
        """Whether every occurrence of the user name, the last component of the home directory, as a whole name in
        ``text`` lies inside an occurrence of the home directory, overlapping occurrences and those that a
        NAME_CHARACTER follows included, or is dropped: has a character that ``replaced`` drops (dropped_positions), as
        the occurrences in the name of an untracked file notes/someone and in /srv/someone/x have with the home
        directory /home/c++/someone; also when ``text`` holds no such occurrence; False for the home directory "/". As
        holds_the_user_name_only_inside_the_home_directory_or_dropped of scripts/drive_update_rule_runs.py where the
        two replacements drop the same characters, as for a text without an e-mail address and a check without names
        of untracked files (a test compares the two)."""
        if self.user_name is None:
            return False
        length = len(self.home_directory)
        home_spans = [(start.start(), start.start() + length) for start in self.home_directory_start.finditer(text)]
        outside = [
            name
            for name in self.user_name.finditer(text)
            if not any(home_start <= name.start() and name.end() <= home_end for home_start, home_end in home_spans)
        ]
        dropped = self.dropped_positions(text) if outside else set()
        return all(not dropped.isdisjoint(range(name.start(), name.end())) for name in outside)

    def leaves_the_user_name(self, text: str, replacement: str) -> bool:
        """Whether ``replacement``, the replacement of the listed string ``text``, holds the user name, the last
        component of the home directory, as a whole name outside the texts "untracked file <k>" that the replacement
        wrote (REPLACED_NAME), while every occurrence of it as a whole name in ``text`` lies inside the home directory
        or is dropped by the replacement (holds_the_user_name_only_inside_the_home_directory_or_dropped); False for the
        home directory "/". The replacement of the name of an untracked file that is a component of the home
        directory, such as home in /home/<user name>, can leave such a name, and so can the replacement of an absolute
        path that begins inside an occurrence of the home directory, after a component of it before the last that ends
        with a character that is not a NAME_CHARACTER: x/home/c++/<user name> becomes x/home/c++<user name> with the
        home directory /home/c++/<user name>, and "/srv/<user name>/x x/home/c++/<user name>" becomes
        "x x/home/c++<user name>", which no longer holds the user name of /srv/<user name>/x."""
        if self.user_name is None or self.user_name.search(REPLACED_NAME.sub("\0", replacement)) is None:
            return False
        return self.holds_the_user_name_only_inside_the_home_directory_or_dropped(text)

    def key_path_text(self, key_path: tuple, replaced: bool = False) -> str:
        """The key path in the form code.git_untracked_files[0], with every key that holds a path written as <path>;
        ``replaced`` for a key path of a copy."""
        text = ""
        for component in key_path:
            if isinstance(component, int):
                text += f"[{component}]"
            else:
                name = "<path>" if self.holds_a_path(component, replaced) else component
                text += f".{name}" if text else name
        return text

    def first_string_with_a_path(self, value, replaced: bool = False) -> str:
        """The key path of the first string of ``value``, keys included, that holds a path; "" when there is none;
        ``replaced`` for a copy."""
        for text, key_path, _ in strings_with_key_paths(value):
            if self.holds_a_path(text, replaced):
                return self.key_path_text(key_path, replaced)
        return ""


def committed_copy(name: str, original: bytes, parsed, check: PathCheck) -> Tuple[bytes, List[Dict]]:
    """The committed file for the file ``name`` of a run, whose bytes are ``original`` and whose parsed content is
    ``parsed``, and its replaced strings, each as its key path in the copy and whether it is a key or a value;
    ``Refused`` when the copy fails the check."""
    listed_places = [place for place in strings_with_key_paths(parsed) if check.is_listed(place[0])]
    replacements = {text: check.replaced(text) for text, _, _ in listed_places}
    copy = with_strings_replaced(parsed, replacements)
    # a replacement that holds no path but leaves the user name, which the check below lets through; a replacement that
    # holds a path is refused there. This check comes first: the check below names the key path in the copy, whose keys
    # can be such replacements; this one names the key path in the file of the run, where a key that holds the home
    # directory is written as <path>
    for text, key_path, _ in listed_places:
        replacement = replacements[text]
        if not check.holds_a_path(replacement, replaced=True) and check.leaves_the_user_name(text, replacement):
            raise Refused(
                f"the replacement of the string at {check.key_path_text(key_path)} holds the last component of the home"
                " directory, every occurrence of which as a whole name in the string lies inside the home directory or"
                " has a character that the replacement drops"
            )
    key_path_with_a_path = check.first_string_with_a_path(copy, replaced=True)
    if key_path_with_a_path:
        raise Refused(
            f"the string at {key_path_with_a_path} still holds a path or the name of an untracked file after the"
            " replacement"
        )
    replaced_strings = [
        {
            "key_path": check.key_path_text(tuple(replacements.get(part, part) for part in key_path), replaced=True),
            "replaced": "key" if is_key else "value",
        }
        for _, key_path, is_key in listed_places
    ]
    if not replacements:
        return (original if name in GZIPPED_FILE_NAMES else compressed(original)), []
    return compressed(json.dumps(copy, allow_nan=False, **WRITE_OPTIONS[name]).encode("utf-8")), replaced_strings


def blob_at_the_commit(run_checkout: str, commit: str, path: str) -> Optional[bytes]:
    """The content of the file ``path`` at ``commit`` in the run checkout; None when the commit does not hold it."""
    blob = subprocess.run(["git", "cat-file", "blob", f"{commit}:{path}"], cwd=run_checkout, capture_output=True)
    return blob.stdout if blob.returncode == 0 else None


def entries_that_differ_from_the_commit(source_file_sha256: Dict, run_checkout: str, commit: str) -> List[str]:
    """The entries of code.source_file_sha256 for a file that ``commit`` does not hold or holds with another
    SHA-256; ``Refused`` when the run checkout is not a directory or does not hold the commit."""
    if not Path(run_checkout).is_dir():
        raise Refused("the run checkout is not a directory")
    if subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=run_checkout, capture_output=True
    ).returncode:
        raise Refused("the run checkout does not hold the commit")
    differing = []
    for path, recorded_sha256 in source_file_sha256.items():
        blob = blob_at_the_commit(run_checkout, commit, path)
        if blob is None or sha256_of(blob) != recorded_sha256:
            differing.append(path)
    return differing


def expected_values_refusals(
    expected_environment, expected_arguments, not_defining: Sequence[str] = ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL
) -> List[str]:
    """What keeps the expected values of the options from being compared with the records of a run, or of the gate
    with ``not_defining`` GATE_ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL."""
    refusals = []
    if not isinstance(expected_environment, dict):
        refusals.append("--expected-environment is not a JSON object")
    else:
        missing = [name for name in LIBRARY_NAMES if not isinstance(expected_environment.get(name), str)]
        if missing:
            refusals.append(f"--expected-environment gives no version of {', '.join(missing)}")
        missing = [name for name in BUILD_ENTRIES if name not in expected_environment]
        if missing:
            refusals.append(f"--expected-environment gives no value of {', '.join(missing)}")
    if not isinstance(expected_arguments, dict):
        refusals.append("--expected-arguments is not a JSON object")
    else:
        named = sorted(set(expected_arguments) & set(not_defining))
        if named:
            refusals.append(f"--expected-arguments names arguments that do not define the protocol: {named}")
    return refusals


def differing_names(recorded, expected: Dict, names: Sequence[str]) -> List[str]:
    """The names among ``names`` whose value in the record ``recorded`` is not the expected one."""
    recorded = recorded if isinstance(recorded, dict) else {}
    return sorted(name for name in names if recorded.get(name, ()) != expected.get(name, ()))


def exclusion_reasons(
    start: Dict,
    end: Dict,
    arguments: argparse.Namespace,
    expected: Optional[Tuple[Dict, Dict]],
    names: Tuple[str, str] = ("protocol.json", "summary.json"),
    not_defining: Sequence[str] = ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL,
) -> List[str]:
    """What the files of the run record of the exclusion rule of section 7. ``start`` (protocol.json) records the
    code, the environment and the arguments; ``end`` (summary.json) records whether the code changed during the run;
    ``names`` names the two in the reasons; ``expected`` holds the expected environment and arguments, None when they
    cannot be compared. For the gate, both are its output and ``not_defining`` is
    GATE_ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL."""
    start_name, end_name = names
    code = start.get("code") if isinstance(start.get("code"), dict) else {}
    reasons = []
    if code.get("git_commit") != arguments.git_commit:
        reasons.append(f"{start_name} names commit {code.get('git_commit')}, not {arguments.git_commit}")
    if code.get("git_changed_tracked_files"):
        reasons.append("the run checkout had changed tracked files at the start of the run")
    source_file_sha256 = code.get("source_file_sha256") if isinstance(code.get("source_file_sha256"), dict) else {}
    differing = entries_that_differ_from_the_commit(source_file_sha256, arguments.run_checkout, arguments.git_commit)
    if differing:
        reasons.append(
            "code.source_file_sha256 names files that the commit does not hold or holds with another SHA-256:"
            f" {len(differing)}"
        )
    config = blob_at_the_commit(arguments.run_checkout, arguments.git_commit, CONFIG_FILE)
    if config is None:
        reasons.append(f"the commit does not hold {CONFIG_FILE}")
    elif code.get("config_file_sha256") != sha256_of(config):
        reasons.append(f"code.config_file_sha256 is not the SHA-256 of {CONFIG_FILE} at the commit")
    if expected is not None:
        expected_environment, expected_arguments = expected
        libraries = differing_names(start.get("environment"), expected_environment, LIBRARY_NAMES)
        if libraries:
            reasons.append(f"{start_name} records other versions than the expected ones of: {', '.join(libraries)}")
        build_entries = differing_names(start.get("environment"), expected_environment, BUILD_ENTRIES)
        if build_entries:
            reasons.append(
                f"{start_name} records other values than the expected ones of the build entries:"
                f" {', '.join(build_entries)}"
            )
        recorded_arguments = start.get("arguments") if isinstance(start.get("arguments"), dict) else {}
        defining = set(recorded_arguments) - set(not_defining)
        differing = differing_names(recorded_arguments, expected_arguments, sorted(defining | set(expected_arguments)))
        if differing:
            reasons.append(
                f"{start_name} records other values than the expected ones of the arguments that define the"
                f" protocol: {', '.join(differing)}"
            )
    if end.get("code_changed_during_run") is not False or end.get("code_differences"):
        reasons.append(f"{end_name} does not record that the code stayed unchanged during the run")
    return reasons


def candidates_file_refusals(candidates, originals: Dict[str, bytes], run_directory: Path) -> List[str]:
    """Why the parsed candidates.json.gz ``candidates`` of the run in ``run_directory``, whose files are ``originals``
    (name -> bytes), is not committed, one text for each case: it is not a JSON object, a SHA-256 that it names is not
    64 lowercase hexadecimal digits or not the SHA-256 of that file of the run (rules.pkl is hashed, never loaded), or
    it names rules_pkl_sha256 while the run directory holds no rules.pkl. A recording_error does not keep it from being
    committed: a file whose recording_error is a text that is not empty may hold null for a SHA-256, that of a file
    that the run could not read. Empty when nothing keeps it from being committed."""
    if not isinstance(candidates, dict):
        return [f"{CANDIDATES_FILE_NAME}: it is not a JSON object"]
    recording_error = candidates.get("recording_error")
    records_an_error = isinstance(recording_error, str) and recording_error != ""
    refusals = []
    rules_path = run_directory / RULES_FILE_NAME
    for key, file_name in FILE_NAME_BY_CANDIDATES_SHA256_KEY.items():
        value = candidates.get(key)
        if file_name == RULES_FILE_NAME and not rules_path.is_file():
            if value is not None:
                refusals.append(f"{CANDIDATES_FILE_NAME}: it names {key}, but the run directory holds no {file_name}")
        elif value is None and records_an_error:
            continue
        elif not isinstance(value, str) or SHA256_TEXT.fullmatch(value) is None:
            refusals.append(f"{CANDIDATES_FILE_NAME}: {key} is not a SHA-256 of 64 lowercase hexadecimal digits")
        elif value != sha256_of(originals[file_name] if file_name in originals else rules_path.read_bytes()):
            refusals.append(f"{CANDIDATES_FILE_NAME}: {key} is not the SHA-256 of {file_name} of the run")
    return refusals


def describe_copy(name: str, replaced_strings: List[Dict]) -> str:
    command = " ".join(GZIP_COMMAND)
    if not replaced_strings:
        return "the file of the run" if name in GZIPPED_FILE_NAMES else f"compressed with {command}"
    decompressed = "decompressed, " if name in GZIPPED_FILE_NAMES else ""
    return f"{decompressed}the listed strings replaced, written as the run writes it and compressed with {command}"


def holds_exactly(directory: Path, files: Dict[str, bytes]) -> bool:
    """Whether ``directory`` holds the files ``files`` (name -> bytes) and nothing else."""
    if not directory.is_dir() or sorted(path.name for path in directory.iterdir()) != sorted(files):
        return False
    return all((directory / name).is_file() and (directory / name).read_bytes() == data for name, data in files.items())


def write_directory(destination: Path, files: Dict[str, bytes]) -> None:
    """Write ``files`` to a directory beside ``destination`` and rename it to ``destination``."""
    partial = destination.parent / f".{destination.name}.partial"
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    for name, data in files.items():
        (partial / name).write_bytes(data)
    os.rename(partial, destination)


def copy_run(arguments: argparse.Namespace) -> int:
    run_name = f"task_seed_{arguments.task_seed}_search_seed_{arguments.search_seed}"
    run_directory = Path(arguments.run_directory)
    destination = Path(arguments.destination_root) / run_name
    if not run_directory.is_dir():
        refusals = ["the run directory is missing"]
    else:
        refusals = [f"{name} is missing" for name in RUN_FILE_NAMES if not (run_directory / name).is_file()]
    exclusions = []
    if not refusals:
        # the files to copy: those of RUN_FILE_NAMES and the files of OPTIONAL_RUN_FILE_NAMES that the run holds
        run_file_names = RUN_FILE_NAMES + tuple(
            name for name in OPTIONAL_RUN_FILE_NAMES if (run_directory / name).is_file()
        )
        originals = {name: (run_directory / name).read_bytes() for name in run_file_names}
        parsed = {}
        for name, original in originals.items():
            try:
                parsed[name] = parsed_json(gzip.decompress(original) if name in GZIPPED_FILE_NAMES else original)
            except (ValueError, EOFError, OSError, zlib.error):  # json.JSONDecodeError and gzip.BadGzipFile among them
                refusals.append(f"{name}: it is not a standard JSON file")
        protocol, summary = parsed.get("protocol.json"), parsed.get("summary.json")
        refusals += [
            f"{name}: it is not a JSON object"
            for name, value in (("protocol.json", protocol), ("summary.json", summary))
            if name in parsed and not isinstance(value, dict)
        ]
        if CANDIDATES_FILE_NAME in parsed:
            refusals += candidates_file_refusals(parsed[CANDIDATES_FILE_NAME], originals, run_directory)
        expected = [parsed_or_none(text) for text in (arguments.expected_environment, arguments.expected_arguments)]
        expected_refusals = expected_values_refusals(*expected)
        refusals += expected_refusals
        if isinstance(protocol, dict) and isinstance(summary, dict):
            if (protocol.get("task_seed"), protocol.get("search_seed")) != (arguments.task_seed, arguments.search_seed):
                refusals.append(
                    f"protocol.json names task seed {protocol.get('task_seed')} and search seed"
                    f" {protocol.get('search_seed')}, not {arguments.task_seed} and {arguments.search_seed}"
                )
            try:
                exclusions = exclusion_reasons(
                    protocol, summary, arguments, None if expected_refusals else (expected[0], expected[1])
                )
            except Refused as refusal:
                refusals.append(str(refusal))
            check = PathCheck(
                [arguments.run_checkout, arguments.results_checkout],
                [protocol.get("code"), summary.get("code_at_end")],
            )
            copies = {}
            for name in run_file_names:
                if name in parsed:
                    try:
                        copies[name] = committed_copy(name, originals[name], parsed[name], check)
                    except Refused as refusal:
                        refusals.append(f"{name}: {refusal}")
    if not exclusions and not refusals:
        entries = []
        for name in run_file_names:
            committed, replaced_strings = copies[name]
            entries.append(
                {
                    "original": name,
                    "original_sha256": sha256_of(originals[name]),
                    "original_bytes": len(originals[name]),
                    "committed": COMMITTED_NAMES[name],
                    "committed_sha256": sha256_of(committed),
                    "committed_bytes": len(committed),
                    "how": describe_copy(name, replaced_strings),
                    "replaced_strings": replaced_strings,
                }
            )
        gzip_version = subprocess.run(
            ["gzip", "--version"], capture_output=True, text=True, check=True, env=gzip_environment()
        ).stdout
        not_committed = sorted(path.name for path in run_directory.iterdir() if path.name not in run_file_names)
        manifest = {
            "run": run_name,
            "git_commit": arguments.git_commit,
            "gzip": gzip_version.splitlines()[0],
            "files": entries,
            "files_of_the_run_not_committed": not_committed,
        }
        files = {entry["committed"]: copies[entry["original"]][0] for entry in entries}
        files[MANIFEST_NAME] = (json.dumps(manifest, indent=1) + "\n").encode("utf-8")
        held_already = destination.exists() and holds_exactly(destination, files)
        if destination.exists() and not held_already:
            refusals.append("the destination exists and holds other files")
    for label, reasons in (("excluded", exclusions), ("refused", refusals)):
        for reason in reasons:
            print(f"{label}: {run_name}: {reason}", file=sys.stderr)
    if exclusions or refusals:
        return EXIT_STATUS_EXCLUDED if exclusions else EXIT_STATUS_REFUSED
    if not held_already:
        write_directory(destination, files)
    replaced_count = sum(len(entry["replaced_strings"]) for entry in entries)
    verb = "the destination holds already" if held_already else "wrote"
    print(f"{verb} {run_name}: {', '.join(sorted(files))}; {replaced_count} strings replaced")
    return 0


def copy_gate_output(arguments: argparse.Namespace) -> int:
    original_path, copy_path = Path(arguments.original), Path(arguments.copy)
    reasons = ["the copy exists"] if copy_path.exists() else []
    if copy_path.name != GATE_COPY_NAME:
        reasons.append(f"the file name of the copy is not {GATE_COPY_NAME}")
    expected = [parsed_or_none(text) for text in (arguments.expected_environment, arguments.expected_arguments)]
    expected_refusals = expected_values_refusals(*expected, not_defining=GATE_ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL)
    reasons += expected_refusals
    exclusions = []
    try:
        original_bytes = original_path.read_bytes()
        original = parsed_json(original_bytes)
    except OSError:
        original = None
        reasons.append("the original cannot be read")
    except ValueError:
        original = None
        reasons.append("it is not a standard JSON file")
    missing_keys = [key for key in GATE_OUTPUT_KEYS if key not in original] if isinstance(original, dict) else []
    if original is not None and (not isinstance(original, dict) or missing_keys):
        # section 3: a gate run has finished only when its output holds every key of OUTPUT_KEYS
        reasons.append(
            f"it is not the output of a finished gate run; it lacks {', '.join(missing_keys) or 'every key'}"
        )
        original = None
    arguments_record = original.get("arguments") if isinstance(original, dict) else None
    old_value = arguments_record.get("output") if isinstance(arguments_record, dict) else None
    if original is not None and not isinstance(old_value, str):
        reasons.append("it holds no arguments.output")
    elif original is not None:
        old_text, new_text = (json.dumps(value).encode("utf-8") for value in (old_value, GATE_COPY_NAME))
        copy_bytes = original_bytes.replace(old_text, new_text)
        # the parsed copy as it must be
        expected_copy = json.loads(original_bytes)
        expected_copy["arguments"]["output"] = GATE_COPY_NAME
        try:
            copy = json.loads(copy_bytes)
        except ValueError:
            copy = None
        if original_bytes.count(old_text) != 1:
            reasons.append(f"the value of arguments.output occurs {original_bytes.count(old_text)} times in its bytes")
        elif copy != expected_copy:
            reasons.append("the copy differs from the original in more than arguments.output")
        check = PathCheck(
            [arguments.run_checkout, arguments.results_checkout], [original.get("code"), original.get("code_at_end")]
        )
        key_path_with_a_path = check.first_string_with_a_path(expected_copy)
        if key_path_with_a_path:
            reasons.append(
                f"the string at {key_path_with_a_path} of the copy holds a path or the name of an untracked file"
            )
        # the output records the code and the environment as protocol.json does and the code at the end as
        # summary.json does (section 3)
        try:
            exclusions = exclusion_reasons(
                original,
                original,
                arguments,
                None if expected_refusals else (expected[0], expected[1]),
                names=("it", "it"),
                not_defining=GATE_ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL,
            )
        except Refused as refusal:
            reasons.append(str(refusal))
    for label, labelled_reasons in (("excluded", exclusions), ("refused", reasons)):
        for reason in labelled_reasons:
            print(f"{label}: the gate output: {reason}", file=sys.stderr)
    if exclusions or reasons:
        return EXIT_STATUS_EXCLUDED if exclusions else EXIT_STATUS_REFUSED
    copy_path.parent.mkdir(parents=True, exist_ok=True)
    copy_path.write_bytes(copy_bytes)
    for label, data in (("original", original_bytes), ("copy", copy_bytes)):
        print(f"{label}: SHA-256 {sha256_of(data)}, {len(data)} bytes")
    print("replaced arguments.output by the file name")
    return 0


def manifest_entries(manifest) -> Optional[List[Dict]]:
    """The entries of ``manifest`` in the order of RUN_FILE_NAMES and OPTIONAL_RUN_FILE_NAMES, checked to be those of a
    copy of a run: each file of RUN_FILE_NAMES once, each file of OPTIONAL_RUN_FILE_NAMES at most once and no other
    file, each under its committed name, with every key of MANIFEST_ENTRY_KEYS; None when they are not."""
    entries = manifest.get("files") if isinstance(manifest, dict) and isinstance(manifest.get("run"), str) else None
    if not isinstance(entries, list) or not all(
        isinstance(entry, dict) and all(key in entry for key in MANIFEST_ENTRY_KEYS) for entry in entries
    ):
        return None
    by_original = {
        entry["original"]: entry
        for entry in entries
        if isinstance(entry["original"], str) and entry["original"] in COMMITTED_NAMES
    }
    if len(by_original) != len(entries) or not set(RUN_FILE_NAMES) <= set(by_original):
        return None
    for name, entry in by_original.items():
        replaced_strings = entry["replaced_strings"]
        if entry["committed"] != COMMITTED_NAMES[name] or not isinstance(replaced_strings, list):
            return None
        if not all(isinstance(item, dict) and isinstance(item.get("key_path"), str) for item in replaced_strings):
            return None
    return [by_original[name] for name in RUN_FILE_NAMES + OPTIONAL_RUN_FILE_NAMES if name in by_original]


def restore_run(arguments: argparse.Namespace) -> int:
    copy_directory, run_directory = Path(arguments.copy_directory), Path(arguments.run_directory)
    reasons, entries, files = [], [], {}
    try:
        manifest = parsed_json((copy_directory / MANIFEST_NAME).read_bytes())
    except OSError:
        reasons.append(f"the copy holds no {MANIFEST_NAME} that can be read")
    except ValueError:
        reasons.append(f"{MANIFEST_NAME} is not a standard JSON file")
    else:
        entries = manifest_entries(manifest) or []
        if not entries:
            reasons.append(f"{MANIFEST_NAME} is not the manifest of a copy of a run")
        else:
            listed = {MANIFEST_NAME, *(entry["committed"] for entry in entries)}
            names = sorted(path.name for path in copy_directory.iterdir())
            reasons += [
                f"the copy holds {name}, which {MANIFEST_NAME} does not list" for name in names if name not in listed
            ]
    for entry in entries:
        name = entry["committed"]
        try:
            committed = (copy_directory / name).read_bytes()
        except OSError:
            reasons.append(f"{name} is missing from the copy or cannot be read")
            continue
        if (sha256_of(committed), len(committed)) != (entry["committed_sha256"], entry["committed_bytes"]):
            reasons.append(f"the SHA-256 or the size of {name} is not the one that {MANIFEST_NAME} gives")
            continue
        try:
            restored = committed if name in GZIPPED_FILE_NAMES else gzip.decompress(committed)
        except (EOFError, OSError, zlib.error):  # gzip.BadGzipFile among them
            reasons.append(f"{name} does not decompress")
            continue
        original_record = (entry["original_sha256"], entry["original_bytes"])
        if not entry["replaced_strings"] and (sha256_of(restored), len(restored)) != original_record:
            reasons.append(f"the restored {entry['original']} is not the original that {MANIFEST_NAME} describes")
            continue
        files[entry["original"]] = restored
    if run_directory.exists() or run_directory.is_symlink():
        reasons.append("the run directory exists")
    for reason in reasons:
        print(f"refused: {reason}", file=sys.stderr)
    if reasons:
        return EXIT_STATUS_REFUSED
    write_directory(run_directory, files)
    for entry in entries:
        if entry["replaced_strings"]:
            key_paths = ", ".join(item["key_path"] for item in entry["replaced_strings"])
            print(f"{entry['original']}: the copy replaced the strings at {key_paths}")
    print(f"restored {manifest['run']}: {', '.join(entry['original'] for entry in entries)}")
    return 0


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subcommands = parser.add_subparsers(dest="subcommand", required=True)
    run_parser = subcommands.add_parser("run", help="copy the files of a finished run (sections 5, 6 and 7)")
    run_parser.add_argument("run_directory", help="the output directory of the run")
    run_parser.add_argument("destination_root", help="the directory that receives task_seed_<T>_search_seed_<S>/")
    run_parser.add_argument("--task-seed", type=int, required=True)
    run_parser.add_argument("--search-seed", type=int, required=True)
    gate_parser = subcommands.add_parser(
        "gate", help="copy the output of the gate and check it against the exclusion rule of the gate (section 3)"
    )
    gate_parser.add_argument("original", help="the output file of scripts/check_problem_families.py")
    gate_parser.add_argument("copy", help=f"the copy, results/benchmark/{GATE_COPY_NAME}")
    for subparser, commit, defining in (
        (run_parser, "the commit of the runs", "every argument that defines the protocol (sections 4 and 5)"),
        (
            gate_parser,
            "the commit of the gate, which adds the pre-registration",
            "every argument of the command of the gate but output and workers (section 3)",
        ),
    ):
        subparser.add_argument("--git-commit", required=True, help=commit)
        subparser.add_argument(
            "--expected-environment",
            required=True,
            help="a JSON object: the version of each library and the value of each build entry of section 4",
        )
        subparser.add_argument("--expected-arguments", required=True, help=f"a JSON object: the value of {defining}")
        subparser.add_argument("--run-checkout", required=True, help="the checkout in which the run or the gate ran")
        subparser.add_argument("--results-checkout", required=True, help="the checkout in which the copy is committed")
    restore_parser = subcommands.add_parser(
        "restore", help="restore the files of a run from their committed copy (section 6)"
    )
    restore_parser.add_argument("copy_directory", help="the committed copy, task_seed_<T>_search_seed_<S>/")
    restore_parser.add_argument("run_directory", help="the run directory to write, which must not exist")
    return parser


def main(argument_list: Optional[Sequence[str]] = None) -> int:
    arguments = build_argument_parser().parse_args(argument_list)
    subcommands = {"run": copy_run, "gate": copy_gate_output, "restore": restore_run}
    return subcommands[arguments.subcommand](arguments)


if __name__ == "__main__":
    sys.exit(main())
