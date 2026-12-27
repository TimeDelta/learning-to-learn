"""Tests of the record of the exploratory diagnosis of the failed selections (scripts/explore_failed_selections.py,
results/update_rules_exploration/ and docs/exploration_failed_selections.md).

The committed genomes are JSON copies of the genomes of the runs' rules.pkl, which is not committed. When
export-rules wrote them it checked, outside this suite, that each copy gives the formula, the content key, the
probe values and the outcomes on the selection problems of its pickled genome bit for bit; these tests check that
the committed copies still give the formula that the run recorded, the content key that the pickled genome gave and,
up to rounding, its probe values.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import shutil

import pytest
from conftest import REPOSITORY_ROOT, load_script

import evolve_update_rules
import update_rule_graph
import update_rule_records

exploration = load_script("explore_failed_selections")

RECORD_DIRECTORY = REPOSITORY_ROOT / "results" / "update_rules_exploration"
RUNS_DIRECTORY = REPOSITORY_ROOT / "results" / "update_rules"
NOTE = REPOSITORY_ROOT / "docs" / "exploration_failed_selections.md"
CANDIDATES = evolve_update_rules.CANDIDATES_FILE_NAME
# The start of an absolute path of a machine or of a user's directory, or of an identifier of a session: none
# belongs in a committed file of the record.
MACHINE_TEXT = re.compile(r"/home/|/tmp/|/root/|/Users/|/private/|/var/folders/|[A-Za-z]:\\|session_")


def committed_run_directory(run_name: str):
    (directory,) = [path for path in RUNS_DIRECTORY.glob(f"*/{run_name}") if path.is_dir()]
    return directory


def exported_rules():
    return [
        (run, rule_name, entry)
        for run in exploration.read_json_file(str(RECORD_DIRECTORY / "rules.json.gz"))["runs"]
        for rule_name, entry in run["rules"].items()
    ]


# The probe runs in float32, and the machine that wrote the record gives its values bit for bit. A machine whose math
# library rounds exp or another function otherwise in the last bit gives other last bits, and a rule can enlarge
# them: the bias corrections 1 / (1 - exp(-c step)) of the Adam-like rules divide by about 0.001 at step 1. On the
# CI runner (ubuntu-26.04, 27 December 2026) a value of the constants_only rule of task seed 80 was
# 0.022173985838890076, where the record has 0.022173963487148285. A float64 recomputation of the probe moves no
# recorded value by more than 4.3e-6, and two committed rules whose probe values differ at all differ by at least
# 6.6e-5 in one of them (lion_random_search of task seeds 80 and 81), so this tolerance admits rounding and still
# tells every two of these rules apart.
PROBE_ABSOLUTE_TOLERANCE = 2e-5


def test_the_export_holds_the_22_rules_of_each_of_the_23_runs():
    runs = exploration.read_json_file(str(RECORD_DIRECTORY / "rules.json.gz"))["runs"]
    assert sorted(run["task_seed"] for run in runs) == [70, 71, 72] + list(range(80, 100))
    for run in runs:
        selection = exploration.read_run_file(str(committed_run_directory(run["run"])), "selection.json")
        assert list(run["rules"]) == list(selection["methods"])
        assert all(all(entry["round_trip"].values()) for entry in run["rules"].values())


def test_a_committed_genome_has_the_recorded_formula_and_the_updates_and_content_key_of_its_pickle():
    selection_by_run = {}
    differing_probe_values = []
    for run, rule_name, entry in exported_rules():
        if run["run"] not in selection_by_run:
            selection_by_run[run["run"]] = exploration.read_run_file(
                str(committed_run_directory(run["run"])), "selection.json"
            )
        genome = exploration.genome_from_record(entry["genome"])
        formula = update_rule_graph.describe_update_rule(genome)
        assert formula == entry["rule"] == selection_by_run[run["run"]]["methods"][rule_name]["rule"]
        assert exploration.content_key_sha256(genome) == entry["content_key_sha256"]
        probe_values = exploration.probe_parameter_values(genome)
        assert len(probe_values) == len(entry["probe_parameter_values"])
        for index, (value, pickled_value) in enumerate(zip(probe_values, entry["probe_parameter_values"])):
            if (value is None) != (pickled_value is None) or (
                value is not None and abs(value - pickled_value) > PROBE_ABSOLUTE_TOLERANCE
            ):
                differing_probe_values.append((run["run"], rule_name, index, value, pickled_value))
    assert differing_probe_values == []


def test_a_genome_survives_its_json_copy():
    _, _, entry = exported_rules()[0]
    genome = exploration.genome_from_record(entry["genome"])
    assert exploration.genome_record(genome) == entry["genome"]
    scaled = update_rule_graph.scale_update(genome, 0.5)
    copy = exploration.genome_from_record(exploration.genome_record(scaled))
    assert update_rule_graph.update_scale_of(copy) == 0.5
    assert exploration.probe_parameter_values(copy) == exploration.probe_parameter_values(scaled)


def test_the_generated_blocks_of_the_note_agree_with_the_record(capsys):
    status = exploration.main(["tables", str(RECORD_DIRECTORY), "--runs", str(RUNS_DIRECTORY), "--check", str(NOTE)])
    assert status == 0, capsys.readouterr().out


@pytest.mark.parametrize(
    "first, second",
    [
        # the largest f valid on meta-training of the selected nesterov_random_search rule (Table 9 of the note) in
        # the 9 failed confirmatory runs and in the 11 others: many ties
        (
            [2.0, 1.4, 2.0, 1.4, 1.5, 2.0, 1.75, 1.75, 1.75],
            [1.1, 1.5, 1.1, 1.1, 1.2, 1.2, 1.1, 1.0, 1.0, 1.1, 1.1],
        ),
        ([0.3, 1.2, 2.5, 0.7, 1.9], [1.0, 0.1, 3.3, 2.2, 0.4, 1.4]),
        ([1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]),
    ],
)
def test_the_exact_mann_whitney_test_gives_the_p_value_of_scipy_enumerating_every_split(first, second):
    import numpy
    import scipy.stats

    enumerated = scipy.stats.mannwhitneyu(
        first, second, alternative="two-sided", method=scipy.stats.PermutationMethod(n_resamples=numpy.inf)
    ).pvalue
    assert math.isclose(exploration.mann_whitney_p(first, second), enumerated, rel_tol=1e-9)


def test_a_new_search_record_holds_no_wall_time():
    for path in sorted((RECORD_DIRECTORY / "new_searches").glob("*.json.gz")):
        assert "seconds" not in exploration.read_json_file(str(path)), path.name


def test_tables_check_finds_a_changed_number(tmp_path, capsys):
    note_text = NOTE.read_text(encoding="utf-8")
    changed_text, count = re.subn(
        r"(\| 80 \| )(\d+)", lambda match: match.group(1) + "9" + match.group(2), note_text, 1
    )
    assert count == 1
    changed_note = tmp_path / "note.md"
    changed_note.write_text(changed_text, encoding="utf-8")
    status = exploration.main(
        ["tables", str(RECORD_DIRECTORY), "--runs", str(RUNS_DIRECTORY), "--check", str(changed_note)]
    )
    assert status == 1
    assert "differs" in capsys.readouterr().out


def test_the_exploration_uses_the_json_records_of_the_runs():
    for name in (
        "genome_record",
        "genome_from_record",
        "content_key_sha256",
        "structure_signature_sha256",
        "problem_descriptors",
        "TEACHER_STUDENT",
        "LEAST_SQUARES",
    ):
        assert getattr(exploration, name) is getattr(update_rule_records, name), name


@pytest.fixture
def run_with_candidates(small_update_rule_run, tmp_path):
    """A copy of the files of the small run that export-rules reads, with its candidates.json.gz."""
    run_directory = tmp_path / "task_seed_3_search_seed_3"
    run_directory.mkdir()
    for name in ("protocol.json", "selection.json", "rules.pkl", CANDIDATES):
        shutil.copyfile(small_update_rule_run.output_directory / name, run_directory / name)
    return run_directory


def with_the_candidates_changed(change):
    def change_directory(run_directory):
        path = run_directory / CANDIDATES
        candidates = exploration.read_json_file(str(path))
        change(candidates)
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            json.dump(candidates, handle)

    return change_directory


def with_another_candidate_selected(candidates):
    for method in candidates["methods"].values():
        selected_genome = method["candidates"][method["selected_candidate_index"]]["genome"]
        others = [
            index for index, candidate in enumerate(method["candidates"]) if candidate["genome"] != selected_genome
        ]
        if others:
            method["selected_candidate_index"] = others[0]
            return
    raise AssertionError("no method of the small run hands over two genomes")


def with_other_rules(run_directory):
    with open(run_directory / "rules.pkl", "ab") as handle:
        handle.write(b"\n")  # another SHA-256, and pickle.load reads the rules as before


def without_candidates_and_with_other_rules(run_directory):
    (run_directory / CANDIDATES).unlink()
    with_other_rules(run_directory)


RECORDING_ERROR = {"recording_error": "RuntimeError: the record failed", "methods": {}}
# change of the run directory, and the error of export-rules (None: it exports the rules)
CANDIDATES_CHECKS = {
    "the_file_of_the_run": (lambda run_directory: None, None),
    "no_candidates_file": (without_candidates_and_with_other_rules, None),
    "a_file_that_records_an_error": (
        with_the_candidates_changed(lambda candidates: candidates.update(RECORDING_ERROR)),
        None,
    ),
    # a run that could not compute the SHA-256 of its rules.pkl records the error and null
    "a_file_that_records_an_error_and_no_sha256_of_the_rules": (
        with_the_candidates_changed(lambda candidates: candidates.update(RECORDING_ERROR, rules_pkl_sha256=None)),
        None,
    ),
    "other_rules": (with_other_rules, "does not name the SHA-256 of the rules.pkl of the run"),
    "a_file_that_records_an_error_and_other_rules": (
        with_the_candidates_changed(lambda candidates: candidates.update(RECORDING_ERROR, rules_pkl_sha256="0" * 64)),
        "does not name the SHA-256 of the rules.pkl of the run",
    ),
    # the copy tool's test of a recorded error: a text that is not empty
    "an_empty_recording_error_and_no_sha256_of_the_rules": (
        with_the_candidates_changed(
            lambda candidates: candidates.update(RECORDING_ERROR, recording_error="", rules_pkl_sha256=None)
        ),
        "is neither null nor a text that is not empty",
    ),
    "a_recording_error_that_is_not_a_text": (
        with_the_candidates_changed(lambda candidates: candidates.update(RECORDING_ERROR, recording_error=["error"])),
        "is neither null nor a text that is not empty",
    ),
    "a_file_without_an_error_and_without_the_sha256_of_the_rules": (
        with_the_candidates_changed(lambda candidates: candidates.update(rules_pkl_sha256=None)),
        "does not name the SHA-256 of the rules.pkl of the run",
    ),
    "the_methods_in_another_order": (
        with_the_candidates_changed(
            lambda candidates: candidates.update(methods=dict(reversed(candidates["methods"].items())))
        ),
        "name other methods",
    ),
    "another_selected_candidate": (
        with_the_candidates_changed(with_another_candidate_selected),
        "is not the genome of rules.pkl",
    ),
}


@pytest.mark.parametrize("change_directory, error", CANDIDATES_CHECKS.values(), ids=list(CANDIDATES_CHECKS))
def test_export_rules_checks_the_candidates_file_against_the_files_of_the_run(
    change_directory, error, run_with_candidates
):
    run_directory = run_with_candidates
    change_directory(run_directory)
    if error is None:
        (run,) = exploration.export_rules([str(run_directory)])["runs"]
        assert list(run["rules"]) == list(exploration.read_run_file(str(run_directory), "selection.json")["methods"])
    else:
        with pytest.raises(RuntimeError, match=error):
            exploration.export_rules([str(run_directory)])


@pytest.mark.parametrize(
    "path",
    sorted(path for path in RECORD_DIRECTORY.rglob("*") if path.is_file())
    + [NOTE, REPOSITORY_ROOT / "scripts" / "explore_failed_selections.py"],
    ids=lambda path: str(path.relative_to(REPOSITORY_ROOT)),
)
def test_no_file_of_the_record_holds_a_machine_path(path):
    content = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    match = MACHINE_TEXT.search(content.decode("utf-8"))
    assert match is None, f"{path.name} holds {match.group(0)!r}"
