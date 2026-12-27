"""Tests of the record of the exploratory diagnosis of the failed selections (scripts/explore_failed_selections.py,
results/update_rules_exploration/ and docs/exploration_failed_selections.md).

The committed genomes are JSON copies of the genomes of the runs' rules.pkl, which is not committed. When
export-rules wrote them it checked, outside this suite, that each copy gives the formula, the content key, the
probe values and the outcomes on the selection problems of its pickled genome bit for bit; these tests check that
the committed copies still give the formula that the run recorded and the probe values and content key that the
pickled genome gave.
"""

from __future__ import annotations

import gzip
import math
import re

import pytest
from conftest import REPOSITORY_ROOT, load_script

import update_rule_graph

exploration = load_script("explore_failed_selections")

RECORD_DIRECTORY = REPOSITORY_ROOT / "results" / "update_rules_exploration"
RUNS_DIRECTORY = REPOSITORY_ROOT / "results" / "update_rules"
NOTE = REPOSITORY_ROOT / "docs" / "exploration_failed_selections.md"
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


def test_the_export_holds_the_22_rules_of_each_of_the_23_runs():
    runs = exploration.read_json_file(str(RECORD_DIRECTORY / "rules.json.gz"))["runs"]
    assert sorted(run["task_seed"] for run in runs) == [70, 71, 72] + list(range(80, 100))
    for run in runs:
        selection = exploration.read_run_file(str(committed_run_directory(run["run"])), "selection.json")
        assert list(run["rules"]) == list(selection["methods"])
        assert all(all(entry["round_trip"].values()) for entry in run["rules"].values())


def test_a_committed_genome_has_the_recorded_formula_and_the_updates_and_content_key_of_its_pickle():
    selection_by_run = {}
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
        for value, pickled_value in zip(probe_values, entry["probe_parameter_values"]):
            # bit for bit on the machine that wrote the record; a CPU whose kernels round otherwise may differ in the
            # last bits
            assert (value is None and pickled_value is None) or math.isclose(
                value, pickled_value, rel_tol=1e-6, abs_tol=1e-12
            )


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
