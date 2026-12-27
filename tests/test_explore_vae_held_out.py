"""Tests of the exploratory record of which held-out rules the graph VAE gets right (scripts/explore_vae_held_out.py,
results/graph_vae/held_out_by_graph/ and docs/exploration_vae_held_out.md).
"""

from __future__ import annotations

import importlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from fractions import Fraction

import pytest
from conftest import REPOSITORY_ROOT, load_script

import update_rule_statistics

exploration = load_script("explore_vae_held_out")

RESULTS_DIRECTORY = REPOSITORY_ROOT / "results" / "graph_vae"
DATA_DIRECTORY = RESULTS_DIRECTORY / exploration.DATA_DIRECTORY_NAME
NOTE = REPOSITORY_ROOT / "docs" / "exploration_vae_held_out.md"
SCRIPT = REPOSITORY_ROOT / "scripts" / "explore_vae_held_out.py"
# The start of an absolute path of a machine or of a user's directory, or of an identifier of a session: none
# belongs in a committed file of the record.
MACHINE_TEXT = re.compile(r"/home/|/tmp/|/root/|/Users/|/private/|/var/folders/|[A-Za-z]:\\|session_")


def data_file(name: str) -> dict:
    return json.loads((DATA_DIRECTORY / f"{name}.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def comparisons():
    return {comparison.commit: comparison for comparison in exploration.load_comparisons(str(RESULTS_DIRECTORY))}


@pytest.mark.parametrize("name, random_seed, commit", exploration.COMPARISONS)
def test_the_data_files_have_the_training_and_held_out_keys_of_every_summary(name, random_seed, commit):
    data = data_file(name)
    assert data["random_seed"] == random_seed
    keys = {side: [rule["key"] for rule in data["rules"] if rule["side"] == side] for side in ("training", "held_out")}
    assert [rule["side"] for rule in data["rules"]] == ["training"] * 96 + ["held_out"] * 24
    for summary_path in sorted((RESULTS_DIRECTORY / name).glob("*/summary.json")):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary["arguments"]["random_seed"] == random_seed
        assert summary["run_start"]["git_commit"].startswith(commit)
        for split, side in (("train", "training"), ("test", "held_out")):
            assert summary["teacher_forced_decisions"][split]["rule_keys"] == keys[side], summary_path.parent.name
            assert summary["reconstruction"][split]["rule_keys"] == keys[side], summary_path.parent.name
        assert summary["rules"]["valid"] == sum(rule["valid"] for rule in data["rules"])


def test_the_generated_blocks_of_the_note_agree_with_the_committed_runs(capsys):
    status = exploration.main(["tables", str(RESULTS_DIRECTORY), "--check", str(NOTE)])
    assert status == 0, capsys.readouterr().out


def test_tables_check_finds_a_changed_number(tmp_path, capsys):
    note_text = NOTE.read_text(encoding="utf-8")
    changed_text, count = re.subn(r"(\| 98ed5a2 \| twin \| 3 \| [^|]*\| )(\d+)/", r"\g<1>1\2/", note_text)
    assert count == 1
    changed_note = tmp_path / "note.md"
    changed_note.write_text(changed_text, encoding="utf-8")
    status = exploration.main(["tables", str(RESULTS_DIRECTORY), "--check", str(changed_note)])
    assert status == 1
    assert "the block held-out-by-class of the note differs" in capsys.readouterr().out


def test_tables_check_finds_a_missing_block(tmp_path, capsys):
    note_text = NOTE.read_text(encoding="utf-8")
    without_block = exploration.BLOCK_PATTERN.sub(
        lambda match: "" if match.group("name") == "split-null" else match.group(0), note_text
    )
    changed_note = tmp_path / "note.md"
    changed_note.write_text(without_block, encoding="utf-8")
    assert exploration.main(["tables", str(RESULTS_DIRECTORY), "--check", str(changed_note)]) == 1
    assert "the note lacks the block split-null" in capsys.readouterr().out


def test_graphs_writes_the_committed_data_file_of_the_replication_from_the_tree_of_the_repository(tmp_path):
    # The modules of the update-rule search are those of the replication's rule set, split and graph format
    # (results/graph_vae/held_out_by_graph/README.md), and the command takes about 25 s with one thread.
    output = tmp_path / "encoder_replication_6d00399.json"
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    command = [sys.executable, "-I", "-B", str(SCRIPT), "graphs", str(REPOSITORY_ROOT), "--random-seed", "2"]
    completed = subprocess.run(
        command + ["--output", str(output)], cwd=tmp_path, env=environment, capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert output.read_bytes() == (DATA_DIRECTORY / "encoder_replication_6d00399.json").read_bytes()


def test_graphs_refuses_a_process_that_has_loaded_a_module_of_the_search(tmp_path):
    # graphs must take every module of the search from the tree it is given, never from this repository
    importlib.import_module("update_rule_vae_bridge")
    with pytest.raises(RuntimeError, match="update_rule_vae_bridge.* are loaded already"):
        exploration.rules_and_split_of_tree(str(tmp_path), 2)


def rules_of_groups(group_sizes):
    return [group for group, size in enumerate(group_sizes) for _ in range(size)]


@pytest.mark.parametrize(
    "group_sizes, held_out_count",
    [([1, 1, 1, 1], 2), ([2, 1, 1], 2), ([3, 2, 2, 1, 1, 1], 4), ([4, 1, 1, 2], 3), ([2, 2, 2], 6), ([5, 3, 1], 1)],
)
def test_the_split_null_is_the_distribution_of_every_subset_of_held_out_rules(group_sizes, held_out_count):
    groups = rules_of_groups(group_sizes)
    twin_counts = Counter()
    for held_out in itertools.combinations(range(len(groups)), held_out_count):
        held_out_by_group = Counter(groups[index] for index in held_out)
        # a held-out rule is a twin when a rule of its group stays in training
        twin_counts[sum(count for group, count in held_out_by_group.items() if count < group_sizes[group])] += 1
    subset_count = math.comb(len(groups), held_out_count)
    expected = {twins: Fraction(count, subset_count) for twins, count in sorted(twin_counts.items())}
    distribution = exploration.held_out_twin_distribution(group_sizes, held_out_count)
    assert {twins: probability for twins, probability in distribution.items() if probability} == expected


def test_the_split_null_of_the_committed_rule_sets_has_the_means_of_the_note(comparisons):
    means = {}
    for commit, comparison in comparisons.items():
        distribution = exploration.held_out_twin_distribution(list(comparison.all_graph_counts.values()), 24)
        means[commit] = float(sum(twins * probability for twins, probability in distribution.items()))
    assert {commit: round(mean, 3) for commit, mean in means.items()} == {"98ed5a2": 3.945, "6d00399": 9.693}


@pytest.mark.parametrize("pair_count, tied_pairs", [(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (5, 2), (3, 3)])
def test_the_smallest_two_sided_p_is_the_smallest_over_every_sign_assignment(pair_count, tied_pairs):
    nonzero = pair_count - tied_pairs
    smallest = min(
        update_rule_statistics.exact_signed_rank_test(
            [sign * float(rank + 1) for rank, sign in enumerate(signs)] + [0.0] * tied_pairs
        ).two_sided_p_value
        for signs in itertools.product((-1, 1), repeat=nonzero)
    )
    assert exploration.smallest_two_sided_p(pair_count, tied_pairs) == smallest
    assert smallest == min(1.0, 2 / 2**nonzero)


def test_every_share_of_structure_decisions_gives_a_whole_number_of_decisions(comparisons):
    for comparison in comparisons.values():
        for encoder in exploration.ENCODERS:
            for training_seed in exploration.TRAINING_SEEDS:
                for side in (exploration.TRAINING, exploration.HELD_OUT):
                    assert comparison.structure_decisions_wrong(encoder, training_seed, side) >= 0


def test_a_share_of_structure_decisions_that_gives_no_whole_number_is_refused(monkeypatch):
    read_json_file = exploration.read_json_file

    def read_with_a_changed_share(path):
        content = read_json_file(path)
        if path.endswith(os.path.join("encoder_replication_6d00399", "attention_seed3", "summary.json")):
            content["teacher_forced_decisions"]["test"]["edge_accuracy"] += 1e-5
        return content

    monkeypatch.setattr(exploration, "read_json_file", read_with_a_changed_share)
    with pytest.raises(
        ValueError, match=r"attention_seed3 test: edge_accuracy times \d+ decisions is .*, not an integer"
    ):
        exploration.load_comparisons(str(RESULTS_DIRECTORY))


def test_the_readme_cites_the_numbers_of_the_note(comparisons):
    """The held-out statements of the README section "Graph VAE on update-rule graphs" give the counts of the tables."""
    readme_text = (REPOSITORY_ROOT / "README.md").read_text(encoding="utf-8")
    first, replication = comparisons["98ed5a2"], comparisons["6d00399"]
    runs = len(exploration.ENCODERS) * len(exploration.TRAINING_SEEDS)
    measures = ("teacher_forced", "same_structure")

    def counts(comparison, held_out_class, measure="teacher_forced"):
        """Rules of the class, their rule-runs right and all their rule-runs."""
        keys = exploration.held_out_keys_of_class(comparison, held_out_class)
        return len(keys), exploration.runs_of_rules(comparison, keys, measure), len(keys) * runs

    def runs_right(comparison, key, measure):
        return sum(comparison.runs_right(key, encoder, measure) for encoder in exploration.ENCODERS)

    # 98ed5a2: the classes, the held-out tuned seeds and the mutant with the graph of one of them
    twins, seed_graphs, others = (counts(first, name) for name in exploration.HELD_OUT_CLASSES)
    seeds = sorted((rule["key"], rule["tuned_seed"]) for rule in first.rules if rule["side"] == "held_out")
    (first_seed, second_seed) = [(key, name) for key, name in seeds if name is not None]
    (mutant,) = [key for key in exploration.held_out_keys_of_class(first, exploration.SEED_GRAPH) if key >= 10_000]
    (mutant_seed,) = first.seed_names_by_graph[first.graph(mutant)]
    # 98ed5a2: the structure form that held-out rules share with a training rule whose graph differs
    (form_group,) = [
        keys
        for keys in exploration.structure_form_groups(first)
        if any(first.rule_by_key[key]["side"] == "held_out" for key in keys)
    ]
    (training_key,) = [key for key in form_group if first.rule_by_key[key]["side"] == "training"]
    held_out_keys = sorted(key for key in form_group if key != training_key)
    ((right, decoded),) = {tuple(runs_right(first, key, measure) for measure in measures) for key in held_out_keys}
    # 6d00399: the same counts under both measures, and no held-out rule with a seed graph but no twin
    replication_twins, replication_others = (
        {counts(replication, held_out_class, measure) for measure in measures}
        for held_out_class in (exploration.TWIN, exploration.OTHER_GRAPH)
    )
    ((twin_count, twins_right, twin_rule_runs),) = replication_twins
    ((other_count, others_right, other_rule_runs),) = replication_others
    assert counts(replication, exploration.SEED_GRAPH)[0] == 0
    differences = [
        sum(exploration.per_run_cell(replication, "asynchronous", seed, "teacher_forced"))
        - sum(exploration.per_run_cell(replication, "attention", seed, "teacher_forced"))
        for seed in exploration.TRAINING_SEEDS
    ]
    tied, pairs = differences.count(0), len(differences)
    fragments = [
        f"the {twins[0]} held-out rules with the graph of a training rule are right in {twins[1]} of their {twins[2]}"
        f" rule-runs ({twins[0]} rules in {runs} runs), the held-out tuned seeds `{first_seed[1]}` (key"
        f" {first_seed[0]}) and `{second_seed[1]}` (key {second_seed[0]}) and rule {mutant}, which has the graph of"
        f" `{mutant_seed}`, in {seed_graphs[1]} of their {seed_graphs[2]} and the {others[0]} held-out rules with any"
        f" other graph in {others[1]} of their {others[2]}.",
        f"rules {held_out_keys[0]} and {held_out_keys[1]} have the structure form of training rule {training_key},"
        f" whose graph has one such output more, and they are decoded with the same structure in {decoded} of the"
        f" {runs} runs each but right under teacher forcing in {right} each.",
        f"With {tied} tied pairs among {pairs}, {exploration.smallest_two_sided_p(pairs, tied):g} is the smallest"
        " two-sided p that the exact test can give.",
        f"is one of the {twin_count} held-out rules with the graph of a training rule, which are right under teacher"
        f" forcing in {twins_right} of their {twin_rule_runs} rule-runs, while the {other_count} held-out rules with"
        f" other graphs are right in {others_right} of their {other_rule_runs} under either measure.",
    ]
    assert [fragment for fragment in fragments if fragment not in readme_text] == []


RECORD_FILES = sorted(path for path in DATA_DIRECTORY.rglob("*") if path.is_file()) + [NOTE, SCRIPT]


@pytest.mark.parametrize("path", RECORD_FILES, ids=lambda path: str(path.relative_to(REPOSITORY_ROOT)))
def test_no_file_of_the_record_holds_a_machine_path(path):
    match = MACHINE_TEXT.search(path.read_text(encoding="utf-8"))
    assert match is None, f"{path.name} holds {match.group(0)!r}"
