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


def test_tables_check_finds_an_unknown_block(tmp_path, capsys):
    note_text = NOTE.read_text(encoding="utf-8")
    changed_note = tmp_path / "note.md"
    changed_note.write_text(
        note_text + "\n" + exploration.formatted_block("old-table", "| 1 |") + "\n", encoding="utf-8"
    )
    assert exploration.main(["tables", str(RESULTS_DIRECTORY), "--check", str(changed_note)]) == 1
    assert "the note holds the unknown block old-table" in capsys.readouterr().out


def test_a_note_that_holds_a_block_twice_is_refused():
    note_text = NOTE.read_text(encoding="utf-8")
    (block,) = [
        match.group(0) for match in exploration.BLOCK_PATTERN.finditer(note_text) if match["name"] == "split-null"
    ]
    with pytest.raises(ValueError, match="the note holds the block split-null twice"):
        exploration.blocks_of_note(note_text + "\n" + block + "\n")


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


@pytest.mark.parametrize("module_name", ["update_rule_vae_bridge", "tasks"])
def test_graphs_refuses_a_process_that_has_loaded_a_module_of_the_tree(tmp_path, module_name):
    # graphs must take every module of the tree's top directory from the tree it is given, never from this
    # repository; update_rule_vae_bridge is one of TREE_MODULES, tasks a module of the tree's top directory
    importlib.import_module(module_name)
    (tmp_path / f"{module_name}.py").write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match=rf"\b{module_name}\b.* are loaded already"):
        exploration.rules_and_split_of_tree(str(tmp_path), 2)


# The evaluation script of a source tree as graphs reads it, reduced to what graphs reads: main parses the options,
# run_evaluation makes three rules (a tuned seed and a mutant for training, a mutant held out) and calls build_vae.
FAKE_EVALUATION_SCRIPT = """
import sys
from types import SimpleNamespace

{early_import}
import evolve_update_rules
import genes
import search_space_compression
import update_rule_evaluation
import update_rule_graph
import update_rule_vae_bridge
{last_import}

SETTINGS = {settings!r}


def run_start_record():
    raise AssertionError("graphs replaces run_start_record")


def build_vae(*arguments, **keyword_arguments):
    raise AssertionError("graphs replaces build_vae")


def make_the_vae():
    build_vae()


def run_evaluation(args):
    {run_import}
    rules = [SimpleNamespace(key=key) for key in (0, 10_000 + args.random_seed, 10_001)]
    scores = [SimpleNamespace(valid=valid) for valid in (True, False, True)]
    seed_tuning = SimpleNamespace(tuned_seeds={{"sgd": rules[0]}})
    train_rules, test_rules = rules[:2], rules[2:]
    {build_call}


def main(argument_list):
    options = dict(zip(argument_list[::2], argument_list[1::2]))
    run_evaluation(SimpleNamespace(**{{"random_seed": int(options["--random-seed"]), **SETTINGS}}))
"""
# The bridge of a fake tree: every rule has a graph of two nodes and one edge and its key as structure form.
FAKE_BRIDGE = """
from types import SimpleNamespace


class Values(list):
    def tolist(self):
        return list(self)

    def t(self):
        return Values(Values(column) for column in zip(*self))


def register_update_rule_vocabulary():
    return {"input": 0, "output": 1}


def genome_to_graph_data(genome):
    return SimpleNamespace(node_types=Values([0, 1]), edge_index=Values([Values([0]), Values([1])]))


def structure_form(genome):
    return ("form", genome.key)
"""


def fake_tree(
    directory, settings=None, build_call="build_vae()", module_from_elsewhere=None, in_the_run=False, utility=True
):
    """A source tree whose modules of the search are stubs (FAKE_EVALUATION_SCRIPT and FAKE_BRIDGE). With
    ``module_from_elsewhere`` its evaluation script imports that module of the tree's top directory from another
    directory first or, with ``in_the_run``, in run_evaluation before build_vae is called; without ``utility`` it does
    not import that module of TREE_MODULES."""
    tree = directory / "tree"
    (tree / "scripts").mkdir(parents=True)
    for name in exploration.TREE_MODULES + ("tasks",):
        (tree / f"{name}.py").write_text(FAKE_BRIDGE if name == "update_rule_vae_bridge" else "", encoding="utf-8")
    early_import = run_import = ""
    if module_from_elsewhere is not None:
        elsewhere = directory / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / f"{module_from_elsewhere}.py").write_text("", encoding="utf-8")
        statements = [f"sys.path.insert(0, {str(elsewhere)!r})", f"import {module_from_elsewhere}", "del sys.path[0]"]
        if in_the_run:
            run_import = "; ".join(statements)
        else:
            early_import = "\n".join(statements)
    script = FAKE_EVALUATION_SCRIPT.format(
        early_import=early_import,
        run_import=run_import,
        last_import="import utility" if utility else "",
        settings={**exploration.RULE_SETTINGS, **(settings or {})},
        build_call=build_call,
    )
    (tree / "scripts" / "evaluate_latent_guidance.py").write_text(script, encoding="utf-8")
    return tree


def run_graphs(tree, output, random_seed=0):
    command = [sys.executable, "-I", "-B", str(SCRIPT), "graphs", str(tree), "--random-seed", str(random_seed)]
    return subprocess.run(command + ["--output", str(output)], cwd=output.parent, capture_output=True, text=True)


def test_graphs_writes_the_rules_of_a_tree_in_the_order_of_its_split(tmp_path):
    output = tmp_path / "rules.json"
    completed = run_graphs(fake_tree(tmp_path), output, random_seed=0)
    assert completed.returncode == 0, completed.stderr[-2000:]
    graph = exploration.graph_sha256(["input", "output"], [[0, 1]])
    expected_rules = [
        {
            "key": key,
            "side": side,
            "graph_sha256": graph,
            "structure_form_sha256": exploration.text_sha256(repr(("form", key))),
            "tuned_seed": tuned_seed,
            "nodes": 2,
            "edges": 1,
            "valid": valid,
        }
        for key, side, tuned_seed, valid in (
            (0, "training", "sgd", True),
            (10_000, "training", None, False),
            (10_001, "held_out", None, True),
        )
    ]
    assert output.read_text(encoding="utf-8") == exploration.data_file_text({"random_seed": 0, "rules": expected_rules})


OTHER_SETTINGS = "the tree's run has other rule settings than the committed runs at --random-seed 0: "


@pytest.mark.parametrize(
    "tree_options, message",
    [
        ({"build_call": "make_the_vae()"}, "build_vae was called from make_the_vae, not from run_evaluation"),
        ({"build_call": "pass"}, "run_evaluation ended without calling build_vae"),
        ({"module_from_elsewhere": "utility"}, "utility was loaded from "),
        # refused when the tree's evaluation script is loaded: without that check the run would start and end with
        # the error of a run without a build_vae call
        ({"module_from_elsewhere": "utility", "build_call": "pass"}, "utility was loaded from "),
        ({"module_from_elsewhere": "tasks"}, "tasks was loaded from "),
        # checked only after the run, as tasks is not loaded yet when the tree's evaluation script is loaded
        ({"module_from_elsewhere": "tasks", "in_the_run": True}, "tasks was loaded from "),
        ({"utility": False}, "the tree's evaluation script did not load utility"),
        ({"settings": {"steps": 4}}, OTHER_SETTINGS + "{'steps': 4}"),
        ({"settings": {"random_seed": 7}}, OTHER_SETTINGS + "{'random_seed': 7}"),
    ],
    ids=[
        "caller",
        "no build_vae call",
        "utility from elsewhere",
        "utility from elsewhere, no build_vae call",
        "tasks from elsewhere",
        "tasks from elsewhere in the run",
        "utility not loaded",
        "steps",
        "random seed",
    ],
)
def test_graphs_refuses_a_tree_whose_run_it_cannot_trust(tmp_path, tree_options, message):
    output = tmp_path / "rules.json"
    completed = run_graphs(fake_tree(tmp_path, **tree_options), output, random_seed=0)
    assert completed.returncode == 1 and f"RuntimeError: {message}" in completed.stderr, completed.stderr[-2000:]
    assert not output.exists()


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


def _set(path, value):
    """A change of a summary or a data file: the entry at the dotted ``path`` becomes ``value``, or ``value`` of the
    entry."""

    def change(content):
        *keys, last_key = path.split(".")
        node = content
        for key in keys:
            node = node[key]
        node[last_key] = value(node[last_key]) if callable(value) else value

    return change


@pytest.mark.parametrize(
    "change, message",
    [
        (_set("arguments.steps", 31), "argument steps is 31, not 30"),
        (_set("arguments.random_seed", 2), "argument random_seed is 2, not 0"),
        (_set("run_start.git_commit", "0" * 40), "the run is of commit " + "0" * 40),
        (_set("rules.valid", lambda valid: valid + 1), "rules {"),
        (_set("teacher_forced_decisions.test.rule_keys", lambda keys: keys[::-1]), "the test rule keys differ"),
        (_set("reconstruction.train.rule_keys", lambda keys: keys[:-1]), "the train rule keys differ"),
        (
            _set("teacher_forced_decisions.train.rules_with_every_structure_decision_right", lambda right: right + 1),
            "the train rules right under teacher forcing do not add up",
        ),
        (
            _set("reconstruction.test.same_structure_ignoring_constants", lambda same: same + 1),
            "the test rules decoded with the same structure do not add up",
        ),
        (_set("reconstruction.test.valid_originals", -1), "-1 valid test rules, not"),
    ],
    ids=[
        "steps",
        "random seed",
        "commit",
        "rule counts",
        "held-out keys",
        "training keys",
        "teacher forcing sum",
        "same structure sum",
        "valid originals",
    ],
)
def test_a_summary_of_other_rules_or_other_runs_is_refused(monkeypatch, change, message):
    read_json_file = exploration.read_json_file
    changed_summary = os.path.join("encoder_comparison_98ed5a2", "asynchronous_seed5", "summary.json")

    def read_with_a_change(path):
        content = read_json_file(path)
        if path.endswith(changed_summary):
            change(content)
        return content

    monkeypatch.setattr(exploration, "read_json_file", read_with_a_change)
    with pytest.raises(ValueError, match=re.escape(f"encoder_comparison_98ed5a2/asynchronous_seed5: {message}")):
        exploration.Comparison(str(RESULTS_DIRECTORY), "encoder_comparison_98ed5a2", 0, "98ed5a2")


@pytest.mark.parametrize(
    "change, message",
    [
        (_set("random_seed", 2), "is for --random-seed 2"),
        # the first rule twice, which check_summary would also refuse, with another message
        (_set("rules", lambda rules: rules + rules[:1]), "holds a key twice"),
    ],
    ids=["random seed", "key twice"],
)
def test_a_data_file_of_other_rules_is_refused(monkeypatch, change, message):
    read_json_file = exploration.read_json_file
    changed_data_file = os.path.join(exploration.DATA_DIRECTORY_NAME, "encoder_comparison_98ed5a2.json")

    def read_with_a_change(path):
        content = read_json_file(path)
        if path.endswith(changed_data_file):
            change(content)
        return content

    monkeypatch.setattr(exploration, "read_json_file", read_with_a_change)
    with pytest.raises(ValueError, match=re.escape(f"the data file of encoder_comparison_98ed5a2 {message}")):
        exploration.Comparison(str(RESULTS_DIRECTORY), "encoder_comparison_98ed5a2", 0, "98ed5a2")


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
        f" {runs} runs each but right under teacher forcing in {right} each.\n  The summaries do not record which"
        " graphs these decodes gave.",
        f"With {tied} tied pairs among {pairs}, {exploration.smallest_two_sided_p(pairs, tied):g} is the smallest"
        " two-sided p that the exact test can give.",
        f"is one of the {twin_count} held-out rules with the graph of a training rule, which are right under teacher"
        f" forcing in {twins_right} of their {twin_rule_runs} rule-runs, while the {other_count} held-out rules with"
        f" other graphs are right in {others_right} of their {other_rule_runs} under either measure.",
    ]
    assert [fragment for fragment in fragments if fragment not in readme_text] == []


RECORD_FILES = sorted(path for path in DATA_DIRECTORY.rglob("*") if path.is_file()) + [
    NOTE,
    SCRIPT,
    REPOSITORY_ROOT / "README.md",
]


@pytest.mark.parametrize("path", RECORD_FILES, ids=lambda path: str(path.relative_to(REPOSITORY_ROOT)))
def test_no_file_of_the_record_holds_a_machine_path(path):
    match = MACHINE_TEXT.search(path.read_text(encoding="utf-8"))
    assert match is None, f"{path.name} holds {match.group(0)!r}"
