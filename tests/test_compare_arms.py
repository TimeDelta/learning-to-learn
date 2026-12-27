"""Tests of scripts/compare_arms.py on synthetic runs: the tests of the plan and their order, Holm's adjustment,
the explanation checks, which runs are refused, the contrasts that a missing run leaves, --check and the help
text.

A synthetic run is the smallest summary that the script reads (``synthetic_summary``), written to a directory
``<arm>_seed<k>``. Its results are known: the tests compare them with direct calls of the functions of
update_rule_statistics on the differences that the runs were given.
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys

import pytest
from conftest import REPOSITORY_ROOT, load_script

from update_rule_statistics import (
    exact_sign_test,
    exact_signed_rank_test,
    hodges_lehmann_estimate,
    holm_adjusted_p_values,
)

compare = load_script("compare_arms")

BASELINE, COPIES, MORE_GRAPHS = "baseline", "copies", "more_graphs"
ARMS = (BASELINE, COPIES, MORE_GRAPHS)
TRAINING_SEEDS = list(range(8))
COMMIT = "0123456789abcdef0123456789abcdef01234567"
TRAINING_RULE_KEYS = list(range(10))
HELD_OUT_RULE_KEYS = [10_100, 10_101, 10_102, 10_103]
# Two tuned seeds, two pairs of non-seed rules that share a graph and four non-seed rules with a graph of their own.
TRAINING_GRAPHS = ["seed a", "seed b", "pair 1", "pair 1", "pair 2", "pair 2", "own 1", "own 2", "own 3", "own 4"]
TUNED_SEED_GRAPHS = ["seed a", "seed b"]
HELD_OUT_GRAPHS = ["held out 1", "held out 2", "held out 3", "held out 4"]
UNSCORED_RULE_KEYS = [700_000, 700_004, 700_005]
UNSCORED_GRAPHS = ["new 1", "new 2", "new 3"]
SCORED_DISTANCES = [2, 3, 1, 4]
UNSCORED_DISTANCES = [1, 2, 1, 3]
EPOCHS, BATCH_SIZE, COPIES_PER_RULE = 2, 4, 2
HELD_OUT_WRONG = compare.HELD_OUT_DECISIONS_WRONG
HELD_OUT_RIGHT = compare.HELD_OUT_RULES_RIGHT
TRAINING_RIGHT = compare.TRAINING_RULES_RIGHT
SAME_GRAPH = compare.HELD_OUT_SAME_GRAPH


def synthetic_summary(arm, training_seed, wrong_by_rule, held_out_right, training_right_by_rule, same_graph):
    """The smallest summary of a run that compare_arms reads, with the given outcomes."""
    unscored_rules = len(UNSCORED_RULE_KEYS) if arm == MORE_GRAPHS else 0
    copies = COPIES_PER_RULE if arm == COPIES else 0
    scored = len(TRAINING_RULE_KEYS)
    unscored = copies * scored + unscored_rules
    held_out_count = len(HELD_OUT_RULE_KEYS)
    return {
        "arguments": {
            "output_dir": f"{arm}_seed{training_seed}",
            "rules": 14,
            "learning_rate": 0.003,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "split_by_graph": True,
            "unscored_training_rules": unscored_rules,
            "unscored_copies_per_training_rule": copies,
            "random_seed": 3,
            "training_seed": training_seed,
        },
        "run_start": {"start_time": "2027-01-01T00:00:00+00:00", "git_commit": COMMIT, "git_diff_sha256": None},
        "seeds": {
            "random_seed": 3,
            "training_seed": training_seed,
            "decoder_seed": 1_000 + training_seed,
            "seed_of_the_training_run": 2_000 + training_seed,
        },
        "rules": {
            "total": scored + held_out_count,
            "train": scored,
            "test": held_out_count,
            "split": "by_graph",
            "test_rule_keys": list(HELD_OUT_RULE_KEYS),
            "test_rule_graph_sha256": list(HELD_OUT_GRAPHS),
            "train_rule_keys": list(TRAINING_RULE_KEYS),
            "train_rule_graph_sha256": list(TRAINING_GRAPHS),
            "tuned_seed_graph_sha256": list(TUNED_SEED_GRAPHS),
            "unscored_training_rule_keys": list(UNSCORED_RULE_KEYS) if unscored_rules else [],
            "unscored_training_rule_graph_sha256": list(UNSCORED_GRAPHS) if unscored_rules else [],
            "test_rule_distance_to_the_nearest_scored_training_graph": list(SCORED_DISTANCES),
            "test_rule_distance_to_the_nearest_unscored_training_graph": {
                BASELINE: [None] * held_out_count,
                COPIES: list(SCORED_DISTANCES),
                MORE_GRAPHS: list(UNSCORED_DISTANCES),
            }[arm],
        },
        "seconds": {"scoring_all_rules": 10.0, "training_the_vae": 100.0 + training_seed + 10 * ARMS.index(arm)},
        "optimizer_steps": EPOCHS * math.ceil((scored + unscored) / BATCH_SIZE),
        "training_items": {
            "scored": scored,
            "unscored": unscored,
            "graphs_of_the_last_epoch": scored + unscored,
            "graphs_in_the_fitness_loss_of_the_last_epoch": scored,
        },
        "teacher_forced_decisions": {
            "train": {
                "rules": scored,
                "rule_keys": list(TRAINING_RULE_KEYS),
                "rules_with_every_structure_decision_right": sum(training_right_by_rule),
                "every_structure_decision_right_by_rule": list(training_right_by_rule),
            },
            "test": {
                "rules": held_out_count,
                "rule_keys": list(HELD_OUT_RULE_KEYS),
                "structure_decisions_wrong": sum(wrong_by_rule),
                "structure_decisions_wrong_by_rule": list(wrong_by_rule),
                "rules_with_every_structure_decision_right": held_out_right,
                "every_structure_decision_right_by_rule": [index < held_out_right for index in range(held_out_count)],
                "node_type_accuracy": 0.5 + 0.01 * training_seed,
            },
        },
        "reconstruction": {
            "test": {
                "rules": held_out_count,
                "rule_keys": list(HELD_OUT_RULE_KEYS),
                "same_graph": same_graph,
                "same_graph_by_rule": [index < same_graph for index in range(held_out_count)],
                "decoded_as_a_training_graph": 1,
                "decoded_as_a_training_graph_by_rule": [index == 3 for index in range(held_out_count)],
            }
        },
    }


# Held-out structure decisions wrong of every run, by arm and training seed: more_graphs has 1 to 9 fewer than
# copies (H1 rejects in favour of more_graphs) and differs from baseline by +2, -1, -3, +1, -2, -1, -4, +2.
HELD_OUT_WRONG_TOTALS = {
    BASELINE: [40, 42, 44, 40, 43, 41, 45, 38],
    COPIES: [43, 44, 48, 43, 50, 46, 50, 48],
    MORE_GRAPHS: [42, 41, 41, 41, 41, 40, 41, 40],
}
HELD_OUT_RIGHT_COUNTS = {BASELINE: [0] * 8, COPIES: [0, 0, 1, 0, 0, 0, 0, 0], MORE_GRAPHS: [1, 0, 2, 1, 1, 0, 1, 2]}
# more_graphs decodes one held-out rule with its graph in six runs: p = 1/32 alone, 1/16 after Holm's adjustment.
SAME_GRAPH_COUNTS = {BASELINE: [0] * 8, COPIES: [0] * 8, MORE_GRAPHS: [1, 1, 1, 1, 1, 1, 0, 0]}
# Training rules right under teacher forcing: in baseline both pairs are right and the rules with a graph of their
# own are not, so the share of the pair rules is above that of the unique ones in every baseline run. copies and
# more_graphs get one rule more right than baseline in every run.
TRAINING_RIGHT_BY_RULE = {
    BASELINE: [True, True, True, True, True, True, False, False, False, False],
    COPIES: [True, True, True, True, True, True, True, False, False, False],
    MORE_GRAPHS: [True, True, True, True, True, True, True, False, False, False],
}


def wrong_by_rule_of(total):
    """Wrong decisions of the held-out rules that add up to ``total``: 10 on each rule but the last."""
    return [10, 10, 10, total - 30]


def summaries_of(held_out_wrong_totals=None):
    held_out_wrong_totals = held_out_wrong_totals or HELD_OUT_WRONG_TOTALS
    return {
        (arm, seed): synthetic_summary(
            arm,
            seed,
            wrong_by_rule_of(held_out_wrong_totals[arm][seed]),
            HELD_OUT_RIGHT_COUNTS[arm][seed],
            TRAINING_RIGHT_BY_RULE[arm],
            SAME_GRAPH_COUNTS[arm][seed],
        )
        for arm in ARMS
        for seed in TRAINING_SEEDS
    }


def write_runs(directory, summaries):
    directory.mkdir(parents=True, exist_ok=True)
    for (arm, seed), summary in summaries.items():
        run_directory = directory / f"{arm}_seed{seed}"
        run_directory.mkdir()
        (run_directory / "summary.json").write_text(json.dumps(summary))
    return directory


def differences(measure, first_arm, second_arm, values=None):
    values = (
        values
        or {
            HELD_OUT_WRONG: HELD_OUT_WRONG_TOTALS,
            HELD_OUT_RIGHT: HELD_OUT_RIGHT_COUNTS,
            SAME_GRAPH: SAME_GRAPH_COUNTS,
            TRAINING_RIGHT: {arm: [sum(TRAINING_RIGHT_BY_RULE[arm])] * 8 for arm in ARMS},
        }[measure]
    )
    return [float(first - second) for first, second in zip(values[first_arm], values[second_arm])]


def test_each_contrast_takes_the_exact_tests_of_its_differences(tmp_path):
    comparison = compare.compare_runs(write_runs(tmp_path / "runs", summaries_of()))
    contrasts = {test["name"]: test for test in comparison["fixed_sequence"] + comparison["holm_family"]}
    expected_contrasts = {
        "H1": (HELD_OUT_WRONG, MORE_GRAPHS, COPIES),
        "H2": (HELD_OUT_WRONG, MORE_GRAPHS, BASELINE),
        "H3": (HELD_OUT_RIGHT, MORE_GRAPHS, COPIES),
        "Holm 1": (HELD_OUT_WRONG, COPIES, BASELINE),
        "Holm 2": (SAME_GRAPH, MORE_GRAPHS, COPIES),
        "Holm 3": (TRAINING_RIGHT, MORE_GRAPHS, COPIES),
        "Holm 4": (TRAINING_RIGHT, COPIES, BASELINE),
    }
    assert set(contrasts) == set(expected_contrasts)
    for name, (measure, first_arm, second_arm) in expected_contrasts.items():
        test = contrasts[name]
        assert (test["measure"], test["first_arm"], test["second_arm"]) == (measure, first_arm, second_arm)
        expected_differences = differences(measure, first_arm, second_arm)
        assert test["differences"] == expected_differences and test["training_seeds"] == TRAINING_SEEDS
        signed_rank = exact_signed_rank_test(expected_differences)
        estimate = hodges_lehmann_estimate(expected_differences)
        assert test["two_sided_p_value"] == signed_rank.two_sided_p_value
        assert (test["lower"], test["higher"], test["tied"]) == (
            signed_rank.negative_count,
            signed_rank.positive_count,
            signed_rank.zero_count,
        )
        assert test["hodges_lehmann_estimate"] == estimate.estimate
        assert test["achieved_confidence"] == estimate.achieved_confidence
        if estimate.interval_lower is not None:
            assert test["interval"] == [estimate.interval_lower, estimate.interval_upper]
        assert test["sign_test_two_sided_p_value"] == exact_sign_test(expected_differences).two_sided_p_value
    # H1: eight pairs with fewer wrong decisions in more_graphs
    assert contrasts["H1"]["two_sided_p_value"] == 2 / 2**8
    assert contrasts["H1"]["favoured_arm"] == MORE_GRAPHS


def test_the_fixed_sequence_makes_a_test_only_after_earlier_rejections_in_favour_of_more_graphs(tmp_path):
    comparison = compare.compare_runs(write_runs(tmp_path / "runs", summaries_of()))
    first, second, third = comparison["fixed_sequence"]
    assert first["made"] and first["decision"] == "rejects in favour of more_graphs"
    # more_graphs minus baseline: +2, -1, -3, +1, -2, -1, -4, +2 does not reject
    assert second["made"] and second["two_sided_p_value"] > 0.05 and second["decision"] == "does not reject"
    assert not third["made"] and third["decision"] == "not made"

    # H1 and H2 reject in favour of more_graphs: H3 is made
    totals = copy.deepcopy(HELD_OUT_WRONG_TOTALS)
    totals[BASELINE] = [total + 9 for total in totals[MORE_GRAPHS]]
    comparison = compare.compare_runs(write_runs(tmp_path / "all_made", summaries_of(totals)))
    decisions = [test["decision"] for test in comparison["fixed_sequence"]]
    assert decisions[:2] == ["rejects in favour of more_graphs"] * 2 and comparison["fixed_sequence"][2]["made"]
    # more_graphs is right on 1 to 2 held-out rules more than copies in 6 pairs and tied in 2
    assert decisions[2] == "rejects in favour of more_graphs"

    # H1 rejects in favour of copies: nothing more is made
    totals = copy.deepcopy(HELD_OUT_WRONG_TOTALS)
    totals[MORE_GRAPHS] = [total + 5 for total in totals[COPIES]]
    comparison = compare.compare_runs(write_runs(tmp_path / "copies_better", summaries_of(totals)))
    first, second, third = comparison["fixed_sequence"]
    assert first["decision"] == "rejects in favour of copies" and first["favoured_arm"] == COPIES
    assert [second["decision"], third["decision"]] == ["not made", "not made"]


def test_holm_adjusts_the_four_tests_of_its_family_together(tmp_path):
    comparison = compare.compare_runs(write_runs(tmp_path / "runs", summaries_of()))
    tests = comparison["holm_family"]
    adjusted = holm_adjusted_p_values([test["two_sided_p_value"] for test in tests])
    assert [test["holm_adjusted_p_value"] for test in tests] == adjusted
    for test, adjusted_p_value in zip(tests, adjusted):
        favours = test["favoured_arm"]
        expected = f"rejects in favour of {favours}" if adjusted_p_value <= 0.05 else "does not reject"
        assert test["decision"] == expected
    # copies has 2 to 10 more wrong decisions than baseline in every pair: p = 1/128, adjusted 1/32
    assert tests[0]["two_sided_p_value"] == 2 / 2**8 and tests[0]["holm_adjusted_p_value"] == 4 * 2 / 2**8
    assert tests[0]["decision"] == "rejects in favour of baseline"
    # p = 1/32 would reject alone; Holm's adjustment doubles it
    assert tests[1]["two_sided_p_value"] == 1 / 32 and tests[1]["holm_adjusted_p_value"] == 1 / 16
    assert tests[1]["decision"] == "does not reject"
    # copies has one training rule more right than baseline in every pair
    assert tests[3]["decision"] == "rejects in favour of copies"
    # every pair tied on the training rules: p = 1 and no favoured arm
    assert tests[2]["tied"] == 8 and tests[2]["favoured_arm"] is None and tests[2]["decision"] == "does not reject"


def test_the_explanation_checks_take_the_medians_and_the_classes_of_the_training_rules(tmp_path):
    comparison = compare.compare_runs(write_runs(tmp_path / "runs", summaries_of()))
    recall = comparison["recall_account"]
    assert recall["medians_of_held_out_rules_right"] == {BASELINE: 0, COPIES: 0}
    assert recall["contradicts_the_recall_account"] is False
    seed_status = comparison["seed_status_in_baseline"]
    assert (seed_status["pair_rules"], seed_status["pair_graphs"], seed_status["unique_rules"]) == (4, 2, 4)
    assert seed_status["rules_of_graphs_of_three_or_more_rules"] == 0
    assert seed_status["share_right_by_run"] == {"pair": [1.0] * 8, "unique": [0.0] * 8}
    assert seed_status["sign_test"]["higher"] == 8
    assert seed_status["sign_test"]["two_sided_p_value"] == exact_sign_test([1.0] * 8).two_sided_p_value

    # a third rule with the graph of a pair takes the pair out of both classes
    summaries = summaries_of()
    for summary in summaries.values():
        summary["rules"]["train_rule_graph_sha256"][9] = "pair 2"
    seed_status = compare.compare_runs(write_runs(tmp_path / "triple", summaries))["seed_status_in_baseline"]
    assert (seed_status["pair_rules"], seed_status["pair_graphs"], seed_status["unique_rules"]) == (2, 1, 3)
    assert seed_status["rules_of_graphs_of_three_or_more_rules"] == 3
    assert seed_status["share_right_by_run"] == {"pair": [1.0] * 8, "unique": [0.0] * 8}

    summaries = summaries_of()
    for seed in range(5):
        summaries[(COPIES, seed)]["teacher_forced_decisions"]["test"]["rules_with_every_structure_decision_right"] = 1
    comparison = compare.compare_runs(write_runs(tmp_path / "recall_contradicted", summaries))
    assert comparison["recall_account"]["medians_of_held_out_rules_right"][COPIES] == 1
    assert comparison["recall_account"]["contradicts_the_recall_account"] is True


def test_the_descriptive_part_holds_the_measures_the_rules_and_the_distances(tmp_path):
    comparison = compare.compare_runs(write_runs(tmp_path / "runs", summaries_of()))
    rows = {row["measure"]: row for row in comparison["descriptive"]}
    assert rows[HELD_OUT_WRONG][MORE_GRAPHS] == {"median": 41.0, "smallest": 40, "largest": 42, "runs": 8}
    assert rows[compare.TRAINING_SECONDS][COPIES]["median"] == 113.5
    assert rows[compare.HELD_OUT_DECODED_AS_A_TRAINING_GRAPH][BASELINE]["median"] == 1
    per_rule = comparison["per_rule"]["teacher_forced_decisions.test.every_structure_decision_right_by_rule"]
    assert per_rule["runs_right_by_rule"][MORE_GRAPHS] == [6, 2, 0, 0]
    assert per_rule["rules_right_in_one_run_or_more"] == {BASELINE: 0, COPIES: 1, MORE_GRAPHS: 2}
    distances = comparison["held_out_distances"]
    assert distances["distance_to_the_nearest_unscored_training_graph"] == UNSCORED_DISTANCES
    # only the last held-out rule changes its wrong decisions; it has no unscored graph at distance 1
    h1_differences = differences(HELD_OUT_WRONG, MORE_GRAPHS, COPIES)
    assert distances["primary_difference_by_rule"] == [0, 0, 0, sum(h1_differences)]
    by_distance = distances["primary_by_distance"]
    assert by_distance["an unscored training graph at distance 1"]["rule_keys"] == [10_100, 10_102]
    assert by_distance["an unscored training graph at distance 1"]["summed_difference"] == 0
    assert by_distance["no unscored training graph at distance 1"]["summed_difference"] == sum(h1_differences)
    # rule 10_100 is right in 6 more_graphs runs and in 1 copies run; rule 10_101 in 2 and none
    assert by_distance["an unscored training graph at distance 1"]["rule_runs_right"] == {MORE_GRAPHS: 6, COPIES: 1}
    assert by_distance["no unscored training graph at distance 1"]["rule_runs_right"] == {MORE_GRAPHS: 2, COPIES: 0}


def _changed(path, value):
    def change(summaries):
        for summary in summaries:
            node = summary
            *keys, last_key = path.split(".")
            for key in keys:
                node = node[key]
            node[last_key] = value(node[last_key]) if callable(value) else value

    return change


@pytest.mark.parametrize(
    "run, change, message",
    [
        ((MORE_GRAPHS, 2), _changed("rules.test_rule_keys", [10_100, 10_101, 10_103, 10_102]), "rules.test_rule_keys"),
        ((BASELINE, 0), _changed("rules.train_rule_keys", list(range(1, 11))), "rules.train_rule_keys"),
        (
            (MORE_GRAPHS, 5),
            _changed("rules.unscored_training_rule_keys", [700_000, 700_004, 700_006]),
            "rules.unscored_training_rule_keys within the arm more_graphs",
        ),
        (
            (MORE_GRAPHS, 1),
            _changed("rules.unscored_training_rule_graph_sha256", ["new 1", "held out 2", "new 3"]),
            "rules.unscored_training_rule_graph_sha256 within the arm more_graphs",
        ),
        ((COPIES, 3), _changed("arguments.unscored_training_rules", 3), "are not those of the arm copies"),
        ((COPIES, 3), _changed("arguments.unscored_copies_per_training_rule", 3), "within the arm copies"),
        ((MORE_GRAPHS, 0), _changed("seeds.random_seed", 4), "seeds.random_seed differs from arguments.random_seed"),
        ((COPIES, 2), _changed("arguments.epochs", None), "arguments.epochs is not a whole number"),
        ((BASELINE, 4), _changed("run_start.git_diff_sha256", "abc"), "uncommitted changes"),
        ((BASELINE, 4), _changed("run_start.git_commit", "fedcba"), "their commit"),
        ((BASELINE, 4), _changed("run_start.git_commit", None), "the commit of the run is unknown"),
        ((COPIES, 6), _changed("arguments.learning_rate", 0.001), "the argument learning_rate"),
        ((COPIES, 6), _changed("seeds.decoder_seed", 7), "seeds.decoder_seed at training seed 6"),
        ((COPIES, 6), _changed("seeds.training_seed", 5), "the directory name says 6"),
        ((BASELINE, 7), _changed("arguments.split_by_graph", False), "--split-by-graph"),
        ((BASELINE, 7), _changed("optimizer_steps", 8), "optimizer_steps is 8"),
        ((COPIES, 7), _changed("training_items.unscored", 10), "training_items.unscored is 10"),
        ((MORE_GRAPHS, 4), _changed("training_items.scored", 9), "training_items.scored is 9"),
        (
            (BASELINE, 3),
            _changed("seeds.seed_of_the_training_run", 5),
            "seeds.seed_of_the_training_run at training seed 3",
        ),
        (
            (BASELINE, 1),
            _changed("training_items.graphs_in_the_fitness_loss_of_the_last_epoch", 12),
            "graphs_in_the_fitness_loss_of_the_last_epoch is 12",
        ),
        ((BASELINE, 1), _changed(HELD_OUT_WRONG, float("nan")), "not a finite number"),
        (
            (BASELINE, 1),
            _changed("teacher_forced_decisions.test.every_structure_decision_right_by_rule", [True]),
            "does not hold one outcome per rule",
        ),
    ],
)
def test_runs_that_cannot_be_compared_are_refused(tmp_path, run, change, message):
    summaries = summaries_of()
    change([summaries[run]])
    with pytest.raises(compare.RunsRefused, match=message.replace("(", r"\(").replace(")", r"\)")):
        compare.compare_runs(write_runs(tmp_path / "runs", summaries))


@pytest.mark.parametrize(
    "arms, change, message",
    [
        (
            ARMS,
            _changed("teacher_forced_decisions.test.rule_keys", lambda keys: keys[::-1]),
            "teacher forcing did not measure the held-out rules in the order of rules",
        ),
        (
            ARMS,
            _changed("teacher_forced_decisions.train.rule_keys", lambda keys: keys[::-1]),
            "teacher forcing did not measure the training rules in the order of rules",
        ),
        (
            (MORE_GRAPHS,),
            _changed("rules.unscored_training_rule_keys", lambda keys: keys[:-1]),
            "lists another number of unscored training rules than it asked for",
        ),
    ],
)
def test_runs_that_share_a_fault_are_refused(tmp_path, arms, change, message):
    """Faults that the checks of one value across the runs cannot see, as every run (of an arm) has them."""
    summaries = summaries_of()
    change([summaries[(arm, seed)] for arm in arms for seed in TRAINING_SEEDS])
    with pytest.raises(compare.RunsRefused, match=message):
        compare.compare_runs(write_runs(tmp_path / "runs", summaries))


def test_a_held_out_graph_among_the_training_graphs_is_refused(tmp_path):
    for kind, path, graphs in (
        ("scored", "rules.train_rule_graph_sha256", ["held out 3"] + TRAINING_GRAPHS[1:]),
        ("unscored", "rules.unscored_training_rule_graph_sha256", ["new 1", "held out 2", "new 3"]),
    ):
        summaries = summaries_of()
        arms = ARMS if kind == "scored" else (MORE_GRAPHS,)
        _changed(path, graphs)([summaries[(arm, seed)] for arm in arms for seed in TRAINING_SEEDS])
        with pytest.raises(compare.RunsRefused, match=f"held-out graphs are also {kind} training graphs"):
            compare.compare_runs(write_runs(tmp_path / kind, summaries))


def test_a_missing_run_leaves_its_training_seed_out_of_the_contrasts_of_its_arm_only(tmp_path):
    summaries = summaries_of()
    del summaries[(MORE_GRAPHS, 3)]
    run_directory = write_runs(tmp_path / "runs", summaries)
    (run_directory / "more_graphs_seed3").mkdir()  # a run that stopped before its summary
    comparison = compare.compare_runs(run_directory)
    assert comparison["runs_without_a_summary"] == ["more_graphs_seed3"]
    contrasts = {test["name"]: test for test in comparison["fixed_sequence"] + comparison["holm_family"]}
    for name in ("H1", "H2", "H3", "Holm 2", "Holm 3"):
        assert contrasts[name]["training_seeds"] == [0, 1, 2, 4, 5, 6, 7]
        assert contrasts[name]["left_out_training_seeds"] == [
            {"training_seed": 3, "reason": "more_graphs_seed3 has no summary.json"}
        ]
    for name in ("Holm 1", "Holm 4"):
        assert contrasts[name]["training_seeds"] == TRAINING_SEEDS and not contrasts[name]["left_out_training_seeds"]
    expected = [
        difference for seed, difference in enumerate(differences(HELD_OUT_WRONG, MORE_GRAPHS, COPIES)) if seed != 3
    ]
    assert contrasts["H1"]["differences"] == expected
    assert "Left out: H1: training seed 3 (more_graphs_seed3 has no summary.json)" in compare.render_tables(
        comparison, run_directory
    )


def test_the_tables_name_the_tests_and_check_against_a_committed_record(tmp_path, capsys):
    run_directory = write_runs(tmp_path / "runs", summaries_of())
    comparison = compare.main([str(run_directory), "--tables"])
    tables = capsys.readouterr().out.rstrip("\n")
    assert tables == compare.render_tables(comparison, run_directory)
    assert tables.startswith(compare.tables_begin_marker(run_directory)) and tables.endswith(compare.TABLES_END_MARKER)
    assert "| H1 | more_graphs minus copies |" in tables
    assert "| 0.0078125 | rejects in favour of more_graphs |" in tables
    assert "consistent with the recall account" in tables
    record = tmp_path / "README.md"
    record.write_text("# Record\n\nText before.\n\n" + tables + "\n\nText after.\n")
    compare.main([str(run_directory), "--check", str(record)])
    assert "are those of the runs" in capsys.readouterr().out
    record.write_text(record.read_text().replace("| 0.0078125 | rejects", "| 0.0078 | rejects", 1))
    with pytest.raises(SystemExit) as exit_information:
        compare.main([str(run_directory), "--check", str(record)])
    assert exit_information.value.code == 1
    assert "-| H1 |" in capsys.readouterr().err
    record.write_text("# Record without tables\n")
    with pytest.raises(SystemExit) as exit_information:
        compare.main([str(run_directory), "--check", str(record)])
    assert exit_information.value.code == 1 and "holds no block" in capsys.readouterr().err


def test_main_writes_the_comparison_and_refuses_runs_with_exit_status_2(tmp_path, capsys):
    run_directory = write_runs(tmp_path / "runs", summaries_of())
    output = tmp_path / "out" / "comparison.json"
    comparison = compare.main([str(run_directory), "--output", str(output)])
    assert json.loads(output.read_text()) == json.loads(json.dumps(comparison))
    assert comparison["format"] == compare.COMPARISON_FORMAT
    assert capsys.readouterr().out.startswith("# Paired comparison of the arms of the more-graphs study")
    summaries = summaries_of()
    summaries[(BASELINE, 0)]["rules"]["split"] = "random"
    with pytest.raises(SystemExit) as exit_information:
        compare.main([str(write_runs(tmp_path / "refused", summaries))])
    assert exit_information.value.code == 2 and "--split-by-graph" in capsys.readouterr().err


def test_the_script_answers_help():
    completed = subprocess.run(
        [sys.executable, str(REPOSITORY_ROOT / "scripts" / "compare_arms.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--check RECORD" in completed.stdout and "more_graphs" in completed.stdout
