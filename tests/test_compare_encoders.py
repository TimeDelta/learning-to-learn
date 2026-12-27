"""Tests of scripts/compare_encoders.py: the tests of the plan and the descriptive table on synthetic runs, which
runs are refused, the pairs that are left out when runs are missing, the format of numbers, the help text, the
committed runs and the README text that cites them.

A synthetic run is the smallest summary that the script reads (``smallest_summary``), written to a directory
``<encoder>_seed<k>``. Its results are known: the tests compare them with direct calls of the functions of
update_rule_statistics on the differences that the runs were given.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import statistics
from decimal import Decimal

import pytest
from conftest import REPOSITORY_ROOT, load_script

from update_rule_statistics import exact_signed_rank_test, hodges_lehmann_estimate, holm_adjusted_p_values

compare = load_script("compare_encoders")

ATTENTION, ASYNCHRONOUS = "attention", "asynchronous"
COMMIT = "98ed5a2d351f29748cfff33b2e5e83faa34f89cc"
TRAINING_RULE_KEYS = [10_000, 10_001, 10_002, 10_003]
HELD_OUT_RULE_KEYS = [10_004, 10_005]
TRAINING_SEEDS = list(range(6))
PRIMARY = "teacher_forced_decisions.train.rules_with_every_structure_decision_right"
HELD_OUT_TEACHER_FORCED = "teacher_forced_decisions.test.rules_with_every_structure_decision_right"
TRAINING_SAME_STRUCTURE = "reconstruction.train.same_structure_ignoring_constants"
HELD_OUT_SAME_STRUCTURE = "reconstruction.test.same_structure_ignoring_constants"
ATTRIBUTE_VALUES_CLOSE = "teacher_forced_decisions.train.attribute_value_close"
SECONDARY = [HELD_OUT_TEACHER_FORCED, TRAINING_SAME_STRUCTURE, HELD_OUT_SAME_STRUCTURE, ATTRIBUTE_VALUES_CLOSE]
# The rows of the descriptive table in the order that the brief of the comparison sets.
DESCRIPTIVE_ROW_KEYS = [
    PRIMARY,
    HELD_OUT_TEACHER_FORCED,
    "reconstruction.train.readable_as_update_rule",
    TRAINING_SAME_STRUCTURE,
    HELD_OUT_SAME_STRUCTURE,
    "teacher_forced_decisions.train.node_type_accuracy",
    "teacher_forced_decisions.train.edge_recall",
    ATTRIBUTE_VALUES_CLOSE,
    "prediction.latent_fitness_head.test_rules.spearman",
    "prediction.ridge_on_six_graph_features.test_rules.spearman",
    "decoded_proposals.valid_optimizers",
    "decoded_proposals.distinct_new_valid_structures",
    "decoded_proposals.better_than_best_parent",
    "one_mutation_children.valid_optimizers",
    "one_mutation_children.distinct_new_valid_structures",
    "one_mutation_children.better_than_best_parent",
    "seconds.training_the_vae",
]
VALID_RULES_FITNESS_HEAD = "prediction.latent_fitness_head.valid_test_rules.spearman"
INTERVAL_WIDTH = "prediction.latent_fitness_head.test_rules.interval_95 width"
VALID_RULES_RIDGE = "prediction.ridge_on_six_graph_features.valid_test_rules.spearman"
RIDGE_OVER_RANDOM_SPLITS = "prediction.ridge_on_six_graph_features.test_rules_over_random_splits.mean"
TEACHER_FORCED_TRAINING_OUTCOME = "teacher_forced_decisions.train.every_structure_decision_right_by_rule"
# The value of every run at the five endpoints, by encoder and in the order of TRAINING_SEEDS. The differences
# (asynchronous minus attention) of the primary endpoint are [1, 3, 0, 3, -1, 2]: a tie and a negative one.
ENDPOINT_VALUES = {
    PRIMARY: {ATTENTION: [3, 1, 2, 0, 2, 1], ASYNCHRONOUS: [4, 4, 2, 3, 1, 3]},
    HELD_OUT_TEACHER_FORCED: {ATTENTION: [1, 0, 1, 0, 1, 0], ASYNCHRONOUS: [1, 1, 0, 0, 2, 0]},
    TRAINING_SAME_STRUCTURE: {ATTENTION: [1, 1, 1, 1, 1, 1], ASYNCHRONOUS: [2, 3, 4, 2, 3, 4]},
    HELD_OUT_SAME_STRUCTURE: {ATTENTION: [0, 0, 0, 0, 0, 0], ASYNCHRONOUS: [0, 1, 0, 0, 0, 0]},
    ATTRIBUTE_VALUES_CLOSE: {
        ATTENTION: [0.5, 0.6, 0.55, 0.7, 0.65, 0.5],
        ASYNCHRONOUS: [0.45, 0.62, 0.5, 0.66, 0.6, 0.52],
    },
}
# Valid optimizers among the decoded proposals of every run; the medians are 143.5 and 116.5.
DECODED_VALID_OPTIMIZERS = {ATTENTION: [89, 140, 143, 144, 200, 223], ASYNCHRONOUS: [47, 110, 116, 117, 140, 143]}
# Seeds of the training rules right under teacher forcing, by encoder and rule (TRAINING_RULE_KEYS order). With
# attention, rule 10_001 is right at every seed but the last, so "at every seed" and "at all seeds but one" differ.
SEEDS_RIGHT_BY_TRAINING_RULE = {
    ATTENTION: [TRAINING_SEEDS, [0, 1, 2, 3, 4], [0, 1, 2], []],
    ASYNCHRONOUS: [TRAINING_SEEDS, TRAINING_SEEDS, [0], []],
}
# The 95% bootstrap interval of the fitness head's correlation on the held-out rules, by encoder and seed: the first
# two intervals of attention and the third of the asynchronous encoder exclude 0, and the fifth run of the
# asynchronous encoder has none. The bounds are multiples of 1/16, so the widths are exact.
FITNESS_HEAD_INTERVALS = {
    ATTENTION: [[0.125, 0.875], [0.25, 0.625], [-0.5, 0.75], [-0.5, 0.75], [-0.5, 0.75], [-0.5, 0.75]],
    ASYNCHRONOUS: [[-0.5, 0.75], [-0.5, 0.75], [-0.875, -0.0625], [-0.5, 0.75], None, [-0.5, 0.75]],
}
# The fitness head's correlation on the valid held-out rules: undefined (None) in every run of attention.
VALID_RULE_CORRELATIONS = {ATTENTION: [None] * 6, ASYNCHRONOUS: [0.4, 0.42, 0.44, 0.46, 0.48, 0.5]}
# Ridge regression does not depend on the run: one value per measurement, each different from the others.
RIDGE_ON_THE_HELD_OUT_RULES, RIDGE_ON_THE_VALID_HELD_OUT_RULES, RIDGE_OVER_THE_RANDOM_SPLITS = 0.1, 0.3, 0.2


# --------------------------------------------------------------------------------------------------
# Synthetic runs
# --------------------------------------------------------------------------------------------------
def smallest_summary(encoder: str, training_seed: int) -> dict:
    """The entries of a summary of scripts/evaluate_latent_guidance.py that compare_encoders.py reads."""
    seed_index = TRAINING_SEEDS.index(training_seed)

    def proposal_source(proposed: int, valid_optimizers: int) -> dict:
        return {
            "proposed": proposed,
            "valid_optimizers": valid_optimizers,
            "distinct_new_valid_structures": 1,
            "better_than_best_parent": 0,
        }

    proposal = {source: proposal_source(80, 0) for source in compare.DECODED_PROPOSAL_SOURCES}
    proposal["decoded_from_parent_latents"]["valid_optimizers"] = DECODED_VALID_OPTIMIZERS[encoder][seed_index]
    proposal[compare.MUTATION_SOURCE] = proposal_source(100, 60)
    summary = {
        "arguments": {
            "message_passing": encoder,
            "training_seed": training_seed,
            "random_seed": 0,
            "epochs": 100,
            "output_dir": f"{encoder}_seed{training_seed}",
        },
        "run_start": {"git_commit": COMMIT, "git_diff_sha256": None},
        "seeds": {
            "random_seed": 0,
            "training_seed": training_seed,
            "decoder_seed": 1_000 + training_seed,
            "seed_of_the_training_run": 2_000 + training_seed,
        },
        "encoder": {"message_passing": encoder},
        "teacher_forced_decisions": {
            "train": {
                "rules": len(TRAINING_RULE_KEYS),
                "node_type_accuracy": 0.9,
                "edge_recall": 0.95,
                "rule_keys": list(TRAINING_RULE_KEYS),
                "every_structure_decision_right_by_rule": [
                    training_seed in seeds for seeds in SEEDS_RIGHT_BY_TRAINING_RULE[encoder]
                ],
            },
            "test": {
                "rules": len(HELD_OUT_RULE_KEYS),
                "rule_keys": list(HELD_OUT_RULE_KEYS),
                "every_structure_decision_right_by_rule": [False, False],
            },
        },
        "reconstruction": {
            "train": {
                "rules": len(TRAINING_RULE_KEYS),
                "readable_as_update_rule": len(TRAINING_RULE_KEYS),
                "rule_keys": list(TRAINING_RULE_KEYS),
                "same_structure_by_rule": [False] * len(TRAINING_RULE_KEYS),
            },
            "test": {
                "rules": len(HELD_OUT_RULE_KEYS),
                "rule_keys": list(HELD_OUT_RULE_KEYS),
                "same_structure_by_rule": [False, False],
            },
        },
        "prediction": {
            "latent_fitness_head": {
                "test_rules": {
                    "rules": 2,
                    "spearman": 0.25 + 0.01 * seed_index,
                    "interval_95": FITNESS_HEAD_INTERVALS[encoder][seed_index],
                },
                "valid_test_rules": {"rules": 1, "spearman": VALID_RULE_CORRELATIONS[encoder][seed_index]},
            },
            "ridge_on_six_graph_features": {
                "test_rules": {"rules": 2, "spearman": RIDGE_ON_THE_HELD_OUT_RULES},
                "valid_test_rules": {"rules": 1, "spearman": RIDGE_ON_THE_VALID_HELD_OUT_RULES},
                "test_rules_over_random_splits": {"splits": 3, "mean": RIDGE_OVER_THE_RANDOM_SPLITS},
            },
        },
        "proposal": proposal,
        "seconds": {"training_the_vae": 700.4 + seed_index},
    }
    for dotted_path, values in ENDPOINT_VALUES.items():
        set_entry(summary, dotted_path, values[encoder][seed_index])
    return summary


def set_entry(summary: dict, dotted_path: str, value) -> None:
    *parent_keys, last_key = dotted_path.split(".")
    node = summary
    for key in parent_keys:
        node = node[key]
    node[last_key] = value


def delete_entry(summary: dict, dotted_path: str) -> None:
    *parent_keys, last_key = dotted_path.split(".")
    node = summary
    for key in parent_keys:
        node = node[key]
    del node[last_key]


def smallest_runs() -> dict:
    return {
        (encoder, training_seed): smallest_summary(encoder, training_seed)
        for encoder in (ATTENTION, ASYNCHRONOUS)
        for training_seed in TRAINING_SEEDS
    }


def write_runs(directory, summaries: dict):
    """Write every summary to ``directory/<encoder>_seed<k>/summary.json``; return ``directory``."""
    for (encoder, training_seed), summary in summaries.items():
        run_directory = directory / f"{encoder}_seed{training_seed}"
        run_directory.mkdir(parents=True)
        (run_directory / "summary.json").write_text(json.dumps(summary, indent=2))
    return directory


def refusal_message(run_directory, capsys) -> str:
    """The message with which the command line refuses the runs in ``run_directory``."""
    with pytest.raises(SystemExit) as exit_information:
        compare.main([str(run_directory)])
    assert exit_information.value.code == 2
    return capsys.readouterr().err


def differences(dotted_path: str, training_seeds=TRAINING_SEEDS) -> list:
    values = ENDPOINT_VALUES[dotted_path]
    return [
        float(values[ASYNCHRONOUS][TRAINING_SEEDS.index(seed)]) - float(values[ATTENTION][TRAINING_SEEDS.index(seed)])
        for seed in training_seeds
    ]


def seeds_right_by_rule(training_seeds) -> dict:
    """For each encoder and training rule, at how many of ``training_seeds`` the encoder got the rule right."""
    return {
        encoder: [len(set(seeds) & set(training_seeds)) for seeds in SEEDS_RIGHT_BY_TRAINING_RULE[encoder]]
        for encoder in (ATTENTION, ASYNCHRONOUS)
    }


def assert_test_matches_the_statistics_module(test: dict, expected_differences: list) -> None:
    signed_rank_test = exact_signed_rank_test(expected_differences)
    estimate = hodges_lehmann_estimate(expected_differences)
    assert test["differences"] == pytest.approx(expected_differences)
    assert (test["higher"], test["lower"], test["tied"]) == (
        signed_rank_test.positive_count,
        signed_rank_test.negative_count,
        signed_rank_test.zero_count,
    )
    assert test["two_sided_p_value"] == signed_rank_test.two_sided_p_value
    assert test["hodges_lehmann_estimate"] == estimate.estimate
    # Too few differences give no interval at the requested confidence; the comparison then holds None.
    has_interval = estimate.interval_lower is not None
    assert test["interval"] == ([estimate.interval_lower, estimate.interval_upper] if has_interval else None)
    assert test["achieved_confidence"] == estimate.achieved_confidence


# --------------------------------------------------------------------------------------------------
# Results on synthetic runs
# --------------------------------------------------------------------------------------------------
def test_the_tests_of_the_plan_equal_direct_calls_of_the_statistics_functions(tmp_path):
    comparison = compare.compare_runs(write_runs(tmp_path, smallest_runs()))
    assert comparison["paired_training_seeds"] == TRAINING_SEEDS
    assert comparison["left_out_training_seeds"] == []
    assert comparison["primary"]["endpoint"] == PRIMARY
    assert_test_matches_the_statistics_module(comparison["primary"], differences(PRIMARY))
    assert (comparison["primary"]["higher"], comparison["primary"]["lower"], comparison["primary"]["tied"]) == (4, 1, 1)
    assert [test["endpoint"] for test in comparison["secondary"]] == SECONDARY
    for test in comparison["secondary"]:
        assert_test_matches_the_statistics_module(test, differences(test["endpoint"]))
    expected_adjusted = holm_adjusted_p_values(
        [exact_signed_rank_test(differences(endpoint)).two_sided_p_value for endpoint in SECONDARY]
    )
    assert [test["holm_adjusted_p_value"] for test in comparison["secondary"]] == expected_adjusted
    assert "holm_adjusted_p_value" not in comparison["primary"]


def test_the_totals_of_the_counts_come_from_the_summaries(tmp_path):
    summaries = smallest_runs()
    summaries[(ASYNCHRONOUS, 2)]["proposal"]["decoded_from_samples_around_the_training_latents"]["proposed"] = 81
    comparison = compare.compare_runs(write_runs(tmp_path, summaries))
    labels = {row["key"]: compare.label_text(row) for row in comparison["descriptive"]}
    assert labels[PRIMARY] == "training rules with every structure decision right under teacher forcing (of 4)"
    assert labels[HELD_OUT_TEACHER_FORCED].endswith("(of 2)")
    assert labels["decoded_proposals.valid_optimizers"] == "valid optimizers among the 320 to 321 decoded proposals"
    assert labels["one_mutation_children.valid_optimizers"] == "valid optimizers among the 100 one-mutation children"
    assert labels["prediction.latent_fitness_head.test_rules.spearman"].endswith("the 2 held-out rules")
    assert compare.label_text(comparison["primary"]).endswith("(of 4)")


def test_the_descriptive_table_holds_the_median_the_smallest_and_the_largest_value_of_each_encoder(tmp_path):
    comparison = compare.compare_runs(write_runs(tmp_path, smallest_runs()))
    rows = {row["key"]: row for row in comparison["descriptive"]}
    assert [row["key"] for row in comparison["descriptive"]] == DESCRIPTIVE_ROW_KEYS
    valid_optimizers = rows["decoded_proposals.valid_optimizers"]
    for encoder in (ATTENTION, ASYNCHRONOUS):
        assert valid_optimizers[encoder] == {
            "median": statistics.median(DECODED_VALID_OPTIMIZERS[encoder]),
            "smallest": min(DECODED_VALID_OPTIMIZERS[encoder]),
            "largest": max(DECODED_VALID_OPTIMIZERS[encoder]),
            "runs": len(TRAINING_SEEDS),
        }
    assert valid_optimizers["pairs"] == {"higher": 0, "lower": 6, "tied": 0, "pairs": 6}
    assert rows[PRIMARY][ATTENTION]["median"] == statistics.median(ENDPOINT_VALUES[PRIMARY][ATTENTION])
    assert rows[PRIMARY]["pairs"] == {"higher": 4, "lower": 1, "tied": 1, "pairs": 6}


def test_the_further_rows_describe_the_valid_rules_the_interval_widths_and_the_ridge_regression(tmp_path):
    comparison = compare.compare_runs(write_runs(tmp_path, smallest_runs()))
    rows = {row["key"]: row for row in comparison["further_descriptive"]}
    assert list(rows) == [VALID_RULES_FITNESS_HEAD, INTERVAL_WIDTH, VALID_RULES_RIDGE, RIDGE_OVER_RANDOM_SPLITS]
    # A correlation that a run does not define (None) is left out of the median and counted.
    assert rows[VALID_RULES_FITNESS_HEAD][ATTENTION] == {"median": None, "smallest": None, "largest": None, "runs": 0}
    valid_rule_correlations = VALID_RULE_CORRELATIONS[ASYNCHRONOUS]
    assert rows[VALID_RULES_FITNESS_HEAD][ASYNCHRONOUS] == {
        "median": statistics.median(valid_rule_correlations),
        "smallest": min(valid_rule_correlations),
        "largest": max(valid_rule_correlations),
        "runs": 6,
    }
    # The width is the upper minus the lower bound; a run without an interval has no width.
    assert rows[INTERVAL_WIDTH][ATTENTION] == {"median": 1.25, "smallest": 0.375, "largest": 1.25, "runs": 6}
    assert rows[INTERVAL_WIDTH][ASYNCHRONOUS] == {"median": 1.25, "smallest": 0.8125, "largest": 1.25, "runs": 5}
    for key, value in ((VALID_RULES_RIDGE, RIDGE_ON_THE_VALID_HELD_OUT_RULES), (RIDGE_OVER_RANDOM_SPLITS, 0.2)):
        for encoder in (ATTENTION, ASYNCHRONOUS):
            assert rows[key][encoder] == {"median": value, "smallest": value, "largest": value, "runs": 6}
    assert comparison["fitness_head_intervals_including_zero"] == {
        ATTENTION: {"including_zero": 4, "runs_with_an_interval": 6},
        ASYNCHRONOUS: {"including_zero": 4, "runs_with_an_interval": 5},
    }


def test_the_readme_table_prints_medians_of_counts_exactly_and_rates_to_two_decimals(tmp_path):
    run_directory = write_runs(tmp_path, smallest_runs())
    table = compare.render_readme_table(compare.compare_runs(run_directory), run_directory)
    assert table.startswith(compare.readme_table_begin_marker(run_directory) + "\n") and table.endswith(
        compare.README_TABLE_END_MARKER
    )
    assert "| valid optimizers among the 320 decoded proposals | 143.5 [89, 223] | 116.5 [47, 143] |" in table
    assert "| edge recall under teacher forcing, training rules | 0.95 [0.95, 0.95] | 0.95 [0.95, 0.95] |" in table
    assert "| seconds training the VAE | 703 [700, 705] | 703 [700, 705] |" in table
    primary_row = next(line for line in table.splitlines() if line.startswith("| primary: "))
    primary_p_value = exact_signed_rank_test(differences(PRIMARY)).two_sided_p_value
    primary_estimate = hodges_lehmann_estimate(differences(PRIMARY))
    # The differences [1, 3, 0, 3, -1, 2] give p = 6/32 and the estimate 1.5 with the interval from -1 to 3, at a
    # confidence level of 31/32 for 6 differences.
    assert (primary_p_value, primary_estimate.achieved_confidence) == (0.1875, 0.96875)
    assert (primary_estimate.estimate, primary_estimate.interval_lower, primary_estimate.interval_upper) == (1.5, -1, 3)
    assert primary_row.endswith("| 4 | 1 | 1 | 0.1875 | – | +1.5 [-1, +3] |")
    attribute_values_row = next(line for line in table.splitlines() if line.startswith("| share of attribute values"))
    attribute_values_test = exact_signed_rank_test(differences(ATTRIBUTE_VALUES_CLOSE))
    attribute_values_estimate = hodges_lehmann_estimate(differences(ATTRIBUTE_VALUES_CLOSE))
    # p = 5/32; the second smallest of the four secondary p-values, so Holm multiplies it by 3: 15/32.
    assert attribute_values_test.two_sided_p_value == 0.15625
    assert holm_adjusted_p_values(
        [exact_signed_rank_test(differences(endpoint)).two_sided_p_value for endpoint in SECONDARY]
    )[-1] == pytest.approx(0.46875)
    assert (
        attribute_values_estimate.estimate,
        attribute_values_estimate.interval_lower,
        attribute_values_estimate.interval_upper,
    ) == pytest.approx((-0.015, -0.05, 0.02))
    assert attribute_values_row.endswith("| 2 | 4 | 0 | 0.15625 | 0.46875 | -0.015 [-0.050, +0.020] |")
    assert (
        "The plan names the estimate and its interval for the primary endpoint only; the intervals of the secondary"
        " endpoints are not adjusted for multiplicity.\n" in table
    )
    assert (
        "\nThe estimate is the Hodges–Lehmann estimate of the difference; if the differences are independent draws"
        " from a distribution that is symmetric about its centre, its interval has a confidence level of 0.96875"
        " with 6 pairs when that distribution is continuous and of at least 0.96875 when it is not, as for"
        " differences of counts.\n" in table
    )


def test_per_rule_counts_count_the_seeds_at_which_each_encoder_got_a_rule_right(tmp_path):
    comparison = compare.compare_runs(write_runs(tmp_path, smallest_runs()))
    counts = comparison["per_rule"][TEACHER_FORCED_TRAINING_OUTCOME]
    assert counts["seeds_right_by_rule"] == seeds_right_by_rule(TRAINING_SEEDS)
    assert counts["seeds_right_by_rule"] == {ATTENTION: [6, 5, 3, 0], ASYNCHRONOUS: [6, 6, 1, 0]}
    assert counts["seeds"] == 6
    assert counts["rules_right_at_more_seeds"] == {ATTENTION: 1, ASYNCHRONOUS: 1}
    assert counts["rules_right_at_as_many_seeds"] == 2
    assert counts["rules_right_at_every_seed"] == {ATTENTION: 1, ASYNCHRONOUS: 2}
    assert counts["rules_right_at_every_seed_with_both_encoders"] == 1
    assert counts["rules_right_at_one_seed_or_more"] == {ATTENTION: 3, ASYNCHRONOUS: 3}
    assert counts["rule_keys"] == TRAINING_RULE_KEYS
    held_out_counts = comparison["per_rule"]["reconstruction.test.same_structure_by_rule"]
    assert held_out_counts["rules_right_at_one_seed_or_more"] == {ATTENTION: 0, ASYNCHRONOUS: 0}
    assert held_out_counts["rules_right_at_as_many_seeds"] == len(HELD_OUT_RULE_KEYS)


# --------------------------------------------------------------------------------------------------
# Missing runs
# --------------------------------------------------------------------------------------------------
def test_a_seed_without_the_summary_of_one_encoder_is_reported_and_its_pair_left_out(tmp_path, capsys):
    run_directory = write_runs(tmp_path, smallest_runs())
    (run_directory / "asynchronous_seed3" / "summary.json").unlink()
    comparison = compare.main([str(run_directory), "--readme-table"])
    remaining_seeds = [seed for seed in TRAINING_SEEDS if seed != 3]
    assert comparison["paired_training_seeds"] == remaining_seeds
    assert comparison["left_out_training_seeds"] == [
        {"training_seed": 3, "reason": "asynchronous_seed3 has no summary.json"}
    ]
    assert_test_matches_the_statistics_module(comparison["primary"], differences(PRIMARY, remaining_seeds))
    assert comparison["primary"]["interval"] is None
    assert comparison["descriptive"][0][ATTENTION]["runs"] == len(remaining_seeds)
    # The run attention_seed3 enters neither the per-rule counts nor the counts of intervals that include 0.
    per_rule = comparison["per_rule"][TEACHER_FORCED_TRAINING_OUTCOME]
    assert per_rule["seeds"] == len(remaining_seeds)
    assert per_rule["seeds_right_by_rule"] == seeds_right_by_rule(remaining_seeds)
    assert per_rule["seeds_right_by_rule"] == {ATTENTION: [5, 4, 3, 0], ASYNCHRONOUS: [5, 5, 1, 0]}
    assert comparison["fitness_head_intervals_including_zero"] == {
        ATTENTION: {"including_zero": 3, "runs_with_an_interval": 5},
        ASYNCHRONOUS: {"including_zero": 3, "runs_with_an_interval": 4},
    }
    output = capsys.readouterr()
    assert "left out training seed 3: asynchronous_seed3 has no summary.json" in output.err
    assert "Left out: training seed 3 (asynchronous_seed3 has no summary.json)." in output.out
    assert "over 5 pairs (training seeds 0, 1, 2, 4 and 5)" in output.out
    assert "\nThe plan names the estimate and its interval for the primary endpoint only.\n" in output.out
    assert "with 5 pairs there is no interval at a confidence of 0.95." in output.out


def test_every_left_out_seed_is_reported(tmp_path, capsys):
    summaries = smallest_runs()
    del summaries[(ATTENTION, 5)]
    run_directory = write_runs(tmp_path, summaries)
    (run_directory / "asynchronous_seed3" / "summary.json").unlink()
    comparison = compare.main([str(run_directory), "--readme-table"])
    assert comparison["paired_training_seeds"] == [0, 1, 2, 4]
    assert comparison["left_out_training_seeds"] == [
        {"training_seed": 3, "reason": "asynchronous_seed3 has no summary.json"},
        {"training_seed": 5, "reason": "there is no run directory attention_seed5"},
    ]
    output = capsys.readouterr()
    assert output.err.splitlines() == [
        "left out training seed 3: asynchronous_seed3 has no summary.json",
        "left out training seed 5: there is no run directory attention_seed5",
    ]
    assert "Left out: training seed 3 (asynchronous_seed3 has no summary.json)." in output.out
    assert "Left out: training seed 5 (there is no run directory attention_seed5)." in output.out


def test_a_seed_without_the_run_directory_of_one_encoder_is_left_out(tmp_path):
    summaries = smallest_runs()
    del summaries[(ATTENTION, 4)]
    comparison = compare.compare_runs(write_runs(tmp_path, summaries))
    assert comparison["paired_training_seeds"] == [0, 1, 2, 3, 5]
    assert comparison["left_out_training_seeds"] == [
        {"training_seed": 4, "reason": "there is no run directory attention_seed4"}
    ]


def test_the_run_of_the_other_encoder_at_a_left_out_seed_is_checked_with_the_other_runs(tmp_path, capsys):
    summaries = smallest_runs()
    del summaries[(ASYNCHRONOUS, 3)]
    set_entry(summaries[(ATTENTION, 3)], "arguments.epochs", 30)
    error_text = refusal_message(write_runs(tmp_path, summaries), capsys)
    assert "the runs differ in the argument epochs" in error_text and "30: attention_seed3" in error_text


def test_other_entries_of_the_run_directory_are_not_read(tmp_path):
    run_directory = write_runs(tmp_path, smallest_runs())
    (run_directory / "README.md").write_text("# Runs\n")
    (run_directory / "attention_seed0.log").write_text("log\n")
    (run_directory / "other_seed0").mkdir()
    (run_directory / "other_seed0" / "summary.json").write_text("{")
    # A training seed is written without leading zeros: attention_seed01 is not a run, and reading its summary,
    # which is not JSON, would refuse the runs.
    (run_directory / "attention_seed01").mkdir()
    (run_directory / "attention_seed01" / "summary.json").write_text("{")
    assert compare.compare_runs(run_directory)["paired_training_seeds"] == TRAINING_SEEDS


# --------------------------------------------------------------------------------------------------
# Refused runs
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "dotted_path, value, message",
    [
        ("encoder.message_passing", ATTENTION, "encoder.message_passing is 'attention', but the directory name says"),
        ("arguments.message_passing", ATTENTION, "arguments.message_passing is 'attention', but the directory"),
        ("seeds.training_seed", 5, "seeds.training_seed is 5, but the directory name says 2"),
        ("arguments.training_seed", 5, "arguments.training_seed is 5, but the directory name says 2"),
        ("seeds.random_seed", 1, "seeds.random_seed differs from arguments.random_seed"),
    ],
)
def test_a_summary_that_does_not_match_its_directory_name_is_refused(tmp_path, capsys, dotted_path, value, message):
    summaries = smallest_runs()
    set_entry(summaries[(ASYNCHRONOUS, 2)], dotted_path, value)
    error_text = refusal_message(write_runs(tmp_path, summaries), capsys)
    assert "asynchronous_seed2/summary.json" in error_text and message in error_text


@pytest.mark.parametrize(
    "dotted_path, value, message",
    [
        ("run_start.git_commit", "b" * 40, "the runs differ in their commit"),
        ("run_start.git_commit", None, "asynchronous_seed2: the commit of the run is unknown"),
        ("run_start.git_diff_sha256", "0" * 64, "asynchronous_seed2: the run had uncommitted changes"),
        ("arguments.epochs", 30, "the runs differ in the argument epochs"),
    ],
)
def test_runs_of_other_code_or_other_arguments_are_refused(tmp_path, capsys, dotted_path, value, message):
    summaries = smallest_runs()
    set_entry(summaries[(ASYNCHRONOUS, 2)], dotted_path, value)
    assert message in refusal_message(write_runs(tmp_path, summaries), capsys)


def test_runs_of_another_random_seed_are_refused(tmp_path, capsys):
    summaries = smallest_runs()
    for encoder in (ATTENTION, ASYNCHRONOUS):
        set_entry(summaries[(encoder, 2)], "seeds.random_seed", 1)
        set_entry(summaries[(encoder, 2)], "arguments.random_seed", 1)
    assert "the runs differ in --random-seed" in refusal_message(write_runs(tmp_path, summaries), capsys)


@pytest.mark.parametrize("seed_name", ["decoder_seed", "seed_of_the_training_run"])
def test_a_pair_whose_runs_start_from_different_seeds_is_refused(tmp_path, capsys, seed_name):
    summaries = smallest_runs()
    set_entry(summaries[(ASYNCHRONOUS, 2)], f"seeds.{seed_name}", 7)
    error_text = refusal_message(write_runs(tmp_path, summaries), capsys)
    assert f"the pair of training seed 2 differs in {seed_name}" in error_text


@pytest.mark.parametrize(
    "section, split",
    [(section, split) for section, _ in compare.PER_RULE_OUTCOMES for split in compare.SPLITS],
)
def test_runs_that_list_the_rules_in_different_orders_are_refused(tmp_path, capsys, section, split):
    summaries = smallest_runs()
    rule_keys = summaries[(ATTENTION, 1)][section][split]["rule_keys"]
    rule_keys[0], rule_keys[1] = rule_keys[1], rule_keys[0]
    error_text = refusal_message(write_runs(tmp_path, summaries), capsys)
    # The message names the run, the runs with the common order and the first position where the lists differ.
    assert (
        f"the runs differ in {section}.{split}.rule_keys: attention_seed1 differs from asynchronous_seed0 and 10"
        f" other runs; at position 0 attention_seed1 lists {rule_keys[0]} and asynchronous_seed0 lists"
        f" {rule_keys[1]}\n"
    ) in error_text


def test_the_refusal_of_another_rule_order_does_not_print_the_lists_of_rule_keys(tmp_path, capsys):
    run_directory = tmp_path / "runs"
    shutil.copytree(FIRST_COMPARISON_DIRECTORY, run_directory)
    summary_path = run_directory / "attention_seed1" / "summary.json"
    summary = json.loads(summary_path.read_text())
    rule_keys = summary["teacher_forced_decisions"]["train"]["rule_keys"]
    assert len(rule_keys) == 96
    rule_keys[5], rule_keys[6] = rule_keys[6], rule_keys[5]
    summary_path.write_text(json.dumps(summary))
    message = refusal_message(run_directory, capsys).strip().splitlines()[-1]
    assert message.endswith(
        "the runs differ in teacher_forced_decisions.train.rule_keys: attention_seed1 differs from"
        f" asynchronous_seed0 and 14 other runs; at position 5 attention_seed1 lists {rule_keys[5]} and"
        f" asynchronous_seed0 lists {rule_keys[6]}"
    )
    assert len(message) < 250


def test_runs_that_list_more_rules_or_no_list_of_rules_are_refused(tmp_path, capsys):
    summaries = smallest_runs()
    for training_seed in (1, 2):
        summaries[(ATTENTION, training_seed)]["reconstruction"]["test"]["rule_keys"].append(10_006)
    assert (
        "the runs differ in reconstruction.test.rule_keys: attention_seed1, attention_seed2 differ from"
        " asynchronous_seed0 and 9 other runs; attention_seed1 lists 3 rules and asynchronous_seed0 lists 2\n"
    ) in refusal_message(write_runs(tmp_path / "longer", summaries), capsys)
    summaries = smallest_runs()
    summaries[(ATTENTION, 1)]["teacher_forced_decisions"]["train"]["rule_keys"] = None
    error_text = refusal_message(write_runs(tmp_path / "none", summaries), capsys)
    assert "attention_seed1: teacher_forced_decisions.train.rule_keys is not a list" in error_text


# One outcome more than the four training rules, or no list.
@pytest.mark.parametrize("outcomes", [[False, False, False, False, True], None])
def test_an_outcome_list_that_does_not_hold_one_outcome_per_rule_is_refused(tmp_path, capsys, outcomes):
    summaries = smallest_runs()
    summaries[(ATTENTION, 1)]["reconstruction"]["train"]["same_structure_by_rule"] = outcomes
    error_text = refusal_message(write_runs(tmp_path, summaries), capsys)
    assert (
        "attention_seed1: reconstruction.train.same_structure_by_rule does not hold one outcome per rule" in error_text
    )


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda summary: delete_entry(summary, "seconds.training_the_vae"), "no entry seconds.training_the_vae"),
        (lambda summary: delete_entry(summary, "seeds.decoder_seed"), "no entry seeds.decoder_seed"),
        (lambda summary: set_entry(summary, "teacher_forced_decisions.train.rules", None), "not a whole number"),
        (lambda summary: set_entry(summary, "arguments", []), "arguments is not a JSON object"),
        (
            lambda summary: set_entry(summary, "prediction.latent_fitness_head.test_rules.interval_95", [0.1]),
            "interval_95 width cannot be read",
        ),
    ],
)
def test_a_summary_without_an_entry_that_the_comparison_reads_is_refused(tmp_path, capsys, change, message):
    summaries = smallest_runs()
    change(summaries[(ASYNCHRONOUS, 1)])
    error_text = refusal_message(write_runs(tmp_path, summaries), capsys)
    assert "asynchronous_seed1/summary.json: " in error_text and message in error_text


def test_an_endpoint_that_is_not_a_number_is_refused(tmp_path, capsys):
    summaries = smallest_runs()
    set_entry(summaries[(ATTENTION, 3)], ATTRIBUTE_VALUES_CLOSE, None)
    error_text = refusal_message(write_runs(tmp_path, summaries), capsys)
    assert f"attention_seed3: {ATTRIBUTE_VALUES_CLOSE} is None, not a number" in error_text


@pytest.mark.parametrize(
    "dotted_path, value",
    [
        (ATTRIBUTE_VALUES_CLOSE, float("nan")),
        (PRIMARY, float("inf")),
        ("seconds.training_the_vae", float("inf")),
        ("prediction.latent_fitness_head.valid_test_rules.spearman", float("-inf")),
        ("prediction.latent_fitness_head.test_rules.interval_95", [float("nan"), 0.5]),
    ],
)
def test_a_value_that_is_not_a_finite_number_is_refused(tmp_path, capsys, dotted_path, value):
    # json writes and reads NaN, Infinity and -Infinity, although they are not JSON.
    summaries = smallest_runs()
    set_entry(summaries[(ATTENTION, 3)], dotted_path, value)
    error_text = refusal_message(write_runs(tmp_path, summaries), capsys)
    if dotted_path.endswith("interval_95"):
        dotted_path, value = INTERVAL_WIDTH, float("nan")
    assert f"attention_seed3/summary.json: {dotted_path} is {value!r}, not a finite number" in error_text


def test_a_directory_without_runs_or_without_a_pair_or_with_a_broken_summary_is_refused(tmp_path, capsys):
    empty_directory = tmp_path / "empty"
    empty_directory.mkdir()
    assert "holds no run directory <encoder>_seed<k> with a summary.json" in refusal_message(empty_directory, capsys)
    assert "is not a directory" in refusal_message(tmp_path / "missing", capsys)
    one_encoder = write_runs(tmp_path / "one_encoder", {(ATTENTION, 0): smallest_summary(ATTENTION, 0)})
    assert "no training seed has the runs of both encoders" in refusal_message(one_encoder, capsys)
    broken = write_runs(tmp_path / "broken", smallest_runs())
    (broken / "attention_seed0" / "summary.json").write_text("{")
    assert "attention_seed0/summary.json cannot be read as JSON" in refusal_message(broken, capsys)


# --------------------------------------------------------------------------------------------------
# Text and command line
# --------------------------------------------------------------------------------------------------
def test_counts_are_printed_exactly_and_other_numbers_rounded():
    assert [compare.count_text(value) for value in (21, 21.0, 143.5, 116.5, 11.25, 4.5, 0)] == [
        "21",
        "21",
        "143.5",
        "116.5",
        "11.25",
        "4.5",
        "0",
    ]
    assert compare.number_text(143.5, "count") == "143.5"
    assert compare.number_text(0.33536, "correlation") == "0.34"
    assert compare.number_text(0.6250, "rate") == "0.62"
    assert compare.number_text(731.6, "seconds") == "732"
    assert compare.number_text(None, "count") == "–"
    assert compare.difference_text(11.25, "count") == "+11.25"
    assert compare.difference_text(-0.5, "count") == "-0.5"
    assert compare.difference_text(-0.031271, "rate") == "-0.031"
    assert compare.difference_text(0.0, "count") == "0"
    description = {"median": 143.5, "smallest": 89, "largest": 223, "runs": 8}
    assert compare.descriptive_cell(description, "count", 8) == "143.5 [89, 223]"
    assert compare.descriptive_cell(dict(description, runs=7), "count", 8) == "143.5 [89, 223] (7 runs)"
    assert compare.seeds_text(list(range(8))) == "0 to 7" and compare.seeds_text([0, 2]) == "0 and 2"


def test_p_values_and_confidence_levels_are_printed_as_their_exact_decimal_values():
    # The p-values of the committed runs, Holm-adjusted or not, and the confidence level of their intervals.
    values = (0.0078125, 0.03125, 0.1953125, 0.5859375, 1.0, 0.9609375, None)
    assert [compare.exact_decimal_text(value) for value in values] == [
        "0.0078125",
        "0.03125",
        "0.1953125",
        "0.5859375",
        "1",
        "0.9609375",
        "–",
    ]
    # Every multiple of a power of one half down to 2 ** -15 is printed as its exact value, without an exponent.
    for exponent in range(16):
        for numerator in range(2**exponent + 1):
            text = compare.exact_decimal_text(numerator / 2**exponent)
            assert Decimal(text) == Decimal(numerator) / Decimal(2**exponent)
            assert "e" not in text.lower()


def test_readme_table_of_returns_the_block_of_one_directory_and_refuses_misplaced_markers():
    begin, other_begin = (compare.readme_table_begin_marker(directory) for directory in ("runs", "other_runs"))
    end = compare.README_TABLE_END_MARKER
    block, other_block = f"{begin}\n\n| a |\n|---|\n| 1 |\n\n{end}", f"{other_begin}\n\n| b |\n|---|\n| 2 |\n\n{end}"
    assert compare.readme_table_of("# Title\n\nno table\n", "runs") is None
    assert compare.readme_table_of(f"# Title\n\n{other_block}\n", "runs") is None
    readme_text = f"# Title\n\n{other_block}\n\nmore text\n\n{block}\n\nmore text\n"
    assert compare.readme_table_of(readme_text, "runs") == block
    assert compare.readme_table_of(readme_text, "other_runs") == other_block
    for text in (
        f"{block}\n{block}",
        f"{end}\n{begin}",
        f"{begin}\nno end",
        f"{block}\n{end} without a begin",
        f"{begin}\n{other_block}",
    ):
        with pytest.raises(ValueError, match="encoder comparison tables"):
            compare.readme_table_of(text, "runs")


def test_the_output_option_writes_the_comparison_as_json_and_the_report_holds_every_part(tmp_path, capsys):
    run_directory = write_runs(tmp_path / "runs", smallest_runs())
    output_path = tmp_path / "out" / "comparison.json"
    comparison = compare.main([str(run_directory), "--output", str(output_path)])
    assert json.loads(output_path.read_text()) == json.loads(json.dumps(comparison))
    assert comparison["format"] == compare.COMPARISON_FORMAT and comparison["git_commit"] == COMMIT
    report = capsys.readouterr().out
    for heading in ("## Tests of the plan", "### Values by training seed", "## Per-rule outcomes (descriptive)"):
        assert heading in report
    assert "## Descriptive measurements" in report and "## Predictions (descriptive)" in report
    assert f"| `{TEACHER_FORCED_TRAINING_OUTCOME}` | 4 | 1 / 1 | 2 | 1 / 2 / 1 | 3 / 3 |" in report
    assert "| width of the 95% bootstrap interval of the fitness head's correlation, the 2 held-out rules |" in report
    assert "includes 0: attention 4 of 6, asynchronous 4 of 5." in report


def test_the_help_text_gives_the_values_that_the_checks_and_the_tables_use(capsys):
    with pytest.raises(SystemExit) as exit_information:
        compare.main(["--help"])
    assert exit_information.value.code == 0
    help_text = capsys.readouterr().out
    # The help text names no constant of the script, whose value the reader of the help text cannot see.
    assert [name for name in vars(compare) if name.isupper() and name in help_text] == []
    for argument_name in compare.ARGUMENTS_THAT_MAY_DIFFER:
        assert f"``{argument_name}``" in help_text
    for endpoint in (compare.PRIMARY_ENDPOINT,) + compare.SECONDARY_ENDPOINTS:
        assert f"``{endpoint.key}``" in help_text
    for section, outcome_name in compare.PER_RULE_OUTCOMES:
        assert f"``{section}.<split>.{outcome_name}``" in help_text
    for source in compare.DECODED_PROPOSAL_SOURCES:
        assert f"``{source}``" in help_text
    assert compare.readme_table_begin_marker("runs").startswith("<!-- encoder comparison tables: begin. ")
    assert "``<!-- encoder comparison tables: begin. ... -->``" in help_text
    assert f"``{compare.README_TABLE_END_MARKER}``" in help_text
    assert (
        "The begin marker names the directory of the runs, by its path from the top directory of the repository when"
        " it lies in the repository and otherwise by the path as given." in " ".join(help_text.split())
    )
    assert (
        "The run of the other encoder at that seed enters no statistic, but it is checked with the other runs, and"
        " a mismatch in it refuses the comparison." in " ".join(help_text.split())
    )


# --------------------------------------------------------------------------------------------------
# The committed runs and the README
# --------------------------------------------------------------------------------------------------
GRAPH_VAE_RESULTS_DIRECTORY = REPOSITORY_ROOT / "results" / "graph_vae"
FIRST_COMPARISON_DIRECTORY = GRAPH_VAE_RESULTS_DIRECTORY / "encoder_comparison_98ed5a2"
REPLICATION_DIRECTORY = GRAPH_VAE_RESULTS_DIRECTORY / "encoder_replication_6d00399"
# The directories of results/graph_vae that hold data about the committed runs (docs/exploration_vae_held_out.md)
# rather than runs.
ANALYSIS_DIRECTORY_NAMES = {"held_out_by_graph"}
# Every other directory in results/graph_vae holds committed runs; README.md must hold the block of tables of each.
COMMITTED_RUN_DIRECTORIES = sorted(
    path
    for path in GRAPH_VAE_RESULTS_DIRECTORY.iterdir()
    if path.is_dir() and path.name not in ANALYSIS_DIRECTORY_NAMES
)


def committed_summaries(run_directory) -> dict:
    return {
        (encoder, training_seed): json.loads(
            (run_directory / f"{encoder}_seed{training_seed}" / "summary.json").read_text()
        )
        for encoder in (ATTENTION, ASYNCHRONOUS)
        for training_seed in range(8)
    }


def readme_subsection(heading: str) -> str:
    """The text of README.md from the line ``heading`` to the next heading."""
    readme = (REPOSITORY_ROOT / "README.md").read_text()
    start = readme.index(f"\n{heading}\n") + 1
    end = readme.find("\n#", start)
    return readme[start:] if end == -1 else readme[start:end]


@pytest.mark.parametrize("run_directory", COMMITTED_RUN_DIRECTORIES, ids=lambda directory: directory.name)
def test_the_readme_holds_the_block_that_the_readme_table_option_prints_for_each_directory_of_committed_runs(
    run_directory, capsys
):
    readme_block = compare.readme_table_of((REPOSITORY_ROOT / "README.md").read_text(), run_directory)
    assert readme_block is not None, f"README.md holds no block of tables of {run_directory.name}"
    compare.main([str(run_directory), "--readme-table"])
    assert capsys.readouterr().out == readme_block + "\n"


def test_the_readme_holds_no_block_of_tables_but_those_of_the_directories_of_committed_runs():
    # The test above finds one block for each directory of committed runs, so the count leaves room for no other.
    readme_text = (REPOSITORY_ROOT / "README.md").read_text()
    assert readme_text.count(compare.README_TABLE_BEGIN_MARKER_START) == len(COMMITTED_RUN_DIRECTORIES)


def test_the_begin_marker_names_a_directory_of_the_repository_by_its_path_from_the_top_directory(tmp_path, monkeypatch):
    # The begin marker of the first block, as README.md held it when it held one block.
    marker = (
        "<!-- encoder comparison tables: begin. Generated by scripts/compare_encoders.py"
        " results/graph_vae/encoder_comparison_98ed5a2 --readme-table; do not edit by hand. -->"
    )
    assert compare.readme_table_begin_marker(FIRST_COMPARISON_DIRECTORY) == marker
    monkeypatch.chdir(GRAPH_VAE_RESULTS_DIRECTORY)
    assert compare.readme_table_begin_marker("encoder_comparison_98ed5a2/") == marker
    outside_directory = tmp_path / "runs"
    assert compare.readme_table_begin_marker(outside_directory) == marker.replace(
        "results/graph_vae/encoder_comparison_98ed5a2", outside_directory.as_posix()
    )


def test_the_committed_runs_give_the_primary_result_of_the_plan():
    comparison = compare.compare_runs(FIRST_COMPARISON_DIRECTORY)
    primary = comparison["primary"]
    assert comparison["paired_training_seeds"] == list(range(8)) and comparison["left_out_training_seeds"] == []
    assert primary[ASYNCHRONOUS] == [41, 32, 34, 23, 38, 30, 33, 24]
    assert primary[ATTENTION] == [23, 19, 19, 20, 16, 22, 24, 23]
    assert (primary["higher"], primary["lower"], primary["tied"]) == (8, 0, 0)
    assert primary["two_sided_p_value"] == 2 / 2**8
    assert (primary["hodges_lehmann_estimate"], primary["interval"]) == (11.25, [4.5, 18.0])


def test_the_committed_runs_give_the_numbers_of_the_report_that_the_readme_cites():
    comparison = compare.compare_runs(FIRST_COMPARISON_DIRECTORY)
    per_rule = comparison["per_rule"][TEACHER_FORCED_TRAINING_OUTCOME]
    assert (per_rule["rules"], per_rule["seeds"]) == (96, 8)
    assert per_rule["rules_right_at_more_seeds"] == {ATTENTION: 7, ASYNCHRONOUS: 40}
    assert per_rule["rules_right_at_as_many_seeds"] == 49
    assert per_rule["rules_right_at_every_seed"] == {ATTENTION: 12, ASYNCHRONOUS: 12}
    assert per_rule["rules_right_at_every_seed_with_both_encoders"] == 9
    assert per_rule["rules_right_at_one_seed_or_more"] == {ATTENTION: 38, ASYNCHRONOUS: 58}
    cells = {
        row["key"]: [compare.descriptive_cell(row[encoder], row["kind"], 8) for encoder in (ATTENTION, ASYNCHRONOUS)]
        for row in comparison["further_descriptive"]
    }
    assert cells == {
        VALID_RULES_FITNESS_HEAD: ["0.24 [0.02, 0.44]", "0.10 [-0.07, 0.34]"],
        INTERVAL_WIDTH: ["0.78 [0.66, 0.88]", "0.83 [0.76, 0.93]"],
        VALID_RULES_RIDGE: ["0.16 [0.16, 0.16]", "0.16 [0.16, 0.16]"],
        RIDGE_OVER_RANDOM_SPLITS: ["0.09 [0.09, 0.09]", "0.09 [0.09, 0.09]"],
    }
    assert comparison["fitness_head_intervals_including_zero"] == {
        ATTENTION: {"including_zero": 5, "runs_with_an_interval": 8},
        ASYNCHRONOUS: {"including_zero": 6, "runs_with_an_interval": 8},
    }


def test_the_readme_text_cites_the_numbers_of_the_committed_runs():
    comparison = compare.compare_runs(FIRST_COMPARISON_DIRECTORY)
    summaries = committed_summaries(FIRST_COMPARISON_DIRECTORY)
    subsection = readme_subsection("### Graph VAE on update-rule graphs")
    descriptive = {row["key"]: row for row in comparison["descriptive"] + comparison["further_descriptive"]}
    tests = {test["endpoint"]: test for test in [comparison["primary"]] + comparison["secondary"]}
    per_rule = comparison["per_rule"][TEACHER_FORCED_TRAINING_OUTCOME]
    including_zero = comparison["fitness_head_intervals_including_zero"].values()

    def median(key: str, encoder: str) -> str:
        return compare.number_text(descriptive[key][encoder]["median"], descriptive[key]["kind"])

    def correlation(value: float) -> str:
        return compare.number_text(value, "correlation")

    def pairs(key: str, direction: str) -> str:
        return f"{descriptive[key]['pairs'][direction]} of {descriptive[key]['pairs']['pairs']}"

    # Ridge regression does not use the VAE: its values are the same in every run, as the README says.
    ridge = {}
    for key in (
        "prediction.ridge_on_six_graph_features.test_rules.spearman",
        VALID_RULES_RIDGE,
        RIDGE_OVER_RANDOM_SPLITS,
    ):
        values = {value for encoder in (ATTENTION, ASYNCHRONOUS) for value in descriptive[key]["values"][encoder]}
        assert len(values) == 1
        ridge[key] = correlation(values.pop())
    # The children are the same in both runs of a pair.
    children = {run: summary["proposal"][compare.MUTATION_SOURCE] for run, summary in summaries.items()}
    assert all(children[(ATTENTION, seed)] == children[(ASYNCHRONOUS, seed)] for seed in range(8))
    children_like_their_parent = [child["by_change"]["identical_to_parent"]["children"] for child in children.values()]
    assert {child["proposed"] for child in children.values()} == {100}
    # The counts of scored rules (total, valid, training and held-out rules) are the same in every run.
    rule_counts_as_text = {json.dumps(summary["rules"]) for summary in summaries.values()}
    assert len(rule_counts_as_text) == 1
    rules = json.loads(rule_counts_as_text.pop())
    held_out_tests = [tests[HELD_OUT_TEACHER_FORCED], tests[HELD_OUT_SAME_STRUCTURE]]
    assert {test["two_sided_p_value"] for test in held_out_tests} == {1.0}
    assert {test["hodges_lehmann_estimate"] for test in held_out_tests} == {0.0}
    # "With either encoder" and "whose counts are the same in both runs of a pair".
    for key in (HELD_OUT_TEACHER_FORCED, "one_mutation_children.distinct_new_valid_structures"):
        assert median(key, ATTENTION) == median(key, ASYNCHRONOUS)
    decoded_proposals, children_per_run = (
        descriptive[key]["totals"]
        for key in ("decoded_proposals.valid_optimizers", "one_mutation_children.valid_optimizers")
    )
    assert (decoded_proposals, children_per_run) == ([320], [100])
    held_out_intervals = [
        [compare.difference_text(bound, "count") for bound in test["interval"]] for test in held_out_tests
    ]
    head_rows = [
        descriptive["prediction.latent_fitness_head.test_rules.spearman"],
        descriptive[VALID_RULES_FITNESS_HEAD],
    ]
    held_out_rules, valid_held_out_rules = (row["totals"][0] for row in head_rows)
    widths = descriptive[INTERVAL_WIDTH]
    decoded_structures = "decoded_proposals.distinct_new_valid_structures"
    estimates = [
        compare.count_text(tests[key]["hodges_lehmann_estimate"]) for key in (PRIMARY, TRAINING_SAME_STRUCTURE)
    ]
    fragments = [
        f"(`--rules {rules['total']} --random-seed 0`; {rules['valid']} of the {rules['total']} rules are valid)",
        f"The Hodges–Lehmann estimates of the differences are {estimates[0]} and {estimates[1]} rules of"
        f" {rules['train']}.",
        "On held-out rules the tests find no difference (p = 1; estimates 0, with unadjusted intervals from"
        f" {held_out_intervals[0][0]} to {held_out_intervals[0][1]} under teacher forcing and from"
        f" {held_out_intervals[1][0]} to {held_out_intervals[1][1]} when decoding).",
        f"With either encoder a median of {median(HELD_OUT_TEACHER_FORCED, ATTENTION)} of the {rules['test']} held-out"
        " rules have every structure decision right under teacher forcing, and"
        f" {median(HELD_OUT_SAME_STRUCTURE, ATTENTION)} (attention) and {median(HELD_OUT_SAME_STRUCTURE, ASYNCHRONOUS)}"
        " (asynchronous) are decoded with the same structure",
        f"{per_rule['rules_right_at_more_seeds'][ASYNCHRONOUS]} training rules had every structure decision right under"
        " teacher forcing at more training seeds with the asynchronous encoder and"
        f" {per_rule['rules_right_at_more_seeds'][ATTENTION]} at more seeds with attention.",
        f"{per_rule['rules_right_at_every_seed'][ATTENTION]} were right at every seed with attention and"
        f" {per_rule['rules_right_at_every_seed'][ASYNCHRONOUS]} with the asynchronous encoder,"
        f" {per_rule['rules_right_at_every_seed_with_both_encoders']} of them with both.",
        f"ranks the {held_out_rules} held-out rules, {held_out_rules - valid_held_out_rules} of which are not valid,"
        " with a median Spearman correlation of"
        f" {median('prediction.latent_fitness_head.test_rules.spearman', ATTENTION)} (attention) and"
        f" {median('prediction.latent_fitness_head.test_rules.spearman', ASYNCHRONOUS)} (asynchronous).",
        f"On the {valid_held_out_rules} valid held-out rules the medians are"
        f" {median(VALID_RULES_FITNESS_HEAD, ATTENTION)} and {median(VALID_RULES_FITNESS_HEAD, ASYNCHRONOUS)}.",
        f"is {correlation(min(widths[encoder]['smallest'] for encoder in (ATTENTION, ASYNCHRONOUS)))} to"
        f" {correlation(max(widths[encoder]['largest'] for encoder in (ATTENTION, ASYNCHRONOUS)))} wide and includes 0"
        f" in {sum(counts['including_zero'] for counts in including_zero)} of the"
        f" {sum(counts['runs_with_an_interval'] for counts in including_zero)} runs.",
        "Ridge regression on six graph features gives"
        f" {ridge['prediction.ridge_on_six_graph_features.test_rules.spearman']} on the same {held_out_rules} rules,"
        f" {ridge[VALID_RULES_RIDGE]} on the {valid_held_out_rules} valid ones and {ridge[RIDGE_OVER_RANDOM_SPLITS]}"
        f" on average over {descriptive[RIDGE_OVER_RANDOM_SPLITS]['totals'][0]} random splits of the"
        f" {rules['total']} rules;",
        f"In every run {min(children_like_their_parent)} to {max(children_like_their_parent)} of the 100 children"
        " compute what their parent computes",
        f"a median of {median(decoded_structures, ASYNCHRONOUS)} of 320 with the asynchronous encoder and"
        f" {median(decoded_structures, ATTENTION)} with attention, against"
        f" {median('one_mutation_children.distinct_new_valid_structures', ATTENTION)} of the 100 children",
        "In pairs, the asynchronous encoder gave more distinct new valid structures than attention in"
        f" {pairs(decoded_structures, 'higher')} and fewer valid optimizers in"
        f" {pairs('decoded_proposals.valid_optimizers', 'lower')};",
        f"its log reports 73 valid rules of {rules['total']} instead of {rules['valid']}.",
    ]
    assert [fragment for fragment in fragments if fragment not in subsection] == []


def test_the_readme_text_cites_the_numbers_of_the_replication():
    replication = compare.compare_runs(REPLICATION_DIRECTORY)
    first_comparison = compare.compare_runs(FIRST_COMPARISON_DIRECTORY)
    subsection = readme_subsection("### Graph VAE on update-rule graphs")

    def tests_by_endpoint(comparison: dict) -> dict:
        return {test["endpoint"]: test for test in [comparison["primary"]] + comparison["secondary"]}

    def rule_counts(run_directory) -> dict:
        """The counts of scored rules (total, valid, training and held-out rules), the same in every run."""
        rule_counts_as_text = {json.dumps(summary["rules"]) for summary in committed_summaries(run_directory).values()}
        assert len(rule_counts_as_text) == 1
        return json.loads(rule_counts_as_text.pop())

    tests, first_tests = tests_by_endpoint(replication), tests_by_endpoint(first_comparison)
    descriptive = {row["key"]: row for row in replication["descriptive"]}
    per_rule = replication["per_rule"][TEACHER_FORCED_TRAINING_OUTCOME]
    rules, first_rules = rule_counts(REPLICATION_DIRECTORY), rule_counts(FIRST_COMPARISON_DIRECTORY)
    pair_count = len(replication["paired_training_seeds"])
    run_count = len(sorted(REPLICATION_DIRECTORY.glob("*/summary.json")))
    primary, training_same_structure = tests[PRIMARY], tests[TRAINING_SAME_STRUCTURE]
    attribute_values, held_out = tests[ATTRIBUTE_VALUES_CLOSE], tests[HELD_OUT_TEACHER_FORCED]

    def p_value(test: dict, key: str) -> str:
        return compare.exact_decimal_text(test[key])

    def median(key: str, encoder: str) -> str:
        return compare.number_text(descriptive[key][encoder]["median"], descriptive[key]["kind"])

    # The words of the README: "on 26 December 2026", "each of the two comparisons has", "with the other options ... of
    # the first comparison", "favours", "finds no difference at level 0.05", "goes against", "neither comparison finds
    # a difference" on held-out rules, "at both held-out endpoints" and "with either encoder".
    summaries = committed_summaries(REPLICATION_DIRECTORY)
    first_summaries = committed_summaries(FIRST_COMPARISON_DIRECTORY)
    assert {summary["run_start"]["start_time"][:10] for summary in summaries.values()} == {"2026-12-26"}
    assert rules["total"] == first_rules["total"] and len(first_comparison["paired_training_seeds"]) == pair_count
    for run, summary in summaries.items():
        arguments, first_arguments = summary["arguments"], first_summaries[run]["arguments"]
        assert arguments.keys() == first_arguments.keys()
        assert {key for key in arguments if arguments[key] != first_arguments[key]} == {"random_seed"}
    assert primary["two_sided_p_value"] < 0.05 and primary["hodges_lehmann_estimate"] > 0
    assert training_same_structure["holm_adjusted_p_value"] > 0.05
    assert attribute_values["lower"] == pair_count and attribute_values["hodges_lehmann_estimate"] < 0
    assert first_tests[ATTRIBUTE_VALUES_CLOSE]["holm_adjusted_p_value"] > 0.05
    for comparison_tests in (tests, first_tests):
        for key in (HELD_OUT_TEACHER_FORCED, HELD_OUT_SAME_STRUCTURE):
            assert comparison_tests[key]["holm_adjusted_p_value"] > 0.05
    cited_keys = ("higher", "lower", "tied", "two_sided_p_value", "holm_adjusted_p_value", "hodges_lehmann_estimate")
    held_out_results = {
        tuple(test[key] for key in cited_keys) + tuple(test["interval"])
        for test in (tests[HELD_OUT_TEACHER_FORCED], tests[HELD_OUT_SAME_STRUCTURE])
    }
    assert len(held_out_results) == 1 and held_out["lower"] == 0
    for key in (HELD_OUT_TEACHER_FORCED, HELD_OUT_SAME_STRUCTURE):
        assert median(key, ATTENTION) == median(key, ASYNCHRONOUS)
    attribute_values_interval = [compare.difference_text(bound, "rate") for bound in attribute_values["interval"]]
    decoded_valid_optimizers = descriptive["decoded_proposals.valid_optimizers"]
    decoded_structure_pairs = descriptive["decoded_proposals.distinct_new_valid_structures"]["pairs"]
    assert decoded_structure_pairs["pairs"] == decoded_valid_optimizers["pairs"]["pairs"] == pair_count
    assert len(decoded_valid_optimizers["totals"]) == 1
    fragments = [
        f"- Limits: each of the two comparisons has one rule set of {rules['total']} rules, one setting of the VAE and"
        f" {pair_count} pairs (the replication is below).",
        f"ran at commit `{replication['git_commit'][:7]}` on 26 December 2026",
        f"With {pair_count} pairs in each comparison, it can also come from chance.",
        f"Its {run_count} runs (two encoders, `--training-seed`"
        f" {compare.seeds_text(replication['paired_training_seeds'])}) trained the VAE"
        f" on the same {rules['train']} rules and held out the same {rules['test']} (`--rules {rules['total']}"
        f" --random-seed {replication['random_seed']}`; {rules['valid']} of the {rules['total']} rules are valid)",
        f"in two things: `--random-seed {replication['random_seed']}` sets other problems and another set of rules,"
        f" and since `{first_comparison['git_commit'][:7]}` the code",
        f"`python scripts/compare_encoders.py {compare.directory_name_in_the_readme(REPLICATION_DIRECTORY)}"
        " --readme-table` computes the tables below",
        f"The primary test favours the asynchronous encoder (p = {p_value(primary, 'two_sided_p_value')}, below the"
        " level 0.05 of the plan): with it the decoder gets every structure decision right under teacher forcing on"
        f" more training rules in {primary['higher']} of the {pair_count} pairs and on fewer in {primary['lower']}.",
        "The Hodges–Lehmann estimate of the difference is"
        f" {compare.count_text(primary['hodges_lehmann_estimate'])} rules of {rules['train']}, with an interval from"
        f" {compare.count_text(primary['interval'][0])} to {compare.count_text(primary['interval'][1])}.",
        f"(constants ignored), in {training_same_structure['higher']} of the {pair_count} pairs (estimate"
        f" {compare.count_text(training_same_structure['hodges_lehmann_estimate'])} rules, with an unadjusted interval"
        f" from {compare.count_text(training_same_structure['interval'][0])} to"
        f" {compare.count_text(training_same_structure['interval'][1])}).",
        "After Holm's adjustment over the four secondary endpoints the p-value of this endpoint is"
        f" {p_value(training_same_structure, 'holm_adjusted_p_value')}, so the test finds no difference at level 0.05.",
        "In the first comparison its Holm-adjusted p-value was"
        f" {p_value(first_tests[TRAINING_SAME_STRUCTURE], 'holm_adjusted_p_value')}.",
        f"is lower with the asynchronous encoder in all {attribute_values['lower']} pairs (Holm-adjusted p ="
        f" {p_value(attribute_values, 'holm_adjusted_p_value')}; estimate"
        f" {compare.difference_text(attribute_values['hodges_lehmann_estimate'], 'rate')}, with an unadjusted interval"
        f" from {attribute_values_interval[0]} to {attribute_values_interval[1]}).",
        f"In the first comparison the share was lower with it in {first_tests[ATTRIBUTE_VALUES_CLOSE]['lower']} of the"
        f" {pair_count} pairs, and the test found no difference (Holm-adjusted p ="
        f" {p_value(first_tests[ATTRIBUTE_VALUES_CLOSE], 'holm_adjusted_p_value')}).",
        "- On held-out rules neither comparison finds a difference.",
        f"In the replication the asynchronous run is higher in {held_out['higher']} pairs and tied in"
        f" {held_out['tied']} at both held-out endpoints (p = {p_value(held_out, 'two_sided_p_value')}, Holm-adjusted"
        f" p = {p_value(held_out, 'holm_adjusted_p_value')}; estimates"
        f" {compare.count_text(held_out['hodges_lehmann_estimate'])}, with unadjusted intervals from"
        f" {compare.count_text(held_out['interval'][0])} to {compare.count_text(held_out['interval'][1])}).",
        f"With either encoder a median of {median(HELD_OUT_TEACHER_FORCED, ATTENTION)} of the {rules['test']} held-out"
        " rules have every structure decision right under teacher forcing, and a median of"
        f" {median(HELD_OUT_SAME_STRUCTURE, ATTENTION)} are decoded with the same structure.",
        f"Rule by rule (descriptive), {per_rule['rules_right_at_more_seeds'][ASYNCHRONOUS]} training rules had every"
        " structure decision right under teacher forcing at more training seeds with the asynchronous encoder and"
        f" {per_rule['rules_right_at_more_seeds'][ATTENTION]} at more seeds with attention.",
        f"{per_rule['rules_right_at_every_seed'][ATTENTION]} were right at every seed with attention and"
        f" {per_rule['rules_right_at_every_seed'][ASYNCHRONOUS]} with the asynchronous encoder,"
        f" {per_rule['rules_right_at_every_seed_with_both_encoders']} of them with both.",
        f"- Among the {decoded_valid_optimizers['totals'][0]} decoded proposals of a run, the asynchronous encoder gave"
        f" more distinct new valid structures than attention in {decoded_structure_pairs['higher']} of the"
        f" {pair_count} pairs and fewer valid optimizers in {decoded_valid_optimizers['pairs']['lower']}; the plan did"
        " not include these comparisons.",
    ]
    assert [fragment for fragment in fragments if fragment not in subsection] == []


@pytest.mark.parametrize("run_directory", COMMITTED_RUN_DIRECTORIES, ids=lambda directory: directory.name)
def test_the_committed_directory_holds_the_readme_the_manifest_and_the_16_summaries_only(run_directory):
    run_names = [
        f"{encoder}_seed{training_seed}" for encoder in (ATTENTION, ASYNCHRONOUS) for training_seed in range(8)
    ]
    expected_entries = ["README.md", "manifest.json"] + run_names
    expected_entries += [f"{run_name}/summary.json" for run_name in run_names]
    entries = [path.relative_to(run_directory).as_posix() for path in run_directory.rglob("*")]
    assert sorted(entries) == sorted(expected_entries)


@pytest.mark.parametrize("run_directory", COMMITTED_RUN_DIRECTORIES, ids=lambda directory: directory.name)
def test_the_committed_summaries_are_those_of_the_manifest_and_name_their_directory(run_directory):
    manifest = json.loads((run_directory / "manifest.json").read_text())
    summary_paths = sorted(run_directory.glob("*/summary.json"))
    assert sorted(manifest["files"]) == [str(path.relative_to(run_directory)) for path in summary_paths]
    assert len(summary_paths) == 16
    for path in summary_paths:
        hashes = manifest["files"][str(path.relative_to(run_directory))]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes["committed_sha256"]
        summary = json.loads(path.read_text())
        assert summary["arguments"]["output_dir"] == path.parent.name
        assert summary["run_start"]["git_commit"] == manifest["git_commit"]


def test_the_command_line_writes_nothing_into_the_run_directory(tmp_path):
    run_directory = write_runs(tmp_path / "runs", smallest_runs())

    def directory_content() -> dict:
        return {str(path): path.read_bytes() for path in sorted(run_directory.rglob("*")) if path.is_file()}

    content_before = directory_content()
    compare.main([str(run_directory), "--readme-table"])
    compare.main([str(run_directory)])
    assert directory_content() == content_before
