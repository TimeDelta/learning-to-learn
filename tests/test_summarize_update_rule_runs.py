import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import evolve_update_rules
from update_rule_statistics import sign_test_two_sided_p_value

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "summarize_update_rule_runs.py"


def _load_script():
    specification = importlib.util.spec_from_file_location("summarize_update_rule_runs", SCRIPT_PATH)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


summarize = _load_script()


@pytest.fixture(scope="module")
def run_summary(tmp_path_factory):
    """The summary of one small run of evolve_update_rules.py, so the script is tested on the real file layout."""
    output_directory = tmp_path_factory.mktemp("small_run")
    arguments = ["evolve_update_rules.py", "--generations", "1", "--steps", "5", "--long-horizon-steps", "8"]
    arguments += ["--meta-train-tasks", "1", "--selection-tasks", "1", "--held-out-tasks", "2", "--retuning-tasks", "1"]
    arguments += ["--hyperparameter-trials", "2", "--held-out-families", "mixture_classification_streaming"]
    arguments += ["--random-seed", "4", "--output-dir", str(output_directory)]
    previous_arguments = sys.argv
    sys.argv = arguments
    try:
        evolve_update_rules.main()
    finally:
        sys.argv = previous_arguments
    return summarize.load_summary(str(output_directory / "summary.json"))


def _selection_record(selection_value, valid=True):
    return {
        "selected_candidate_index": 0,
        "selection_values": [selection_value],
        "valid_on_selection_problems": [valid],
    }


def test_the_baseline_seed_is_the_one_with_the_best_value_on_the_selection_problems():
    summary = {
        "rules": {name: {} for name in ("sgd", "adam", "sgd_random_search", "adam_random_search", "evolved")},
        "selection": {
            "sgd": _selection_record(-1.0),
            "adam": _selection_record(-2.0),
            # the lowest value belongs to a rule that is not valid on the selection problems
            "sgd_random_search": _selection_record(-9.0, valid=False),
            "adam_random_search": _selection_record(-1.5),
            "evolved": _selection_record(-3.0),
        },
    }
    assert summarize.baseline_rule_names(summary) == {
        "constants_only": None,
        "best tuned seed (random search)": "adam_random_search",
        "best tuned seed (learning-rate grid)": "adam",
    }


def test_extract_run_reads_the_stored_tests_of_the_named_baselines(run_summary):
    run = summarize.extract_run(run_summary)
    primary = run_summary["primary_endpoint"]
    assert run["task_seed"] == 4 and run["search_seed"] == 4
    baselines = run["baseline_rules"]
    assert baselines["constants_only"] == "constants_only"
    assert baselines["best tuned seed (random search)"].endswith("_random_search")
    assert baselines["best tuned seed (learning-rate grid)"] in run_summary["rules"]

    stored_tests = run_summary["comparison"][primary["comparison"]]["tests"]["evolved"][primary["group"]][
        primary["score_field"]
    ]
    extracted = run["effects"][primary["comparison"]][primary["group"]]["evolved"]
    assert set(extracted) == set(summarize.BASELINE_LABELS)
    for baseline_label, effect in extracted.items():
        stored = stored_tests[baselines[baseline_label]]
        assert effect["baseline_rule"] == baselines[baseline_label]
        assert effect["mean_difference"] == stored["mean_difference"]
        assert effect["holm_adjusted_p"] == stored["holm_adjusted_p"]
    # the constants-only rule is compared with the tuned seeds and not with itself
    assert set(run["effects"][primary["comparison"]][primary["group"]]["constants_only"]) == set(
        summarize.BASELINE_LABELS[1:]
    )
    assert run["primary_tests"]["summary"] == stored_tests["summary"]
    assert set(run["primary_tests"]["against"]) == set(run_summary["rules"]) - {"evolved"}
    # held-out families appear as selected and with a retuned update scale
    retuned_block = summarize.RETUNED_PREFIX + primary["comparison"]
    assert set(run["effects"][retuned_block]) == {"mixture_classification_streaming"}
    assert "mixture_classification_streaming" in run["effects"][primary["comparison"]]
    assert run["rules"]["evolved"]["formula"] == run_summary["evolutions"]["evolved"]["rule"]


def _run_with_primary_differences(template_run, task_seed, difference_by_label):
    run = copy.deepcopy(template_run)
    run["task_seed"] = task_seed
    run["search_seed"] = task_seed
    primary = run["primary_endpoint"]
    for baseline_label, difference in difference_by_label.items():
        run["effects"][primary["comparison"]][primary["group"]]["evolved"][baseline_label][
            "mean_difference"
        ] = difference
    return run


def test_across_run_statistics_take_the_run_as_the_unit(run_summary):
    template_run = summarize.extract_run(run_summary)
    differences = [-0.4, -0.1, 0.2, -0.3, -0.6]
    runs = [
        _run_with_primary_differences(
            template_run, task_seed, {label: difference for label in summarize.BASELINE_LABELS}
        )
        for task_seed, difference in enumerate(differences)
    ]
    aggregate = summarize.aggregate_runs(runs)
    primary = template_run["primary_endpoint"]
    statistics = aggregate["across_runs"][primary["comparison"]][primary["group"]]["evolved"][
        "best tuned seed (random search)"
    ]
    assert aggregate["runs"] == 5 and aggregate["task_seeds"] == [0, 1, 2, 3, 4]
    assert statistics["runs"] == 5
    assert statistics["mean_difference"] == pytest.approx(np.mean(differences))
    assert statistics["median_difference"] == pytest.approx(-0.3)
    assert statistics["runs_candidate_better"] == 4 and statistics["runs_candidate_worse"] == 1
    assert statistics["sign_test_two_sided_p"] == pytest.approx(sign_test_two_sided_p_value(differences))
    assert statistics["sign_test_two_sided_p"] == pytest.approx(0.375)  # 2 * (1 + 5) / 2**5
    lower, upper = statistics["bootstrap_95_interval"]
    assert min(differences) <= lower <= statistics["mean_difference"] <= upper <= max(differences)


def test_across_run_statistics_of_no_runs_and_of_missing_values():
    assert summarize.across_run_statistics([]) == {"runs": 0}
    statistics = summarize.across_run_statistics([None, -1.0, None, -3.0])
    assert statistics["runs"] == 2 and statistics["mean_difference"] == pytest.approx(-2.0)


def test_the_report_puts_the_primary_comparison_first_and_survives_a_json_round_trip(run_summary):
    template_run = summarize.extract_run(run_summary)
    runs = [
        _run_with_primary_differences(template_run, 0, {"constants_only": -0.25}),
        _run_with_primary_differences(template_run, 1, {"constants_only": 0.5}),
    ]
    aggregate = summarize.aggregate_runs(runs)
    report = summarize.render_report(runs, aggregate)
    primary = template_run["primary_endpoint"]
    rows = summarize.comparison_rows(runs)
    assert rows[0] == (primary["comparison"], primary["group"])
    assert all(not block_name.startswith(summarize.RETUNED_PREFIX) for block_name, _ in rows[:4])
    assert rows[-1][0].startswith(summarize.RETUNED_PREFIX)
    assert f"| {primary['comparison']} | {primary['group']} | +0.125 [-0.250, +0.500]; 1 / 1; p 1.000 |" in report
    assert "Runs: 2." in report and "task seed 1, search seed 1" in report
    assert template_run["rules"]["evolved"]["formula"].splitlines()[0] in report

    reloaded = json.loads(json.dumps({"runs": runs, "aggregate": aggregate}, allow_nan=False))
    assert summarize.render_report(reloaded["runs"], summarize.aggregate_runs(reloaded["runs"])) == report


def test_the_script_prints_the_same_report_from_summaries_and_from_its_extract(
    run_summary, tmp_path, monkeypatch, capsys
):
    first_path = tmp_path / "run_a" / "summary.json"
    second_path = tmp_path / "run_b" / "summary.json"
    second_summary = copy.deepcopy(run_summary)
    second_summary["arguments"]["task_seed"] = 9
    for path, summary in ((first_path, run_summary), (second_path, second_summary)):
        path.parent.mkdir()
        path.write_text(json.dumps(summary))
    extract_path = tmp_path / "extract" / "runs.json"
    monkeypatch.setattr(
        sys, "argv", ["summarize", str(second_path), str(first_path), "--extract-output", str(extract_path)]
    )
    summarize.main()
    report_from_summaries = capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["summarize", "--from-extract", str(extract_path)])
    summarize.main()
    assert capsys.readouterr().out == report_from_summaries
    stored = json.loads(extract_path.read_text())
    assert [run["task_seed"] for run in stored["runs"]] == [4, 9]  # sorted by task seed, not by argument order
    assert stored["aggregate"]["runs"] == 2

    monkeypatch.setattr(sys, "argv", ["summarize"])
    with pytest.raises(SystemExit):
        summarize.main()
    assert "either summary files or --from-extract" in capsys.readouterr().err


def test_format_helpers_mark_missing_values():
    assert summarize._format_difference(None) == "n/a" and summarize._format_difference(-0.12345) == "-0.123"
    assert summarize._format_interval([None, 1.0]) == "n/a"
    assert summarize._format_p_value(0.00012) == "1.2e-04" and summarize._format_p_value(0.04) == "0.040"
    assert math.isinf(summarize._selection_value({"selection": {"sgd": _selection_record(None)}}, "sgd"))
