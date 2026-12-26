"""Tests of scripts/summarize_update_rule_runs.py: which runs are refused, the primary analysis over task seeds,
the secondary tables, the task seeds of --expected-task-seeds, the extract that is meant to be committed and the
README table.

Two kinds of runs are used. ``smallest_runs`` makes three of the smallest runs of evolve_update_rules.py in a
temporary directory (about 0.75 s each, without selection problems; task seed 3 without the structure search) and
``one_training_family_run`` a fourth with least_squares as its only training family (task seed 4), so that the
script is tested on files that it did not shape. The shared small run of conftest.py (``small_update_rule_run``)
has selection problems, held-out families and a long horizon, so it defines every secondary table. Synthetic runs
are copies of the records or of the files of these runs with other seeds and other Hodges-Lehmann estimates.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import re
import shutil

import pytest
from conftest import REPOSITORY_ROOT, load_script
from scipy.stats import binomtest

import evolve_update_rules

summarize = load_script("summarize_update_rule_runs")

SMALLEST_RUN_ARGUMENTS = ["--population-size", "10", "--generations", "1", "--steps", "3"]
SMALLEST_RUN_ARGUMENTS += ["--long-horizon-steps", "3", "--meta-training-problems", "1", "--selection-problems", "0"]
SMALLEST_RUN_ARGUMENTS += ["--held-out-problems", "1", "--retuning-problems", "0", "--held-out-families"]
SMALLEST_RUN_ARGUMENTS += ["--selection-candidates", "1", "--workers", "1"]
BEST_TUNED_SEED_CLAIM = "lower_than_the_best_tuned_seed"
CONSTANTS_ONLY_CLAIM = "lower_than_constants_only"


# --------------------------------------------------------------------------------------------------
# Runs and helpers
# --------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def smallest_runs(tmp_path_factory):
    """Directory with run_1 and run_2 (both searches) and run_3 (constants-only search alone), made without
    selection problems, so that each run resolves its best tuned seed on the meta-training problems."""
    directory = tmp_path_factory.mktemp("smallest_runs")
    for task_seed, extra_arguments in ((1, []), (2, []), (3, ["--search-modes", "constants_only"])):
        arguments = SMALLEST_RUN_ARGUMENTS + ["--task-seed", str(task_seed), "--search-seed", str(task_seed)]
        evolve_update_rules.main(arguments + extra_arguments + ["--output-dir", str(directory / f"run_{task_seed}")])
    return directory


def record_of(directory):
    """The record of the run in ``directory`` as an extract holds it."""
    return json.loads(json.dumps(summarize.extract_run(*summarize.read_run(directory))))


@pytest.fixture(scope="module")
def one_training_family_run(tmp_path_factory):
    """The directory of a smallest run with least_squares as its only training family (task seed 4)."""
    directory = tmp_path_factory.mktemp("one_training_family") / "run_4"
    arguments = SMALLEST_RUN_ARGUMENTS + [
        "--training-families",
        "least_squares",
        "--task-seed",
        "4",
        "--search-seed",
        "4",
    ]
    evolve_update_rules.main(arguments + ["--output-dir", str(directory)])
    return directory


@pytest.fixture(scope="module")
def smallest_run_record(smallest_runs):
    return record_of(smallest_runs / "run_1")


@pytest.fixture(scope="module")
def small_run_record(small_update_rule_run):
    return record_of(small_update_rule_run.output_directory)


def synthetic_run(record, task_seed, search_seed=None, estimate=None):
    """A copy of ``record`` with other seeds and, when ``estimate`` is given, other Hodges-Lehmann estimates of
    the primary comparisons: one number for every claim and family, or a dict claim -> family -> number."""
    run = copy.deepcopy(record)
    search_seed = task_seed if search_seed is None else search_seed
    run["task_seed"] = run["arguments"]["task_seed"] = task_seed
    run["search_seed"] = run["arguments"]["search_seed"] = search_seed
    if estimate is not None:
        for claim_name, claim in run["primary"]["claims"].items():
            for family, family_record in claim["by_family"].items():
                family_record["hodges_lehmann_estimate"] = (
                    estimate[claim_name][family] if isinstance(estimate, dict) else estimate
                )
    return run


def with_failed_selection(run):
    """``run`` as if no candidate of the structure search had been valid on the selection problems."""
    run["primary"]["candidate_valid_on_selection_problems"] = False
    for row in run["secondary_rows"]:
        if row["candidate"] == run["primary_analysis"]["candidate"]:
            row["candidate_valid_on_selection_problems"] = False
    return run


def runs_with_task_seed_values(record, values):
    """One synthetic run per task seed 1, 2, ...; a value of None makes a run without a rule."""
    runs = []
    for task_seed, value in enumerate(values, start=1):
        run = synthetic_run(record, task_seed, estimate=0.0 if value is None else value)
        runs.append(with_failed_selection(run) if value is None else run)
    return runs


def combined(runs, allow_differing_arguments=False, allow_differing_code=False, expected_task_seeds=None):
    return summarize.extract_of_runs(runs, allow_differing_arguments, allow_differing_code, expected_task_seeds)


def counts_of(statistics):
    """The numbers of task seeds lower, higher, equal and without a rule."""
    return [statistics[f"{kind}_count"] for kind in ("lower", "higher", "equal", "without_a_rule")]


def extract_with_a_stored_list(record, directory, stored_list):
    """The path of an extract of ``record`` written with the list 1 2, its stored list then replaced by
    ``stored_list``, as an edit by hand would leave it."""
    extract = combined([synthetic_run(record, 1)], expected_task_seeds=[1, 2])
    extract["expected_task_seeds"] = stored_list
    path = directory / "runs.json"
    summarize.write_extract(path, extract)
    return path


def copy_of_run(source, destination, task_seed=None, search_seed=None, change=None):
    """Copy the run in ``source`` to ``destination`` with other seeds; ``change(protocol, selection, summary)``
    may change its files, which are written back with summary.json holding the other two as a run writes it."""
    protocol, selection, summary = summarize.read_run(source)
    if task_seed is not None:
        protocol["task_seed"] = protocol["arguments"]["task_seed"] = task_seed
    if search_seed is not None:
        protocol["search_seed"] = protocol["arguments"]["search_seed"] = search_seed
    if change is not None:
        change(protocol, selection, summary)
    summary["protocol"], summary["selection"] = protocol, selection
    destination.mkdir(parents=True)
    for name, content in zip(summarize.RUN_FILE_NAMES_READ, (protocol, selection, summary)):
        (destination / name).write_text(json.dumps(content))
    return destination


def recompute_primary_analysis(protocol, selection, summary):
    """Write the primary analysis of the run again with evolve_update_rules, after its selection changed."""
    specification = protocol["primary_analysis"]
    result = evolve_update_rules.primary_analysis_result(
        specification,
        summary["comparison"][specification["comparison"]],
        selection["best_tuned_seed"]["rule"],
        selection["methods"],
    )
    summary["primary_analysis"] = json.loads(json.dumps(evolve_update_rules.json_ready(result)))


def split_table_row(line):
    return [cell.strip() for cell in line.strip().strip("|").split(" | ")]


def table_after(text, heading):
    """The rows of the first Markdown table after the line ``heading``, as dicts from column title to cell."""
    lines = text.splitlines()
    table_lines = []
    for line in lines[lines.index(heading) + 1 :]:
        if line.startswith("|"):
            table_lines.append(line)
        elif table_lines:
            break
    header = split_table_row(table_lines[0])
    return [dict(zip(header, split_table_row(line))) for line in table_lines[2:]]


def holm_by_definition(p_values):
    """Holm's step-down adjustment written out: the i-th smallest p-value times (m - i + 1), made monotone."""
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [0.0] * len(p_values)
    running_maximum = 0.0
    for rank, index in enumerate(order):
        running_maximum = max(running_maximum, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running_maximum
    return adjusted


def one_sided_sign_test_by_scipy(lower_count, count_not_below_zero):
    """P(at least ``lower_count`` lower task seeds) under Bin(n, 1/2), where n counts every task seed: the lower
    ones and the ``count_not_below_zero`` that are higher, equal or without a rule."""
    trial_count = lower_count + count_not_below_zero
    return 1.0 if trial_count == 0 else binomtest(lower_count, trial_count, 0.5, alternative="greater").pvalue


def every_string_in(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from every_string_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from every_string_in(item)


# --------------------------------------------------------------------------------------------------
# Which runs are refused
# --------------------------------------------------------------------------------------------------
def test_no_runs_are_refused():
    with pytest.raises(summarize.RunsRefused, match="no run was given"):
        summarize.check_runs([])


@pytest.mark.parametrize("missing_file_name", summarize.RUN_FILE_NAMES_READ)
def test_a_directory_without_one_of_the_three_run_files_is_refused(smallest_runs, tmp_path, missing_file_name):
    directory = copy_of_run(smallest_runs / "run_1", tmp_path / "run")
    (directory / missing_file_name).unlink()
    with pytest.raises(summarize.RunsRefused, match=f"holds no {missing_file_name}.*not the directory of a finished"):
        summarize.build_extract([directory])


@pytest.mark.parametrize("file_name", [evolve_update_rules.PROTOCOL_FILE_NAME, evolve_update_rules.SELECTION_FILE_NAME])
def test_a_directory_whose_summary_holds_another_protocol_or_selection_is_refused(smallest_runs, tmp_path, file_name):
    directory = copy_of_run(smallest_runs / "run_1", tmp_path / "run")
    content = json.loads((directory / file_name).read_text())
    content["task_seed" if file_name == evolve_update_rules.PROTOCOL_FILE_NAME else "selection_objective"] = "other"
    (directory / file_name).write_text(json.dumps(content))
    with pytest.raises(summarize.RunsRefused, match="the files come from different runs"):
        summarize.build_extract([directory])


def test_a_run_file_that_is_not_standard_json_is_refused(smallest_runs, tmp_path):
    directory = copy_of_run(smallest_runs / "run_1", tmp_path / "run")
    path = directory / evolve_update_rules.SELECTION_FILE_NAME
    path.write_text(path.read_text().replace('"selection_value": ', '"selection_value": NaN, "was": ', 1))
    with pytest.raises(summarize.RunsRefused, match="NaN, which is not standard JSON"):
        summarize.build_extract([directory])


def test_five_runs_listed_twice_are_refused_and_the_five_listed_once_are_five_task_seeds(smallest_runs, tmp_path):
    directories = [
        copy_of_run(smallest_runs / "run_1", tmp_path / f"run_{task_seed}", task_seed, task_seed)
        for task_seed in range(11, 16)
    ]
    with pytest.raises(summarize.RunsRefused, match="are one run listed twice"):
        summarize.build_extract(directories + directories)
    analysis = summarize.build_extract(directories)["analysis"]
    assert (analysis["task_seed_count"], analysis["run_count"]) == (5, 5)


def test_a_copy_of_a_run_in_another_directory_is_refused_as_the_same_run(smallest_runs, tmp_path):
    shutil.copytree(smallest_runs / "run_1", tmp_path / "copy_of_run_1")
    with pytest.raises(summarize.RunsRefused, match="are one run listed twice") as refusal:
        summarize.build_extract([smallest_runs / "run_1", tmp_path / "copy_of_run_1"])
    for directory in (smallest_runs / "run_1", tmp_path / "copy_of_run_1"):
        assert f"{directory}: task seed 1 (search seed 1)" in str(refusal.value)


def test_two_files_of_one_run_directory_are_the_same_run_listed_twice(smallest_runs):
    paths = [smallest_runs / "run_1" / evolve_update_rules.SUMMARY_FILE_NAME, smallest_runs / "run_1"]
    with pytest.raises(summarize.RunsRefused, match="are one run listed twice"):
        summarize.build_extract(paths)


@pytest.mark.parametrize(
    "entry, value",
    [
        ("score_field", "validation_area_log_ratio"),
        ("horizon_steps", 4),
        ("families", ["least_squares"]),
        ("level", 0.01),
        ("candidate", "constants_only"),
        ("claims", "the comparator of the second claim"),
    ],
)
def test_runs_with_different_primary_endpoints_are_refused_even_when_both_flags_are_given(
    smallest_runs, tmp_path, entry, value
):
    def change(protocol, selection, summary):
        if entry == "claims":
            protocol["primary_analysis"]["claims"][1]["comparator"] = "sgd"
        else:
            protocol["primary_analysis"][entry] = value

    directory = copy_of_run(smallest_runs / "run_2", tmp_path / "run_2", change=change)
    with pytest.raises(summarize.RunsRefused, match=f"different primary analyses(.|\n)*primary_analysis {entry}"):
        summarize.build_extract([smallest_runs / "run_1", directory], True, True)


def test_runs_whose_protocol_arguments_differ_are_refused_without_the_flag_and_listed_with_it(smallest_runs, tmp_path):
    def change(protocol, selection, summary):
        protocol["arguments"]["selection_candidates"] = 5

    directories = [smallest_runs / "run_1", copy_of_run(smallest_runs / "run_2", tmp_path / "run_2", change=change)]
    with pytest.raises(summarize.RunsRefused, match="--allow-differing-arguments allows it(.|\n)*selection_candidates"):
        summarize.build_extract(directories)
    extract = summarize.build_extract(directories, allow_differing_arguments=True)
    assert extract["analysis"]["differences"]["arguments"] == [
        {
            "entry": "selection_candidates",
            "values": [
                {"value": 1, "runs": ["task seed 1 (search seed 1)"]},
                {"value": 5, "runs": ["task seed 2 (search seed 2)"]},
            ],
        }
    ]
    assert "  - selection_candidates: 1 in task seed 1 (search seed 1); 5 in task seed 2 (search seed 2)" in (
        summarize.render_report(extract)
    )


ARGUMENTS_IN_WHICH_RUNS_MAY_DIFFER_BESIDE_THE_SEEDS = (
    "random_seed",
    "generations",
    "workers",
    "overwrite_output_dir",
    "output_directory_name",
    "config_file_name",
)


def test_the_arguments_that_do_not_define_the_protocol_are_the_two_seeds_and_six_arguments_of_a_run(smallest_runs):
    protocol, _, _ = summarize.read_run(smallest_runs / "run_1")
    expected_names = {"task_seed", "search_seed", *ARGUMENTS_IN_WHICH_RUNS_MAY_DIFFER_BESIDE_THE_SEEDS}
    assert set(summarize.ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL) == expected_names
    assert expected_names <= set(protocol["arguments"])


@pytest.mark.parametrize("argument_name", ARGUMENTS_IN_WHICH_RUNS_MAY_DIFFER_BESIDE_THE_SEEDS)
def test_runs_may_differ_in_the_arguments_that_do_not_define_the_protocol(smallest_runs, tmp_path, argument_name):
    def change(protocol, selection, summary):
        protocol["arguments"][argument_name] = "another value"

    directories = [smallest_runs / "run_1", copy_of_run(smallest_runs / "run_2", tmp_path / "run_2", change=change)]
    differences = summarize.build_extract(directories)["analysis"]["differences"]
    assert differences["arguments"] == [] and differences["code"] == []


@pytest.mark.parametrize(
    "entry",
    [
        "SHA-256 of update_rule_statistics.py",
        "SHA-256 of the NEAT config",
        "torch version",
        "neat_python_commit",
        "torch_cpu_capability",
        "environment variable MKL_CBWR",
        "cpu_instruction_set_flags",
    ],
)
def test_runs_whose_code_version_differs_are_refused_without_the_flag_and_listed_with_it(
    smallest_runs, tmp_path, entry
):
    def change(protocol, selection, summary):
        environment = protocol["environment"]
        if entry == "SHA-256 of update_rule_statistics.py":
            protocol["code"]["source_file_sha256"]["update_rule_statistics.py"] = "0" * 64
        elif entry == "SHA-256 of the NEAT config":
            protocol["code"]["config_file_sha256"] = "0" * 64
        elif entry == "torch version":
            environment["torch"] = "0.0.0"
        elif entry == "neat_python_commit":
            environment["neat_python_commit"] = "0" * 40
        elif entry == "torch_cpu_capability":
            environment["torch_cpu_capability"] = "a capability of the test"
        elif entry == "environment variable MKL_CBWR":
            environment["instruction_set_variables"]["MKL_CBWR"] = "a value of the test"
        else:
            environment["cpu_instruction_set_flags"] = ["a flag of the test"]

    directories = [smallest_runs / "run_1", copy_of_run(smallest_runs / "run_2", tmp_path / "run_2", change=change)]
    with pytest.raises(summarize.RunsRefused, match=f"--allow-differing-code allows it(.|\n)*{entry}"):
        summarize.build_extract(directories)
    extract = summarize.build_extract(directories, allow_differing_code=True)
    assert [difference["entry"] for difference in extract["analysis"]["differences"]["code"]] == [entry]
    assert f"  - {entry}: " in summarize.render_report(extract)


def test_a_rerun_of_one_seed_pair_at_another_code_version_is_a_second_run_of_the_task_seed(smallest_runs, tmp_path):
    def change(protocol, selection, summary):
        protocol["environment"]["torch"] = "0.0.0"

    directories = [smallest_runs / "run_1", copy_of_run(smallest_runs / "run_1", tmp_path / "rerun", change=change)]
    with pytest.raises(summarize.RunsRefused, match="--allow-differing-code allows it"):
        summarize.build_extract(directories)
    extract = summarize.build_extract(directories, allow_differing_code=True)
    assert [difference["entry"] for difference in extract["analysis"]["differences"]["code"]] == ["torch version"]
    for claim in extract["analysis"]["primary_claims"].values():
        for statistics in claim["by_family"].values():
            assert (statistics["task_seed_count"], statistics["run_count"]) == (1, 2)


def test_a_run_whose_code_changed_while_it_ran_is_refused_without_the_flag(smallest_runs, tmp_path):
    def change(protocol, selection, summary):
        summary["code_changed_during_run"] = True
        summary["code_differences"] = ["update_rule_statistics.py"]

    directories = [smallest_runs / "run_1", copy_of_run(smallest_runs / "run_2", tmp_path / "run_2", change=change)]
    with pytest.raises(summarize.RunsRefused, match="the code changed while these runs ran: .*run_2"):
        summarize.build_extract(directories)
    extract = summarize.build_extract(directories, allow_differing_code=True)
    assert extract["analysis"]["differences"]["runs_whose_code_changed_during_the_run"] == [
        "task seed 2 (search seed 2)"
    ]
    assert "  - the code changed while these runs ran: task seed 2 (search seed 2)" in summarize.render_report(extract)


def test_commits_changed_files_platforms_and_thread_counts_are_listed_but_do_not_refuse_runs(smallest_runs, tmp_path):
    # The runs of the fixture record the git state of the working tree that runs the tests, which may have
    # changed files of its own; the first run is given a clean tree so that the second run's change is a difference.
    def record_a_clean_tree(protocol, selection, summary):
        protocol["code"]["git_changed_tracked_files"] = []

    def change(protocol, selection, summary):
        protocol["code"]["git_commit"] = "0" * 40
        protocol["code"]["git_changed_tracked_files"] = ["README.md"]
        protocol["environment"]["platform"] = "another platform"
        protocol["environment"]["cpu_model"] = "another processor"
        protocol["environment"]["thread_count_variables"]["OMP_NUM_THREADS"] = "a value of the test"

    directories = [
        copy_of_run(smallest_runs / "run_1", tmp_path / "run_1", change=record_a_clean_tree),
        copy_of_run(smallest_runs / "run_2", tmp_path / "run_2", change=change),
    ]
    extract = summarize.build_extract(directories)
    listed_entries = [difference["entry"] for difference in extract["analysis"]["differences"]["listed_only"]]
    assert listed_entries == [
        "git commit",
        "changed tracked files",
        "platform",
        "cpu_model",
        "environment variable OMP_NUM_THREADS",
    ]
    assert "do not decide their code (listed, not compared)" in summarize.render_report(extract)


def on_another_processor(protocol, selection, summary):
    """The files of the run as a run on a processor with other instruction sets would have written them."""
    protocol["environment"]["torch_cpu_capability"] = "a capability of another processor"
    protocol["environment"]["cpu_instruction_set_flags"] = ["a flag of another processor"]
    protocol["environment"]["cpu_model"] = "another processor"


PROCESSOR_LINE = (
    "- The entries of the processor, torch_cpu_capability and cpu_instruction_set_flags, are listed, not compared:"
    " --allow-differing-processors was given."
)


def test_runs_that_differ_only_in_the_processor_are_refused_without_the_processor_flag_and_listed_with_it(
    smallest_runs, tmp_path
):
    directories = [
        smallest_runs / "run_1",
        copy_of_run(smallest_runs / "run_2", tmp_path / "run_2", change=on_another_processor),
    ]
    with pytest.raises(summarize.RunsRefused, match="--allow-differing-code allows it(.|\n)*torch_cpu_capability"):
        summarize.build_extract(directories)
    extract = summarize.build_extract(directories, allow_differing_processors=True)
    assert extract["allowed_differences"] == {"arguments": False, "code": False, "processors": True}
    differences = extract["analysis"]["differences"]
    assert differences["code"] == []
    values_by_entry = {difference["entry"]: difference["values"] for difference in differences["listed_only"]}
    assert list(values_by_entry) == ["torch_cpu_capability", "cpu_instruction_set_flags", "cpu_model"]
    assert values_by_entry["cpu_instruction_set_flags"][1] == {
        "value": ["a flag of another processor"],
        "runs": ["task seed 2 (search seed 2)"],
    }
    report_lines = summarize.render_report(extract).splitlines()
    assert PROCESSOR_LINE in report_lines
    listed_line = '; "a capability of another processor" in task seed 2 (search seed 2)'
    assert any(line.startswith("  - torch_cpu_capability: ") and line.endswith(listed_line) for line in report_lines)
    without_the_flag = summarize.build_extract([smallest_runs / "run_1", smallest_runs / "run_2"])
    assert PROCESSOR_LINE not in summarize.render_report(without_the_flag).splitlines()


@pytest.mark.parametrize(
    "entry",
    ["SHA-256 of update_rule_statistics.py", "neat_python_commit", "torch_blas_info", "environment variable MKL_CBWR"],
)
def test_with_the_processor_flag_runs_that_differ_in_another_entry_of_the_code_version_are_still_refused(
    smallest_runs, tmp_path, entry
):
    def change(protocol, selection, summary):
        on_another_processor(protocol, selection, summary)
        if entry == "SHA-256 of update_rule_statistics.py":
            protocol["code"]["source_file_sha256"]["update_rule_statistics.py"] = "0" * 64
        elif entry == "environment variable MKL_CBWR":
            protocol["environment"]["instruction_set_variables"]["MKL_CBWR"] = "a value of the test"
        else:
            protocol["environment"][entry] = "a value of the test"

    directories = [smallest_runs / "run_1", copy_of_run(smallest_runs / "run_2", tmp_path / "run_2", change=change)]
    with pytest.raises(summarize.RunsRefused, match="--allow-differing-code allows it") as refusal:
        summarize.build_extract(directories, allow_differing_processors=True)
    # the refusal names the entry alone, not the entries of the processor
    assert [line.split(":")[0] for line in str(refusal.value).splitlines()[1:]] == [entry]
    # --allow-differing-code still lifts the whole code version
    extract = summarize.build_extract(directories, allow_differing_code=True, allow_differing_processors=True)
    assert [difference["entry"] for difference in extract["analysis"]["differences"]["code"]] == [entry]


def test_with_the_processor_flag_a_run_and_its_copy_on_another_processor_are_one_run_listed_twice(
    smallest_runs, tmp_path
):
    directories = [
        smallest_runs / "run_1",
        copy_of_run(smallest_runs / "run_1", tmp_path / "on_another_processor", change=on_another_processor),
    ]
    with pytest.raises(summarize.RunsRefused, match="--allow-differing-code allows it"):
        summarize.build_extract(directories)
    with pytest.raises(summarize.RunsRefused, match="are one run listed twice"):
        summarize.build_extract(directories, allow_differing_processors=True)


def test_the_extract_stores_the_processor_flag_and_from_extract_applies_it_again(smallest_runs, tmp_path):
    directories = [
        str(smallest_runs / "run_1"),
        str(copy_of_run(smallest_runs / "run_2", tmp_path / "run_2", change=on_another_processor)),
    ]
    summarize.main(
        directories
        + ["--allow-differing-processors", "--extract-output", str(tmp_path / "a.json")]
        + ["--report-output", str(tmp_path / "a.md")]
    )
    summarize.main(["--from-extract", str(tmp_path / "a.json"), "--report-output", str(tmp_path / "b.md")])
    assert (tmp_path / "a.md").read_text() == (tmp_path / "b.md").read_text()
    assert PROCESSOR_LINE in (tmp_path / "b.md").read_text().splitlines()
    extract = summarize.load_extract(tmp_path / "a.json")
    assert extract["allowed_differences"]["processors"] is True
    # an extract of the format before the flag, which does not store it, is refused
    earlier = copy.deepcopy(extract)
    earlier["format"] = "extract of scripts/summarize_update_rule_runs.py, version 3"
    del earlier["allowed_differences"]["processors"]
    summarize.write_extract(tmp_path / "version_3.json", earlier)
    with pytest.raises(summarize.RunsRefused, match="is not an extract of this script"):
        summarize.load_extract(tmp_path / "version_3.json")
    # an extract of this format without the flag was edited
    earlier["format"] = summarize.EXTRACT_FORMAT
    summarize.write_extract(tmp_path / "without_the_flag.json", earlier)
    with pytest.raises(summarize.RunsRefused, match="allowed_differences does not hold the flags .* was edited"):
        summarize.load_extract(tmp_path / "without_the_flag.json")
    # stored without the flag, the runs are refused again
    extract["allowed_differences"]["processors"] = False
    summarize.write_extract(tmp_path / "edited.json", extract)
    with pytest.raises(summarize.RunsRefused, match="--allow-differing-code allows it(.|\n)*torch_cpu_capability"):
        summarize.load_extract(tmp_path / "edited.json")


# --------------------------------------------------------------------------------------------------
# The primary analysis over task seeds
# --------------------------------------------------------------------------------------------------
def test_five_search_seeds_on_one_task_seed_enter_as_one_task_seed_with_their_mean(smallest_run_record):
    estimates = [-0.5, -0.25, 0.25, -1.0, 0.5]
    runs = [
        synthetic_run(smallest_run_record, 7, search_seed, estimate)
        for search_seed, estimate in enumerate(estimates, start=1)
    ]
    extract = combined(runs)
    analysis = extract["analysis"]
    assert (analysis["task_seed_count"], analysis["run_count"]) == (1, 5)
    assert analysis["search_seeds_by_task_seed"] == {"7": [1, 2, 3, 4, 5]}
    for claim in analysis["primary_claims"].values():
        for statistics in claim["by_family"].values():
            assert statistics["value_by_task_seed"] == {"7": math.fsum(estimates) / 5}
            assert statistics["median"] == pytest.approx(-0.2, abs=1e-15)
            counts = [statistics[f"{kind}_count"] for kind in ("lower", "higher", "equal", "without_a_rule")]
            assert counts == [1, 0, 0, 0]
            assert statistics["one_sided_sign_test_p_value"] == 0.5
            assert (statistics["task_seed_count"], statistics["run_count"]) == (1, 5)
    assert "- Runs: 5, of 1 task seed: 7 (search seeds 1, 2, 3, 4 and 5)." in summarize.render_report(extract)


def test_a_task_seed_with_one_run_without_a_rule_is_without_a_rule_whatever_its_other_runs_give():
    assert summarize.values_by_task_seed([(10, None), (10, 0.3), (11, 0.2)]) == {10: None, 11: 0.2}
    assert summarize.values_by_task_seed([(10, 0.3), (10, None)]) == {10: None}
    assert summarize.values_by_task_seed([(10, 0.3), (10, 0.1)]) == {10: pytest.approx(0.2)}


def test_task_seeds_weigh_the_same_whatever_their_number_of_runs(smallest_run_record):
    runs = [synthetic_run(smallest_run_record, 1, search_seed, -3.0) for search_seed in (1, 2, 3)]
    runs += [synthetic_run(smallest_run_record, 2, estimate=1.0), synthetic_run(smallest_run_record, 3, estimate=2.0)]
    statistics = combined(runs)["analysis"]["primary_claims"][BEST_TUNED_SEED_CLAIM]["by_family"]["least_squares"]
    # the median over the five runs would be -3
    assert statistics["median"] == 1.0
    assert (statistics["lower_count"], statistics["higher_count"], statistics["task_seed_count"]) == (1, 2, 3)


def test_a_run_without_the_candidate_counts_as_without_a_rule_and_as_higher_in_the_sign_test(
    smallest_runs, smallest_run_record
):
    run_without_the_candidate = record_of(smallest_runs / "run_3")
    assert run_without_the_candidate["primary"]["available"] is False
    runs = [synthetic_run(smallest_run_record, task_seed, estimate=-1.0) for task_seed in (1, 2)]
    runs.append(run_without_the_candidate)
    with pytest.raises(summarize.RunsRefused, match="search_modes"):
        combined(runs)
    extract = combined(runs, allow_differing_arguments=True)
    for claim in extract["analysis"]["primary_claims"].values():
        for statistics in claim["by_family"].values():
            counts = [statistics[f"{kind}_count"] for kind in ("lower", "higher", "equal", "without_a_rule")]
            assert counts == [2, 0, 0, 1]
            # two lower and one counted as higher; leaving the run out would give 0.25
            assert statistics["one_sided_sign_test_p_value"] == 0.5
            assert statistics["one_sided_sign_test_p_value"] == pytest.approx(one_sided_sign_test_by_scipy(2, 1))
            assert statistics["median"] == -1.0
    by_family_rows = table_after(summarize.render_report(extract), "### By training family over task seeds")
    assert {row["median over task seeds"] for row in by_family_rows} == {"-1 (over the 2 of 3 task seeds with a value)"}
    per_run_rows = table_after(summarize.render_report(extract), "### Per run")
    rows_of_task_seed_3 = [row for row in per_run_rows if row["task seed"] == "3"]
    assert len(rows_of_task_seed_3) == 4
    for row in rows_of_task_seed_3:
        assert row["number used for the task seed"] == "none (without a rule)"
        assert row["notes"] == f"without a rule: {run_without_the_candidate['primary']['reason']}"


def test_a_failed_candidate_selection_counts_as_without_a_rule_and_is_reported_as_a_failed_selection(
    smallest_runs, tmp_path
):
    def fail_the_selection_of_the_candidate(protocol, selection, summary):
        selection["methods"][evolve_update_rules.PRIMARY_CANDIDATE]["no_candidate_valid"] = True
        recompute_primary_analysis(protocol, selection, summary)

    directory = copy_of_run(smallest_runs / "run_1", tmp_path / "run_1", change=fail_the_selection_of_the_candidate)
    assert summarize.read_run(directory)[2]["primary_analysis"]["candidate_valid_on_selection_problems"] is False
    extract = summarize.build_extract([directory, smallest_runs / "run_2"])
    for claim in extract["analysis"]["primary_claims"].values():
        for statistics in claim["by_family"].values():
            assert statistics["value_by_task_seed"]["1"] is None and statistics["without_a_rule_count"] == 1
    for table_rows in extract["analysis"]["secondary_tables"].values():
        for row in table_rows:
            if row["candidate"] == evolve_update_rules.PRIMARY_CANDIDATE:
                assert row["value_by_task_seed"]["1"] is None
    for row in table_after(summarize.render_report(extract), "### Per run"):
        if row["task seed"] == "1":
            assert row["number used for the task seed"] == "none (without a rule)"
            assert row["notes"].startswith(f"without a rule: {summarize.failed_selection_reason('evolved')}")


def test_equal_task_seeds_are_counted_apart_and_count_as_higher_in_the_sign_test(smallest_run_record):
    runs = runs_with_task_seed_values(smallest_run_record, [0.0, 0.0, -1.0, -2.0, 3.0, -4.0])
    statistics = combined(runs)["analysis"]["primary_claims"][CONSTANTS_ONLY_CLAIM]["by_family"]["least_squares"]
    assert counts_of(statistics) == [3, 1, 2, 0]
    # three lower of the six task seeds: 42/64; leaving the two equal ones out would give 5/16 and counting them as
    # lower 7/64
    assert statistics["one_sided_sign_test_p_value"] == 42 / 64 == pytest.approx(one_sided_sign_test_by_scipy(3, 3))
    assert statistics["median"] == -0.5


@pytest.mark.parametrize("value_of_the_seventh_task_seed", [0.0, 1.0, None])
def test_a_task_seed_that_is_not_below_zero_counts_against_the_claim_whether_equal_higher_or_without_a_rule(
    smallest_run_record, value_of_the_seventh_task_seed
):
    """Six of seven task seeds lower: the exact one-sided binomial test over the seven gives 8/128, and Holm's
    adjustment of the two equal claim p-values 16/128, so no claim holds at 0.05. Leaving an equal task seed out
    would give 1/64 and an adjusted 1/32, so both claims would hold; counting it as lower would give 1/128."""
    runs = runs_with_task_seed_values(smallest_run_record, [-1.0] * 6 + [value_of_the_seventh_task_seed])
    extract = combined(runs)
    for claim in extract["analysis"]["primary_claims"].values():
        for statistics in claim["by_family"].values():
            assert statistics["one_sided_sign_test_p_value"] == 8 / 128
            assert statistics["one_sided_sign_test_p_value"] == pytest.approx(one_sided_sign_test_by_scipy(6, 1))
        assert (claim["claim_p_value"], claim["holm_adjusted_p_value"]) == (8 / 128, 16 / 128)
        assert claim["holds_at_level"] is False
    expected_counts_cell = {0.0: "6 / 0 / 1 / 0 of 7", 1.0: "6 / 1 / 0 / 0 of 7", None: "6 / 0 / 0 / 1 of 7"}
    rows = table_after(summarize.render_report(extract), "### By training family over task seeds")
    assert {row["lower / higher / equal / without a rule, of N task seeds"] for row in rows} == {
        expected_counts_cell[value_of_the_seventh_task_seed]
    }
    assert {
        row["holds at 0.05"] for row in table_after(summarize.render_report(extract), "### Claims over task seeds")
    } == {"no"}


def without_a_rule_in_claim(run, claim_name):
    """``run`` as if the comparator of one claim had not been run: the run is without a rule in that claim only."""
    claim = run["primary"]["claims"][claim_name]
    claim.update(available=False, reason="the comparator was not run", by_family=None)
    return run


@pytest.mark.parametrize("other_claim_value", [-1.0, 1.0])
@pytest.mark.parametrize("lower_count", range(21))
def test_with_20_task_seeds_a_claim_holds_exactly_when_15_or_more_are_lower_in_every_family(
    smallest_run_record, lower_count, other_claim_value
):
    """The task seeds that are not lower are equal, higher or without a rule in turn, and each counts against the
    claim. 15 of 20 give 21700/1048576 = 0.0207 in each family, Holm-adjusted at most 0.0414 whether the other
    claim is lower in all 20 task seeds or in none; 14 of 20 give 60460/1048576 = 0.0577. The synthetic task seeds
    are 101 to 120."""
    values_not_lower = itertools.islice(itertools.cycle([0.0, 1.0, None]), 20 - lower_count)
    values = [-1.0] * lower_count + list(values_not_lower)
    families = smallest_run_record["primary_analysis"]["families"]
    runs = []
    for task_seed, value in enumerate(values, start=101):
        estimate = {
            BEST_TUNED_SEED_CLAIM: {family: 0.0 if value is None else value for family in families},
            CONSTANTS_ONLY_CLAIM: {family: other_claim_value for family in families},
        }
        run = synthetic_run(smallest_run_record, task_seed, estimate=estimate)
        runs.append(without_a_rule_in_claim(run, BEST_TUNED_SEED_CLAIM) if value is None else run)
    claims = combined(runs)["analysis"]["primary_claims"]
    claim = claims[BEST_TUNED_SEED_CLAIM]
    for statistics in claim["by_family"].values():
        assert statistics["lower_count"] == lower_count and statistics["task_seed_count"] == 20
        assert statistics["one_sided_sign_test_p_value"] == pytest.approx(
            one_sided_sign_test_by_scipy(lower_count, 20 - lower_count), rel=1e-12, abs=0.0
        )
    if lower_count == 15:
        assert claim["claim_p_value"] == 21700 / 1048576 and claim["holm_adjusted_p_value"] <= 2 * 21700 / 1048576
    if lower_count == 14:
        assert claim["claim_p_value"] == 60460 / 1048576
    assert claim["holds_at_level"] is (lower_count >= 15)
    assert claims[CONSTANTS_ONLY_CLAIM]["holds_at_level"] is (other_claim_value < 0.0)


@pytest.mark.parametrize(
    "lower_count_by_family, holds",
    [((15, 15), True), ((15, 14), False), ((14, 15), False), ((20, 15), True), ((14, 20), False)],
)
def test_with_20_task_seeds_a_claim_fails_when_one_of_its_families_has_fewer_than_15_lower(
    smallest_run_record, lower_count_by_family, holds
):
    """The claim p-value is the largest over the families, so the family with fewer lower task seeds decides:
    14 of 20 lower give 60460/1048576 = 0.0577 whatever the other family gives. The other claim is lower in all 20
    task seeds, so Holm's adjustment leaves the claim p-value as it is."""
    families = smallest_run_record["primary_analysis"]["families"]
    runs = []
    for index in range(1, 21):
        estimate = {
            BEST_TUNED_SEED_CLAIM: {
                family: -1.0 if index <= lower_count else 1.0
                for family, lower_count in zip(families, lower_count_by_family)
            },
            CONSTANTS_ONLY_CLAIM: {family: -1.0 for family in families},
        }
        runs.append(synthetic_run(smallest_run_record, 100 + index, estimate=estimate))
    claim = combined(runs)["analysis"]["primary_claims"][BEST_TUNED_SEED_CLAIM]
    p_value_by_lower_count = {14: 60460 / 1048576, 15: 21700 / 1048576, 20: 1 / 1048576}
    assert claim["claim_p_value"] == max(p_value_by_lower_count[count] for count in lower_count_by_family)
    assert claim["holm_adjusted_p_value"] == claim["claim_p_value"]
    assert claim["holds_at_level"] is holds


def test_an_equal_task_seed_counts_as_higher_in_every_secondary_row_too(small_run_record):
    """Every row of every secondary table: six of seven task seeds lower and one equal gives 8/128, as in the
    primary analysis; leaving the equal task seed out would give 1/64."""
    runs = []
    for task_seed in range(1, 8):
        run = synthetic_run(small_run_record, task_seed, estimate=-1.0)
        for row in run["secondary_rows"]:
            row["hodges_lehmann_estimate"] = 0.0 if task_seed == 7 else -1.0
        runs.append(run)
    extract = combined(runs)
    for table_name, rows in extract["analysis"]["secondary_tables"].items():
        assert rows, table_name
        for row in rows:
            assert counts_of(row) == [6, 0, 1, 0], row
            assert row["one_sided_sign_test_p_value"] == 8 / 128
            assert row["one_sided_sign_test_p_value"] == pytest.approx(one_sided_sign_test_by_scipy(6, 1))
    assert (
        "the median over task seeds and the one-sided sign test in which a task seed that is equal or without a rule"
        " counts as higher." in summarize.render_report(extract)
    )


@pytest.mark.parametrize(
    "lower_count, higher_count, equal_count, without_a_rule_count",
    [(6, 0, 0, 0), (5, 1, 0, 0), (3, 1, 2, 0), (2, 0, 1, 1), (0, 3, 0, 2), (4, 4, 1, 1), (0, 0, 3, 0), (7, 1, 0, 2)],
)
def test_the_one_sided_sign_test_over_task_seeds_equals_scipy_binomtest(
    smallest_run_record, lower_count, higher_count, equal_count, without_a_rule_count
):
    values = [-1.0 - index for index in range(lower_count)] + [0.5 + index for index in range(higher_count)]
    values += [0.0] * equal_count + [None] * without_a_rule_count
    analysis = combined(runs_with_task_seed_values(smallest_run_record, values))["analysis"]
    expected = one_sided_sign_test_by_scipy(lower_count, higher_count + equal_count + without_a_rule_count)
    for claim in analysis["primary_claims"].values():
        for statistics in claim["by_family"].values():
            assert statistics["one_sided_sign_test_p_value"] == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("value_count", range(1, 11))
def test_the_median_over_task_seeds_and_its_interval_equal_a_brute_force_over_order_statistics(
    smallest_run_record, value_count
):
    values = [(-1.0) ** index * (index + 0.5) for index in range(value_count)]
    statistics = combined(runs_with_task_seed_values(smallest_run_record, values + [None]))["analysis"]
    statistics = statistics["primary_claims"][BEST_TUNED_SEED_CLAIM]["by_family"]["teacher_student_streaming"]
    sorted_values = sorted(values)
    middle = value_count // 2
    expected_median = (
        sorted_values[middle] if value_count % 2 else (sorted_values[middle - 1] + sorted_values[middle]) / 2
    )
    # every pattern of which values lie below the median of the distribution is equally likely; the interval
    # from the c-th smallest to the c-th largest value covers it when at least c values lie below and c above
    patterns = list(itertools.product((False, True), repeat=value_count))
    expected_interval = expected_confidence = None
    for rank in range(1, middle + 1):
        covering = sum(1 for pattern in patterns if rank <= sum(pattern) <= value_count - rank)
        if covering / len(patterns) >= 0.95:
            expected_interval = [sorted_values[rank - 1], sorted_values[-rank]]
            expected_confidence = covering / len(patterns)
    assert statistics["median"] == expected_median
    assert statistics["interval"] == expected_interval
    assert statistics["achieved_confidence"] == expected_confidence
    assert (statistics["interval"] is None) == (value_count < 6)


def test_no_interval_is_given_below_six_task_seeds_and_from_six_on_its_achieved_level_is_printed(smallest_run_record):
    for values, expected_cell in (
        ([-1.0, -2.0, -3.0, -4.0, -5.0], "none: fewer than 6 task seeds with a value"),
        ([-1.0, -2.0, -3.0, -4.0, -5.0, -6.0], "[-6, -1] at 0.969"),
        ([-1.0, -2.0, -3.0, -4.0, -5.0, None], "none: fewer than 6 task seeds with a value"),
    ):
        extract = combined(runs_with_task_seed_values(smallest_run_record, values))
        rows = table_after(summarize.render_report(extract), "### By training family over task seeds")
        assert {row["two-sided interval (achieved confidence)"] for row in rows} == {expected_cell}


def test_the_claim_p_value_is_the_largest_over_the_families_and_holm_adjusts_the_two_claims(smallest_run_record):
    # per task seed: claim -> family -> estimate; six task seeds
    lower_in = {
        BEST_TUNED_SEED_CLAIM: {"teacher_student_streaming": 6, "least_squares": 5},
        CONSTANTS_ONLY_CLAIM: {"teacher_student_streaming": 4, "least_squares": 6},
    }
    runs = []
    for task_seed in range(1, 7):
        estimate = {
            claim_name: {family: (-1.0 if task_seed <= count else 1.0) for family, count in counts.items()}
            for claim_name, counts in lower_in.items()
        }
        runs.append(synthetic_run(smallest_run_record, task_seed, estimate=estimate))
    extract = combined(runs)
    claims = extract["analysis"]["primary_claims"]
    family_p_values = {
        claim_name: {family: one_sided_sign_test_by_scipy(count, 6 - count) for family, count in counts.items()}
        for claim_name, counts in lower_in.items()
    }
    claim_p_values = [max(family_p_values[claim_name].values()) for claim_name in claims]
    assert claim_p_values == pytest.approx([7 / 64, 22 / 64])
    for claim_name, claim_p_value, adjusted_p_value in zip(claims, claim_p_values, holm_by_definition(claim_p_values)):
        assert claims[claim_name]["claim_p_value"] == pytest.approx(claim_p_value)
        assert claims[claim_name]["holm_adjusted_p_value"] == pytest.approx(adjusted_p_value)
        assert claims[claim_name]["holds_at_level"] is False
    rows = table_after(summarize.render_report(extract), "### Claims over task seeds")
    assert [row["claim p-value (largest over the families)"] for row in rows] == ["0.1094", "0.3438"]
    assert [row["Holm-adjusted over the 2 claims"] for row in rows] == ["0.2188", "0.3438"]


def test_a_claim_can_hold_at_level_five_percent_only_from_six_task_seeds_on(smallest_run_record):
    assert summarize.smallest_task_seed_count_for_a_claim(0.05, 2) == 6
    for task_seed_count, expected_adjusted_p_value, expected_holds in ((5, 1 / 16, False), (6, 1 / 32, True)):
        extract = combined(runs_with_task_seed_values(smallest_run_record, [-1.0] * task_seed_count))
        for claim in extract["analysis"]["primary_claims"].values():
            assert claim["claim_p_value"] == 2.0**-task_seed_count
            assert claim["holm_adjusted_p_value"] == expected_adjusted_p_value
            assert claim["holds_at_level"] is expected_holds
        sentence_end = "so no claim can hold with these runs"
        assert (sentence_end in summarize.render_report(extract)) is (not expected_holds)


@pytest.mark.parametrize("level, claim_count", [(0.25, 1), (0.125, 2), (0.05, 2), (0.3, 3), (0.5, 1)])
def test_the_smallest_task_seed_count_for_a_claim_reaches_the_level_and_one_task_seed_fewer_does_not(
    level, claim_count
):
    """With every task seed lower, the one-sided sign test gives its smallest p-value, and Holm's adjustment
    multiplies the smallest of ``claim_count`` p-values by ``claim_count``; a level that is reached exactly
    counts as reached."""

    def smallest_holm_adjusted_p_value(task_seed_count):
        all_lower = binomtest(task_seed_count, task_seed_count, 0.5, alternative="greater").pvalue
        return min(1.0, claim_count * all_lower)

    task_seed_count = summarize.smallest_task_seed_count_for_a_claim(level, claim_count)
    assert smallest_holm_adjusted_p_value(task_seed_count) <= level
    assert task_seed_count == 1 or smallest_holm_adjusted_p_value(task_seed_count - 1) > level


@pytest.mark.parametrize("task_seed_count", range(1, 7))
def test_the_smallest_reachable_p_values_equal_a_brute_force_over_all_patterns_of_task_seeds(
    smallest_run_record, task_seed_count
):
    analysis = combined(runs_with_task_seed_values(smallest_run_record, [1.0] * task_seed_count))["analysis"]
    one_sided_p_values = set()
    for pattern in itertools.product((-1.0, 1.0, 0.0, None), repeat=task_seed_count):
        task_seed_values = dict(enumerate(pattern))
        statistics = summarize.statistics_over_task_seeds(task_seed_values, task_seed_count)
        one_sided_p_values.add(statistics["one_sided_sign_test_p_value"])
    smallest_holm_adjusted = min(
        min(holm_by_definition([first, second])) for first in one_sided_p_values for second in one_sided_p_values
    )
    assert analysis["smallest_one_sided_sign_test_p_value"] == min(one_sided_p_values) == 2.0**-task_seed_count
    assert analysis["smallest_holm_adjusted_claim_p_value"] == pytest.approx(smallest_holm_adjusted)
    assert analysis["smallest_task_seed_count_for_a_claim_at_the_level"] == 6
    assert analysis["smallest_task_seed_count_for_an_interval"] == 6


def test_failure_counts_beside_the_estimates_are_summed_over_the_runs(smallest_runs, smallest_run_record):
    counts_of_runs = [
        {"candidate_diverged_problem_count": 1, "candidate_problem_count_ending_above_initial_validation_loss": 2},
        {"comparator_diverged_problem_count": 2, "comparator_problem_count_ending_above_initial_validation_loss": 3},
    ]
    counts_of_runs[0].update(
        comparator_diverged_problem_count=0,
        comparator_problem_count_ending_above_initial_validation_loss=1,
        discordant_count_candidate_ends_above_initial=1,
        discordant_count_comparator_ends_above_initial=0,
    )
    counts_of_runs[1].update(
        candidate_diverged_problem_count=0,
        candidate_problem_count_ending_above_initial_validation_loss=1,
        discordant_count_candidate_ends_above_initial=0,
        discordant_count_comparator_ends_above_initial=2,
    )
    runs = []
    for task_seed, counts in enumerate(counts_of_runs, start=1):
        run = synthetic_run(smallest_run_record, task_seed, estimate=-1.0)
        for claim in run["primary"]["claims"].values():
            for family_record in claim["by_family"].values():
                family_record.update(counts, problem_count=3)
        runs.append(run)
    # a run without the candidate has no counts and is not one of the runs behind them
    run_without_the_candidate = synthetic_run(smallest_run_record, 3)
    run_without_the_candidate["primary"] = record_of(smallest_runs / "run_3")["primary"]
    assert all(claim["by_family"] is None for claim in run_without_the_candidate["primary"]["claims"].values())
    runs.append(run_without_the_candidate)
    extract = combined(runs)
    for claim in extract["analysis"]["primary_claims"].values():
        for statistics in claim["by_family"].values():
            assert statistics["failure_counts"] == {
                "run_count": 2,
                "problem_count": 6,
                "candidate_diverged_problem_count": 1,
                "candidate_problem_count_ending_above_initial_validation_loss": 3,
                "comparator_diverged_problem_count": 2,
                "comparator_problem_count_ending_above_initial_validation_loss": 4,
                "discordant_count_candidate_ends_above_initial": 1,
                "discordant_count_comparator_ends_above_initial": 2,
            }
    rows = table_after(summarize.render_report(extract), "### By training family over task seeds")
    assert {row["failure counts of the held-out problems behind the numbers"] for row in rows} == {
        "6 problems of 2 runs; diverged: candidate 1, comparator 2; ended above the initial validation loss:"
        " candidate 3, comparator 4, only the candidate 1, only the comparator 2"
    }


def test_failure_counts_and_the_table_of_the_runs_leave_out_the_numbers_that_no_task_seed_value_uses(
    smallest_run_record,
):
    """Task seed 1 has a run with a number and a run whose selection failed, so it is without a rule; task seed 2
    has one run with a number. Only the run of task seed 2 is behind the numbers, and the table of the runs says
    that the number of the other run of task seed 1 is not used and which run has none."""
    runs = [
        synthetic_run(smallest_run_record, 1, 1, estimate=-1.0),
        with_failed_selection(synthetic_run(smallest_run_record, 1, 2, estimate=-2.0)),
        synthetic_run(smallest_run_record, 2, 2, estimate=-3.0),
    ]
    for run, problem_count in zip(runs, (5, 7, 11)):
        for claim in run["primary"]["claims"].values():
            for family_record in claim["by_family"].values():
                family_record["problem_count"] = problem_count
    extract = combined(runs)
    for claim in extract["analysis"]["primary_claims"].values():
        for statistics in claim["by_family"].values():
            assert statistics["value_by_task_seed"] == {"1": None, "2": -3.0}
            assert (statistics["failure_counts"]["run_count"], statistics["failure_counts"]["problem_count"]) == (1, 11)
    report = summarize.render_report(extract)
    by_family_rows = table_after(report, "### By training family over task seeds")
    assert {
        row["failure counts of the held-out problems behind the numbers"].split(";")[0] for row in by_family_rows
    } == {"11 problems of 1 run"}
    cells_and_notes_about_the_number = {}
    for row in table_after(report, "### Per run"):
        notes_about_the_number = tuple(
            note for note in row["notes"].split("; ") if note.startswith(("number not used", "without a rule"))
        )
        cells_and_notes_about_the_number.setdefault((row["task seed"], row["search seed"]), set()).add(
            (row["number used for the task seed"], notes_about_the_number)
        )
    assert cells_and_notes_about_the_number == {
        ("1", "1"): {
            (
                "not used (the task seed is without a rule)",
                ("number not used: the run of task seed 1 with search seed 2 has no number",),
            )
        },
        ("1", "2"): {("none (without a rule)", (f"without a rule: {summarize.failed_selection_reason('evolved')}",))},
        ("2", "2"): {(summarize.format_estimate(-3.0), ())},
    }


def test_failure_counts_and_validity_marks_of_a_run_keep_the_role_of_their_rule(smallest_runs, tmp_path):
    """In least_squares the candidate ends above its initial validation loss on the held-out problem, the best
    tuned seed diverges on it and is not valid before held-out scoring; in teacher_student_streaming the
    constants_only rule is not valid. Each count and mark stays with its rule, and a row is marked when either of
    its two rules is not valid."""
    best_tuned_seed = summarize.read_run(smallest_runs / "run_1")[1]["best_tuned_seed"]["rule"]
    marked_rule_by_family = {"least_squares": best_tuned_seed, "teacher_student_streaming": "constants_only"}

    def change(protocol, selection, summary):
        specification = protocol["primary_analysis"]
        rule_rows = summary["comparison"][specification["comparison"]]["rules"]
        candidate_row = rule_rows[specification["candidate"]]["by_family"]["least_squares"]
        candidate_row.update(diverged_problem_count=0, problem_count_ending_above_initial_validation_loss=1)
        best_tuned_seed_row = rule_rows[best_tuned_seed]["by_family"]["least_squares"]
        best_tuned_seed_row.update(diverged_problem_count=1, problem_count_ending_above_initial_validation_loss=0)
        for family, rule in marked_rule_by_family.items():
            rule_rows[rule]["by_family"][family]["valid_before_held_out_scoring"] = False

    run = record_of(copy_of_run(smallest_runs / "run_1", tmp_path / "run", change=change))
    record = run["primary"]["claims"][BEST_TUNED_SEED_CLAIM]["by_family"]["least_squares"]
    assert {key: record[key] for key in summarize.FAILURE_COUNT_KEYS[1:5]} == {
        "candidate_diverged_problem_count": 0,
        "candidate_problem_count_ending_above_initial_validation_loss": 1,
        "comparator_diverged_problem_count": 1,
        "comparator_problem_count_ending_above_initial_validation_loss": 0,
    }
    for claim_name, claim in run["primary"]["claims"].items():
        for family, family_record in claim["by_family"].items():
            assert family_record["candidate_valid_before_held_out_scoring"] is True, (claim_name, family)
            comparator_is_marked = claim["comparator"] == marked_rule_by_family[family]
            assert family_record["comparator_valid_before_held_out_scoring"] is not comparator_is_marked
    marked_row_count = 0
    for row in run["secondary_rows"]:
        row_is_marked = marked_rule_by_family[row["family"]] in (row["candidate"], row["comparator"])
        assert row["a_rule_not_valid_before_held_out_scoring"] is row_is_marked, row
        marked_row_count += row_is_marked
    # four rows of other_score_fields through their comparator and both rows of
    # constants_only_against_the_best_tuned_seed: through the comparator in least_squares and through the
    # candidate in teacher_student_streaming
    assert marked_row_count == 6
    report = summarize.render_report(combined([run]))
    rows = table_after(report, "### By training family over task seeds")
    least_squares_row = next(
        row for row in rows if row["claim"] == f"`{BEST_TUNED_SEED_CLAIM}`" and row["family"] == "least_squares"
    )
    assert (
        "diverged: candidate 0, comparator 1; ended above the initial validation loss: candidate 1, comparator 0,"
        in least_squares_row["failure counts of the held-out problems behind the numbers"]
    )
    tables_of_the_run = {row["table"] for row in run["secondary_rows"]}
    assert tables_of_the_run == {"other_score_fields", "constants_only_against_the_best_tuned_seed"}
    for table in sorted(tables_of_the_run):
        heading = f"### Secondary, not adjusted across tables: {summarize.SECONDARY_TABLES[table]}"
        for row in table_after(report, heading):
            # the comparator cell holds the role and, for the best tuned seed, the rule in parentheses
            row_is_marked = any(
                marked_rule_by_family[row["family"]] in row[cell] for cell in ("candidate", "comparator")
            )
            assert row["runs in which a rule was not valid before held-out scoring"] == str(int(row_is_marked)), row


def test_each_family_counts_the_runs_whose_comparator_was_not_valid_on_the_selection_problems(smallest_run_record):
    runs = [synthetic_run(smallest_run_record, task_seed, estimate=-1.0) for task_seed in (1, 2, 3)]
    for run in runs:
        assert all(claim["comparator_valid_on_selection_problems"] for claim in run["primary"]["claims"].values())
    runs[1]["primary"]["claims"][BEST_TUNED_SEED_CLAIM]["comparator_valid_on_selection_problems"] = False
    extract = combined(runs)
    expected_count_by_claim = {BEST_TUNED_SEED_CLAIM: 1, CONSTANTS_ONLY_CLAIM: 0}
    for claim_name, claim in extract["analysis"]["primary_claims"].items():
        for statistics in claim["by_family"].values():
            assert statistics["runs_with_a_comparator_not_valid_on_the_selection_problems"] == (
                expected_count_by_claim[claim_name]
            )
    rows = table_after(summarize.render_report(extract), "### By training family over task seeds")
    assert len(rows) == 4
    for row in rows:
        expected_count = expected_count_by_claim[row["claim"].strip("`")]
        assert row["runs whose comparator was not valid on the selection problems"] == str(expected_count), row


def test_a_paired_record_takes_the_mark_of_the_family_and_else_the_mark_of_the_rule():
    """A family row without a mark (a run that marked rules only as a whole) takes the mark of the rule; a
    family that the check did not cover has the mark None."""
    numbers = {key: 0 for key in summarize.PAIRED_TEST_KEYS}
    numbers["hodges_lehmann"] = {"estimate": -0.1}
    comparison = {
        "rules": {
            "candidate_rule": {
                "valid_before_held_out_scoring": True,
                "by_family": {"marked": {"valid_before_held_out_scoring": False}, "not_marked": {}},
            },
            "comparator_rule": {
                "valid_before_held_out_scoring": False,
                "by_family": {"marked": {"valid_before_held_out_scoring": None}, "not_marked": {}},
            },
        }
    }
    marks = {
        family: [
            summarize._paired_record(comparison, "candidate_rule", "comparator_rule", family, numbers)[
                f"{role}_valid_before_held_out_scoring"
            ]
            for role in ("candidate", "comparator")
        ]
        for family in ("marked", "not_marked")
    }
    assert marks == {"marked": [False, None], "not_marked": [True, False]}


def test_the_best_tuned_seed_is_the_rule_that_selection_json_names_and_not_the_alphabetically_first(
    small_update_rule_run, tmp_path
):
    """The run resolves the comparator; here it is replaced by the alphabetically last other tuned seed rule."""
    chosen = {}

    def name_another_best_tuned_seed(protocol, selection, summary):
        rules_considered = selection["best_tuned_seed"]["rules_considered"]
        chosen["rule"] = max(rule for rule in rules_considered if rule != selection["best_tuned_seed"]["rule"])
        chosen["alphabetically_first"] = min(rules_considered)
        selection["best_tuned_seed"]["rule"] = chosen["rule"]
        recompute_primary_analysis(protocol, selection, summary)

    directory = copy_of_run(
        small_update_rule_run.output_directory, tmp_path / "run", change=name_another_best_tuned_seed
    )
    _, _, summary = summarize.read_run(directory)
    extract = summarize.build_extract([directory])
    run = extract["runs"][0]
    assert run["selection"]["best_tuned_seed"] == chosen["rule"]
    assert run["primary"]["claims"][BEST_TUNED_SEED_CLAIM]["comparator"] == chosen["rule"]
    assert extract["analysis"]["primary_claims"][BEST_TUNED_SEED_CLAIM]["comparators"] == [chosen["rule"]]
    tests = summary["comparison"][run["primary_analysis"]["comparison"]]["tests"]
    for family, family_record in run["primary"]["claims"][BEST_TUNED_SEED_CLAIM]["by_family"].items():
        test = tests["evolved"][family][run["primary_analysis"]["score_field"]][chosen["rule"]]
        assert family_record["hodges_lehmann_estimate"] == test["hodges_lehmann"]["estimate"]
    best_tuned_seed_rows = [row for row in run["secondary_rows"] if row["comparator_role"] == "best_tuned_seed"]
    assert best_tuned_seed_rows and {row["comparator"] for row in best_tuned_seed_rows} == {chosen["rule"]}
    comparators_named = {row["comparator"] for row in run["secondary_rows"]}
    comparators_named.add(run["primary"]["claims"][BEST_TUNED_SEED_CLAIM]["comparator"])
    assert chosen["alphabetically_first"] not in comparators_named


def test_a_best_tuned_seed_chosen_on_the_meta_training_problems_is_marked_in_the_report(small_run_record):
    run = synthetic_run(small_run_record, 1)
    run["selection"]["selection_problem_set"] = "meta_training"
    report = summarize.render_report(combined([run]))
    for row in table_after(report, "### Per run"):
        expected_note = "best tuned seed chosen on the meta_training problems (the run had no selection problems)"
        assert (expected_note in row["notes"]) is (row["claim"] == f"`{BEST_TUNED_SEED_CLAIM}`")
    best_tuned_seed = run["selection"]["best_tuned_seed"]
    assert table_after(report, "## Runs")[0]["best tuned seed (problems it was chosen on)"] == (
        f"{best_tuned_seed} (on the meta_training problems)"
    )


# --------------------------------------------------------------------------------------------------
# Secondary tables and the number of runs behind every row
# --------------------------------------------------------------------------------------------------
def test_every_secondary_row_holds_the_stored_test_of_its_run(small_update_rule_run, small_run_record):
    protocol, selection, summary = summarize.read_run(small_update_rule_run.output_directory)
    comparison_steps_long = protocol["arguments"]["long_horizon_steps"]
    rows_with_a_test_reported_separately = 0
    row_counts = {}
    for row in small_run_record["secondary_rows"]:
        row_counts[row["table"]] = row_counts.get(row["table"], 0) + 1
        comparison_name = f"held_out_{row['horizon_steps']}_steps"
        if row["table"] == "held_out_families_update_scale_retuned":
            comparison = summary["comparison_update_scale_retuned"][row["family"]][comparison_name]
        else:
            comparison = summary["comparison"][comparison_name]
        rule_rows = comparison["rules"]
        marks = [
            rule_rows[name]["by_family"][row["family"]]["valid_before_held_out_scoring"]
            for name in (row["candidate"], row["comparator"])
        ]
        # a test with a rule not valid before held-out scoring in the family is stored apart at the long horizon
        key = "tests"
        if row["horizon_steps"] == comparison_steps_long and False in marks:
            key = "tests_reported_separately"
            rows_with_a_test_reported_separately += 1
        test = comparison[key][row["candidate"]][row["family"]][row["score_field"]][row["comparator"]]
        assert row["hodges_lehmann_estimate"] == test["hodges_lehmann"]["estimate"]
        assert row["problem_count"] == test["problems"]
        assert row["a_rule_not_valid_before_held_out_scoring"] is (False in marks)
        if row["comparator_role"] == "best_tuned_seed":
            assert row["comparator"] == selection["best_tuned_seed"]["rule"]
    # in the small run both candidates fail the check of the retuned rules at the long horizon on one family
    assert rows_with_a_test_reported_separately > 0
    # two claims, two training families, two horizons, two other score fields, two held-out families
    assert row_counts == {
        "long_horizon": 4,
        "other_score_fields": 8,
        "held_out_families_as_selected": 8,
        "held_out_families_update_scale_retuned": 8,
        "constants_only_against_the_best_tuned_seed": 2,
    }


def test_secondary_tables_are_labelled_secondary_and_adjusted_by_holm_only_within_each_table(small_run_record):
    runs = []
    for task_seed in range(1, 8):
        run = synthetic_run(small_run_record, task_seed)
        for row_index, row in enumerate(run["secondary_rows"]):
            # row i is lower in the first i % 7 + 1 task seeds, so neighbouring rows have other p-values
            row["hodges_lehmann_estimate"] = -1.0 if task_seed <= row_index % 7 + 1 else 1.0
        runs.append(run)
    extract = combined(runs)
    report = summarize.render_report(extract)
    assert report.index("## Primary analysis") < report.index("## Secondary comparisons")
    for table_name, title in summarize.SECONDARY_TABLES.items():
        rows = extract["analysis"]["secondary_tables"][table_name]
        p_values = [row["one_sided_sign_test_p_value"] for row in rows]
        assert len(set(p_values)) > 1
        assert [row["holm_adjusted_p_value_within_this_table"] for row in rows] == pytest.approx(
            holm_by_definition(p_values)
        )
        assert {row["holm_family_size"] for row in rows} == {len(rows)}
        rendered_rows = table_after(report, f"### Secondary, not adjusted across tables: {title}")
        assert len(rendered_rows) == len(rows)
        assert f"Holm-adjusted within this table ({len(rows)} rows)" in rendered_rows[0]


def test_every_row_of_the_report_states_the_task_seeds_and_runs_it_rests_on(small_run_record):
    runs = [
        synthetic_run(small_run_record, 1),
        synthetic_run(small_run_record, 2, 5),
        synthetic_run(small_run_record, 2, 6),
    ]
    runs[2]["secondary_rows"] = [row for row in runs[2]["secondary_rows"] if row["table"] != "long_horizon"]
    runs[1]["secondary_rows"] = [row for row in runs[1]["secondary_rows"] if row["table"] != "long_horizon"]
    report = summarize.render_report(combined(runs))
    for heading in ("### Claims over task seeds", "### By training family over task seeds"):
        assert {row["task seeds (runs)"] for row in table_after(report, heading)} == {"2 (3)"}
    for table_name, title in summarize.SECONDARY_TABLES.items():
        expected = "1 (1)" if table_name == "long_horizon" else "2 (3)"
        rows = table_after(report, f"### Secondary, not adjusted across tables: {title}")
        assert {row["task seeds (runs)"] for row in rows} == {expected}


def test_a_secondary_row_rests_on_the_runs_that_define_it_and_on_the_listed_task_seeds_without_a_run(
    small_run_record,
):
    """Under --allow-differing-arguments the run of task seed 2 has no held-out family, so it defines no row of
    the two held-out-family tables. The listed task seed 3 has no run and is without a rule in every row; task seed
    2 is not a task seed of the rows that its run does not define."""
    runs = [synthetic_run(small_run_record, task_seed) for task_seed in (1, 2)]
    for run in runs:
        for row in run["secondary_rows"]:
            row["hodges_lehmann_estimate"] = -1.0
    runs[1]["arguments"]["held_out_families"] = []
    runs[1]["secondary_rows"] = [
        row for row in runs[1]["secondary_rows"] if not row["table"].startswith("held_out_families")
    ]
    with pytest.raises(summarize.RunsRefused, match="held_out_families"):
        combined(runs, expected_task_seeds=[1, 2, 3])
    analysis = combined(runs, allow_differing_arguments=True, expected_task_seeds=[1, 2, 3])["analysis"]
    for table_name, rows in analysis["secondary_tables"].items():
        assert rows, table_name
        if table_name.startswith("held_out_families"):
            expected_values = {"1": -1.0, "3": None}
        else:
            expected_values = {"1": -1.0, "2": -1.0, "3": None}
        for row in rows:
            assert row["value_by_task_seed"] == expected_values, (table_name, row)
            assert (row["task_seed_count"], row["run_count"]) == (len(expected_values), len(expected_values) - 1)


def test_the_per_run_table_lists_the_hodges_lehmann_estimate_of_every_run_claim_and_family(smallest_run_record):
    runs = []
    for task_seed in (1, 2, 3):
        estimate = {
            claim_name: {
                family: task_seed + 0.25 * claim_index + 0.0625 * family_index
                for family_index, family in enumerate(smallest_run_record["primary_analysis"]["families"])
            }
            for claim_index, claim_name in enumerate((BEST_TUNED_SEED_CLAIM, CONSTANTS_ONLY_CLAIM))
        }
        runs.append(synthetic_run(smallest_run_record, task_seed, estimate=estimate))
    rows = table_after(summarize.render_report(combined(runs)), "### Per run")
    assert len(rows) == 3 * 2 * 2
    for row in rows:
        run = runs[int(row["task seed"]) - 1]
        claim_name = row["claim"].strip("`")
        estimate = run["primary"]["claims"][claim_name]["by_family"][row["family"]]["hodges_lehmann_estimate"]
        assert row["Hodges-Lehmann estimate of the run"] == summarize.format_estimate(estimate)
        assert row["number used for the task seed"] == summarize.format_estimate(estimate)


def test_the_report_says_when_a_run_states_another_rule_for_combining_runs(smallest_run_record):
    runs = [synthetic_run(smallest_run_record, 1), synthetic_run(smallest_run_record, 2)]
    runs[1]["combining_runs"] = {"unit": "the run"}
    extract = combined(runs)
    assert extract["analysis"]["runs_whose_protocol_states_another_rule_for_combining_runs"] == [
        "task seed 2 (search seed 2)"
    ]
    assert (
        "Note: the protocol.json of task seed 2 (search seed 2) states the rule for combining runs in other words"
        in summarize.render_report(extract)
    )
    assert "Note: the protocol.json" not in summarize.render_report(combined(runs[:1]))


def test_every_run_writes_down_before_it_starts_how_runs_without_a_rule_and_ties_will_count(smallest_runs):
    """The choices that the script makes and that the protocol must state before the runs: what makes a run
    without a rule, that a listed task seed without a run is without a rule, how such a task seed and an equal
    one enter the sign test, Holm over the two claims and that a differing primary analysis is refused whatever
    the flags."""
    combining_runs = evolve_update_rules.COMBINING_RUNS
    assert list(combining_runs) == [
        "unit",
        "per_run_number",
        "per_family_report",
        "claim_over_families",
        "differing_protocols",
    ]
    assert "a task seed with a run that has no number is without a rule" in combining_runs["unit"]
    assert (
        "given --expected-task-seeds, a listed task seed without a run is without a rule and a run of a task seed"
        " that is not listed is refused" in combining_runs["unit"]
    )
    assert "(a failed selection)" in combining_runs["per_run_number"]
    assert "when the claim is not available" in combining_runs["per_run_number"]
    assert "in which a task seed that is equal (a tie: its value exactly zero) or without a rule counts as higher" in (
        combining_runs["per_family_report"]
    )
    assert (
        "the exact binomial test over all task seeds that the value of a task seed is below zero with a probability"
        " above one half" in combining_runs["per_family_report"]
    )
    assert "left out" not in combining_runs["per_family_report"]
    assert "adjusted for each other by Holm's method" in combining_runs["claim_over_families"]
    assert combining_runs["differing_protocols"].startswith("runs whose primary analysis differs are refused;")
    for task_seed in (1, 2, 3):
        protocol = summarize.read_run(smallest_runs / f"run_{task_seed}")[0]
        assert protocol["combining_runs"] == combining_runs


# --------------------------------------------------------------------------------------------------
# The task seeds of --expected-task-seeds
# --------------------------------------------------------------------------------------------------
def test_a_listed_task_seed_without_a_run_is_without_a_rule_in_every_claim_family_and_secondary_row(small_run_record):
    runs = [synthetic_run(small_run_record, task_seed, estimate=-1.0) for task_seed in (1, 2, 4)]
    for run in runs:
        for row in run["secondary_rows"]:
            row["hodges_lehmann_estimate"] = -1.0
    analysis = combined(runs, expected_task_seeds=[4, 1, 2, 3, 5])["analysis"]
    assert (analysis["task_seed_count"], analysis["run_count"]) == (5, 3)
    assert analysis["expected_task_seeds_without_a_run"] == [3, 5]
    primary_statistics = [
        statistics for claim in analysis["primary_claims"].values() for statistics in claim["by_family"].values()
    ]
    secondary_rows = [row for rows in analysis["secondary_tables"].values() for row in rows]
    assert len(primary_statistics) == 4 and len(secondary_rows) == 30
    for statistics in primary_statistics + secondary_rows:
        assert statistics["value_by_task_seed"] == {"1": -1.0, "2": -1.0, "3": None, "4": -1.0, "5": None}
        assert counts_of(statistics) == [3, 0, 0, 2]
        assert (statistics["task_seed_count"], statistics["run_count"]) == (5, 3)
        # three lower of five: 16/32; leaving the two task seeds without a run out would give 1/8
        assert statistics["one_sided_sign_test_p_value"] == 16 / 32
        assert statistics["one_sided_sign_test_p_value"] == pytest.approx(one_sided_sign_test_by_scipy(3, 2))


def test_the_task_seeds_of_the_runs_and_not_their_search_seeds_meet_the_listed_task_seeds(small_run_record):
    """Runs (task seed, search seed) (1, 1), (1, 5) and (2, 7) with the list 3 1 2: task seed 1 has two runs and
    the value -2, the mean of -1 and -3; the search seeds 5 and 7 are no task seeds of the analysis, so only task
    seed 3 is without a run, and the analysis has 3 task seeds."""
    runs = [
        synthetic_run(small_run_record, task_seed, search_seed, estimate)
        for task_seed, search_seed, estimate in ((1, 1, -1.0), (1, 5, -3.0), (2, 7, 0.5))
    ]
    for run in runs:
        for row in run["secondary_rows"]:
            row["hodges_lehmann_estimate"] = run["primary"]["claims"][BEST_TUNED_SEED_CLAIM]["by_family"][
                "least_squares"
            ]["hodges_lehmann_estimate"]
    extract = combined(runs, expected_task_seeds=[3, 1, 2])
    analysis = extract["analysis"]
    assert analysis["expected_task_seeds_without_a_run"] == [3]
    assert analysis["search_seeds_by_task_seed"] == {"1": [1, 5], "2": [7]}
    assert (analysis["task_seed_count"], analysis["run_count"]) == (3, 3)
    assert analysis["smallest_one_sided_sign_test_p_value"] == 2.0**-3
    primary_statistics = [
        statistics for claim in analysis["primary_claims"].values() for statistics in claim["by_family"].values()
    ]
    secondary_rows = [row for rows in analysis["secondary_tables"].values() for row in rows]
    for statistics in primary_statistics + secondary_rows:
        assert statistics["value_by_task_seed"] == {"1": -2.0, "2": 0.5, "3": None}
        assert counts_of(statistics) == [1, 1, 0, 1]
        assert (statistics["task_seed_count"], statistics["run_count"]) == (3, 3)
    report = summarize.render_report(extract)
    assert "- Runs: 3, of 2 task seeds: 1 (search seeds 1 and 5) and 2 (search seed 7)." in report
    for heading in ("### Claims over task seeds", "### By training family over task seeds"):
        assert {row["task seeds (runs)"] for row in table_after(report, heading)} == {"3 (3)"}
    assert "With 3 task seeds the one-sided sign test cannot go below 0.125 (2^-3)" in report


def test_a_listed_task_seed_without_a_run_makes_a_claim_fail_that_the_runs_alone_would_pass(smallest_run_record):
    runs = runs_with_task_seed_values(smallest_run_record, [-1.0] * 6)
    for expected_task_seeds, expected_p_value, expected_holds in ((None, 1 / 64, True), (range(1, 8), 8 / 128, False)):
        for claim in combined(runs, expected_task_seeds=expected_task_seeds)["analysis"]["primary_claims"].values():
            assert claim["claim_p_value"] == expected_p_value
            assert claim["holds_at_level"] is expected_holds


def test_the_report_names_the_listed_task_seeds_without_a_run_and_counts_every_listed_task_seed(smallest_run_record):
    runs = runs_with_task_seed_values(smallest_run_record, [-1.0] * 6)
    extract = combined(runs, expected_task_seeds=[7, 1, 2, 3, 4, 5, 6, 8])
    report = summarize.render_report(extract)
    assert "- Runs: 6, of 6 task seeds: 1 (search seed 1), 2 (search seed 2), 3 (search seed 3)," in report
    assert (
        "- Task seeds of the analysis (--expected-task-seeds): 1, 2, 3, 4, 5, 6, 7 and 8 (8 task seeds); without a"
        " run, and so without a rule in every claim, family and secondary row: 7 and 8." in report.splitlines()
    )
    # six lower of eight: 37/256 = 0.1445, Holm-adjusted 74/256 = 0.2891
    assert (
        "With 8 task seeds the one-sided sign test cannot go below 0.003906 (2^-8) and the Holm-adjusted p-value of a"
        " claim not below 0.007812; at level 0.05 a claim can hold only with 6 task seeds or more. 2 of the 8 task"
        " seeds have no run and count against every claim. If all 6 task seeds with a run are lower, the one-sided"
        " sign test gives 0.1445 and the Holm-adjusted p-value of a claim 0.2891, so no claim can hold with these"
        " runs." in report
    )
    for row in table_after(report, "### Claims over task seeds"):
        assert row["task seeds (runs)"] == "8 (6)"
        assert row["claim p-value (largest over the families)"] == "0.1445"
    for row in table_after(report, "### By training family over task seeds"):
        assert row["median over task seeds"] == "-1 (over the 6 of 8 task seeds with a value)"
        assert row["lower / higher / equal / without a rule, of N task seeds"] == "6 / 0 / 0 / 2 of 8"
        assert row["task seeds (runs)"] == "8 (6)"
    readme_table = summarize.render_readme_table(extract)
    assert "Primary analysis over 8 task seeds (6 runs, commit" in readme_table
    assert "the one-sided exact sign test, in which a task seed that is equal or without a rule counts as higher." in (
        readme_table
    )
    assert "with 8 task seeds the adjusted p-value of a claim cannot go below 0.007812." in readme_table
    assert "Task seeds listed by --expected-task-seeds without a run, and so without a rule: 7 and 8." in readme_table
    every_task_seed_has_a_run = summarize.render_report(combined(runs, expected_task_seeds=range(1, 7)))
    assert (
        "- Task seeds of the analysis (--expected-task-seeds): 1, 2, 3, 4, 5 and 6 (6 task seeds); every listed"
        " task seed has a run." in every_task_seed_has_a_run.splitlines()
    )
    one_listed_task_seed = summarize.render_report(combined(runs[:1], expected_task_seeds=[1]))
    assert (
        "- Task seeds of the analysis (--expected-task-seeds): 1 (1 task seed); every listed task seed has a run."
        in one_listed_task_seed.splitlines()
    )


@pytest.mark.parametrize(
    "lower_task_seed_count, listed_task_seed_count, expected_sentence, expected_holds",
    [
        # 3 lower of 8: P(Bin(8, 1/2) >= 3) = 219/256 = 0.8555; Holm-adjusted 1
        (
            3,
            8,
            "5 of the 8 task seeds have no run and count against every claim. If all 3 task seeds with a run are"
            " lower, the one-sided sign test gives 0.8555 and the Holm-adjusted p-value of a claim 1, so no claim can"
            " hold with these runs.",
            False,
        ),
        # 8 lower of 9: 10/512 = 0.01953; Holm-adjusted 20/512 = 0.03906
        (
            8,
            9,
            "1 of the 9 task seeds has no run and counts against every claim. If all 8 task seeds with a run are"
            " lower, the one-sided sign test gives 0.01953 and the Holm-adjusted p-value of a claim 0.03906.",
            True,
        ),
        # 2 lower of 3: 4/8 = 0.5
        (
            2,
            3,
            "1 of the 3 task seeds has no run and counts against every claim. If both task seeds with a run are"
            " lower, the one-sided sign test gives 0.5 and the Holm-adjusted p-value of a claim 1, so no claim can"
            " hold with these runs.",
            False,
        ),
        # 1 lower of 4: 15/16 = 0.9375
        (
            1,
            4,
            "3 of the 4 task seeds have no run and count against every claim. If the task seed with a run is lower,"
            " the one-sided sign test gives 0.9375 and the Holm-adjusted p-value of a claim 1, so no claim can hold"
            " with these runs.",
            False,
        ),
    ],
)
def test_the_report_says_when_listed_task_seeds_without_a_run_leave_no_claim_that_can_hold(
    smallest_run_record, lower_task_seed_count, listed_task_seed_count, expected_sentence, expected_holds
):
    """The bound on the smallest p-values with N listed task seeds stays 2^-N; with k of them run, the runs cannot
    go below P(Bin(N, 1/2) >= k), and the report gives that bound and says when no claim can hold with these runs."""
    runs = runs_with_task_seed_values(smallest_run_record, [-1.0] * lower_task_seed_count)
    extract = combined(runs, expected_task_seeds=range(1, listed_task_seed_count + 1))
    report_lines = summarize.render_report(extract).splitlines()
    (sentence,) = [line for line in report_lines if line.startswith(f"With {listed_task_seed_count} task seeds")]
    assert sentence.startswith(
        f"With {listed_task_seed_count} task seeds the one-sided sign test cannot go below"
        f" {summarize.format_p_value(2.0**-listed_task_seed_count)} (2^-{listed_task_seed_count})"
    )
    assert f"or more. {expected_sentence} The median gets an interval" in sentence
    for claim in extract["analysis"]["primary_claims"].values():
        assert claim["claim_p_value"] == pytest.approx(
            one_sided_sign_test_by_scipy(lower_task_seed_count, listed_task_seed_count - lower_task_seed_count)
        )
        assert claim["holds_at_level"] is expected_holds


@pytest.mark.parametrize("task_seed_count", range(1, 7))
def test_the_smallest_p_values_with_task_seeds_without_a_run_equal_a_brute_force_over_all_patterns(task_seed_count):
    """For k of N task seeds with a run: the smallest one-sided sign test p-value over every pattern of lower,
    higher, equal and without a rule of the k task seeds, the other N - k without a rule."""
    for task_seed_with_a_run_count in range(1, task_seed_count + 1):
        smallest_p_value = min(
            summarize.statistics_over_task_seeds(
                dict(enumerate(list(pattern) + [None] * (task_seed_count - task_seed_with_a_run_count))), 1
            )["one_sided_sign_test_p_value"]
            for pattern in itertools.product((-1.0, 1.0, 0.0, None), repeat=task_seed_with_a_run_count)
        )
        assert summarize.smallest_p_values_with_the_runs(task_seed_count, task_seed_with_a_run_count, 2) == (
            smallest_p_value,
            min(1.0, 2 * smallest_p_value),
        )
        assert smallest_p_value == pytest.approx(
            one_sided_sign_test_by_scipy(task_seed_with_a_run_count, task_seed_count - task_seed_with_a_run_count)
        )


def test_without_expected_task_seeds_the_analysis_and_the_report_are_those_of_the_task_seeds_of_the_runs(
    smallest_run_record,
):
    """Without the option nothing changes: listing exactly the task seeds of the runs gives the same analysis,
    the same report apart from the line that names the list and the same README table."""
    runs = runs_with_task_seed_values(smallest_run_record, [-1.0, 0.0, 2.0, None, -3.0, -1.5])
    without_the_option = combined(runs)
    with_the_task_seeds_of_the_runs = combined(runs, expected_task_seeds=range(1, 7))
    assert without_the_option["expected_task_seeds"] is None
    assert with_the_task_seeds_of_the_runs["expected_task_seeds"] == [1, 2, 3, 4, 5, 6]
    analyses = [copy.deepcopy(extract["analysis"]) for extract in (without_the_option, with_the_task_seeds_of_the_runs)]
    assert [analysis.pop("expected_task_seeds_without_a_run") for analysis in analyses] == [None, []]
    assert analyses[0] == analyses[1]
    listed_line = (
        "- Task seeds of the analysis (--expected-task-seeds): 1, 2, 3, 4, 5 and 6 (6 task seeds); every listed"
        " task seed has a run."
    )
    report_lines = summarize.render_report(with_the_task_seeds_of_the_runs).splitlines()
    assert listed_line in report_lines
    report_lines_without_the_option = summarize.render_report(without_the_option).splitlines()
    assert [line for line in report_lines if line != listed_line] == report_lines_without_the_option
    assert not [line for line in report_lines_without_the_option if line.startswith("- Task seeds of the analysis")]
    assert summarize.render_readme_table(without_the_option) == summarize.render_readme_table(
        with_the_task_seeds_of_the_runs
    )


def test_a_run_of_a_task_seed_that_is_not_listed_is_refused_with_exit_code_2_and_one_line_that_names_it(
    smallest_runs, smallest_run_record, capsys
):
    directories = [str(smallest_runs / f"run_{task_seed}") for task_seed in (1, 2, 3)]
    with pytest.raises(SystemExit) as exit_information:
        summarize.main(directories + ["--expected-task-seeds", "1", "4"])
    assert exit_information.value.code == 2
    error_text = capsys.readouterr().err
    assert error_text[error_text.index("error: ") :].splitlines() == [
        f"error: {smallest_runs / 'run_2'}: task seed 2 (search seed 2) is refused: its task seed is not listed by"
        " --expected-task-seeds (1 and 4)",
        f"{smallest_runs / 'run_3'}: task seed 3 (search seed 3) is refused: its task seed is not listed by"
        " --expected-task-seeds (1 and 4)",
    ]
    with pytest.raises(summarize.RunsRefused, match="task seed 2 .search seed 2. is refused"):
        combined([record_of(smallest_runs / "run_1"), record_of(smallest_runs / "run_2")], expected_task_seeds=[1])
    # the task seed of a run decides, not its search seed
    run = synthetic_run(smallest_run_record, 5, search_seed=105)
    assert combined([run], expected_task_seeds=[5, 6])["analysis"]["expected_task_seeds_without_a_run"] == [6]
    with pytest.raises(summarize.RunsRefused) as refusal:
        combined([run], expected_task_seeds=[105])
    assert str(refusal.value) == (
        "task seed 5 (search seed 105) is refused: its task seed is not listed by --expected-task-seeds (105)"
    )


@pytest.mark.parametrize(
    "listed, reason",
    [
        ([1, 2, 1], "lists 1 more than once"),
        ([1, -1, -3], "lists -3 and -1: a task seed lies between 0 and 498999 (evolve_update_rules.LARGEST_TASK_SEED)"),
        ([1, 499000], "lists 499000: a task seed lies between 0 and 498999 (evolve_update_rules.LARGEST_TASK_SEED)"),
    ],
    ids=["repeated_entry", "negative_entries", "entry_above_the_largest_task_seed"],
)
def test_a_list_of_expected_task_seeds_with_a_repeated_entry_or_an_entry_that_is_no_task_seed_is_refused(
    smallest_runs, smallest_run_record, tmp_path, capsys, listed, reason
):
    assert evolve_update_rules.LARGEST_TASK_SEED == 498999
    with pytest.raises(SystemExit) as exit_information:
        summarize.main([str(smallest_runs / "run_1"), "--expected-task-seeds", *map(str, listed)])
    assert exit_information.value.code == 2
    error_text = capsys.readouterr().err
    assert error_text[error_text.index("error: ") :].splitlines() == [f"error: --expected-task-seeds {reason}"]
    with pytest.raises(summarize.RunsRefused) as refusal:
        combined([smallest_run_record], expected_task_seeds=listed)
    assert str(refusal.value) == f"--expected-task-seeds {reason}"
    path = extract_with_a_stored_list(smallest_run_record, tmp_path, listed)
    with pytest.raises(summarize.RunsRefused) as refusal:
        summarize.load_extract(path)
    assert str(refusal.value) == f"the expected_task_seeds of {path} {reason}"


@pytest.mark.parametrize(
    "listed, reason",
    [
        ([], "lists no task seed"),
        (["1", 2], 'lists "1", which is not an integer'),
        ([True, 2], "lists true, which is not an integer"),
        ([1.0, 2.5], "lists 1.0 and 2.5, which are not integers"),
    ],
    ids=["empty_list", "string_entry", "boolean_entry", "float_entries"],
)
def test_a_list_of_expected_task_seeds_without_an_entry_or_with_an_entry_that_is_not_an_integer_is_refused(
    smallest_run_record, tmp_path, capsys, listed, reason
):
    """The command line cannot give such a list (type=int, nargs='+'); a call of the functions or a stored list
    that was edited can."""
    with pytest.raises(summarize.RunsRefused) as refusal:
        combined([smallest_run_record], expected_task_seeds=listed)
    assert str(refusal.value) == f"--expected-task-seeds {reason}"
    path = extract_with_a_stored_list(smallest_run_record, tmp_path, listed)
    with pytest.raises(summarize.RunsRefused) as refusal:
        summarize.load_extract(path)
    assert str(refusal.value) == f"the expected_task_seeds of {path} {reason}"
    with pytest.raises(SystemExit) as exit_information:
        summarize.main(["--from-extract", str(path)])
    assert exit_information.value.code == 2
    error_text = capsys.readouterr().err
    assert error_text[error_text.index("error: ") :].splitlines() == [
        f"error: the expected_task_seeds of {path} {reason}"
    ]


@pytest.mark.parametrize("stored", [5, "1 2", {"1": 1}], ids=["number", "string", "object"])
def test_an_extract_whose_stored_expected_task_seeds_is_not_a_list_is_refused(smallest_run_record, tmp_path, stored):
    path = extract_with_a_stored_list(smallest_run_record, tmp_path, stored)
    with pytest.raises(summarize.RunsRefused) as refusal:
        summarize.load_extract(path)
    assert str(refusal.value) == f"the expected_task_seeds of {path} is {json.dumps(stored)}, not a list of task seeds"


def test_task_seed_0_and_the_largest_task_seed_are_task_seeds_that_a_list_may_hold(smallest_run_record):
    analysis = combined([smallest_run_record], expected_task_seeds=[0, 1, 498999])["analysis"]
    assert analysis["expected_task_seeds_without_a_run"] == [0, 498999]
    assert analysis["task_seed_count"] == 3


def test_a_repeated_expected_task_seeds_option_lists_the_entries_of_every_occurrence(smallest_runs, tmp_path, capsys):
    """argparse would keep only the last list of a repeated option, so that a listed task seed without a run could
    drop out unseen; the entries of every occurrence are joined, and an entry given twice is refused."""
    directories = [str(smallest_runs / "run_1"), str(smallest_runs / "run_2")]
    extract_path = tmp_path / "runs.json"
    extract = summarize.main(
        directories
        + ["--expected-task-seeds", "1", "--expected-task-seeds", "2", "4", "--extract-output", str(extract_path)]
        + ["--report-output", str(tmp_path / "report.md")]
    )
    assert extract["expected_task_seeds"] == [1, 2, 4]
    assert extract["analysis"]["expected_task_seeds_without_a_run"] == [4]
    for arguments, repeated_text in (
        (directories + ["--expected-task-seeds", "1", "2", "4", "--expected-task-seeds", "1", "2"], "1 and 2"),
        (
            ["--from-extract", str(extract_path), "--expected-task-seeds", "1", "2", "--expected-task-seeds", "4", "2"],
            "2",
        ),
    ):
        with pytest.raises(SystemExit) as exit_information:
            summarize.main(arguments)
        assert exit_information.value.code == 2
        error_text = capsys.readouterr().err
        assert error_text[error_text.index("error: ") :].splitlines() == [
            f"error: --expected-task-seeds lists {repeated_text} more than once"
        ]


def test_the_extract_stores_the_list_of_expected_task_seeds_and_from_extract_uses_it(smallest_runs, tmp_path, capsys):
    directories = [str(smallest_runs / "run_1"), str(smallest_runs / "run_2")]
    listed_path, unlisted_path = tmp_path / "listed.json", tmp_path / "unlisted.json"
    summarize.main(
        directories
        + ["--expected-task-seeds", "4", "2", "1", "--extract-output", str(listed_path)]
        + ["--report-output", str(tmp_path / "listed.md")]
    )
    stored = json.loads(listed_path.read_text())
    assert stored["expected_task_seeds"] == [1, 2, 4]
    assert stored["analysis"]["expected_task_seeds_without_a_run"] == [4]
    assert stored["analysis"]["task_seed_count"] == 3
    # --from-extract uses the stored list, with or without the same list on the command line
    for same_list in ([], ["--expected-task-seeds", "1", "2", "4"], ["--expected-task-seeds", "4", "1", "2"]):
        summarize.main(["--from-extract", str(listed_path), "--report-output", str(tmp_path / "again.md")] + same_list)
        assert (tmp_path / "again.md").read_text() == (tmp_path / "listed.md").read_text()
    summarize.main(directories + ["--extract-output", str(unlisted_path)])
    assert json.loads(unlisted_path.read_text())["expected_task_seeds"] is None
    for path, other_list in (
        (listed_path, ["1", "2"]),
        (listed_path, ["1", "2", "4", "5"]),
        (unlisted_path, ["1", "2"]),
    ):
        with pytest.raises(SystemExit) as exit_information:
            summarize.main(["--from-extract", str(path), "--expected-task-seeds", *other_list])
        assert exit_information.value.code == 2
        assert "with --from-extract give the stored list or leave the option out" in capsys.readouterr().err


def test_an_extract_with_a_stored_list_is_refused_when_its_analysis_or_its_list_was_edited(smallest_runs, tmp_path):
    extract = summarize.build_extract([smallest_runs / "run_1", smallest_runs / "run_2"], expected_task_seeds=[1, 2, 4])
    edited_analysis = copy.deepcopy(extract)
    edited_analysis["analysis"]["primary_claims"][BEST_TUNED_SEED_CLAIM]["claim_p_value"] = 0.001
    edited_list = copy.deepcopy(extract)
    edited_list["expected_task_seeds"] = [1, 2]
    list_out_of_order = copy.deepcopy(extract)
    list_out_of_order["expected_task_seeds"] = [4, 2, 1]
    without_the_list = copy.deepcopy(extract)
    del without_the_list["expected_task_seeds"]
    for name, edited in (
        ("edited_analysis.json", edited_analysis),
        ("edited_list.json", edited_list),
        ("list_out_of_order.json", list_out_of_order),
        ("without_the_list.json", without_the_list),
    ):
        summarize.write_extract(tmp_path / name, edited)
        with pytest.raises(summarize.RunsRefused, match="not the one computed from its runs"):
            summarize.load_extract(tmp_path / name)
    summarize.write_extract(tmp_path / "unchanged.json", extract)
    assert summarize.load_extract(tmp_path / "unchanged.json") == extract


# --------------------------------------------------------------------------------------------------
# The extract and the README table
# --------------------------------------------------------------------------------------------------
def test_the_extract_holds_no_path_no_directory_name_and_no_name_of_an_untracked_file(smallest_runs, tmp_path):
    def add_an_untracked_file(protocol, selection, summary):
        protocol["code"]["git_untracked_files"] = ["untracked_notes_that_must_not_reach_the_extract.txt"]

    # The runs of the fixture record the untracked files of the checkout that runs the tests.
    def record_no_untracked_file(protocol, selection, summary):
        protocol["code"]["git_untracked_files"] = []

    directories = [
        copy_of_run(smallest_runs / f"run_{task_seed}", tmp_path / f"directory_name_kept_out_{task_seed}", change=add)
        for task_seed, add in ((1, add_an_untracked_file), (2, record_no_untracked_file))
    ]
    extract_path = tmp_path / "extract" / "runs.json"
    summarize.main([str(directory) for directory in directories] + ["--extract-output", str(extract_path)])
    extract_text = extract_path.read_text()
    for forbidden in ("directory_name_kept_out", "untracked_notes_that_must", str(tmp_path), str(smallest_runs)):
        assert forbidden not in extract_text
    extract = json.loads(extract_text)
    assert not [text for text in every_string_in(extract) if text.startswith(("/", "~"))]
    for run in extract["runs"]:
        assert not set(summarize.ARGUMENTS_LEFT_OUT_OF_THE_EXTRACT) & set(run["arguments"])
    assert [run["code"]["git_untracked_file_count"] for run in extract["runs"]] == [1, 0]


def test_the_script_writes_the_same_report_and_extract_from_the_run_directories_and_from_its_extract(
    smallest_runs, tmp_path
):
    directories = [str(smallest_runs / "run_1"), str(smallest_runs / "run_2")]
    summarize.main(
        directories + ["--extract-output", str(tmp_path / "a.json"), "--report-output", str(tmp_path / "a.md")]
    )
    summarize.main(["--from-extract", str(tmp_path / "a.json"), "--extract-output", str(tmp_path / "b.json")])
    summarize.main(["--from-extract", str(tmp_path / "b.json"), "--report-output", str(tmp_path / "b.md")])
    assert (tmp_path / "a.md").read_text() == (tmp_path / "b.md").read_text()
    assert (tmp_path / "a.json").read_text() == (tmp_path / "b.json").read_text()


def test_an_edited_extract_and_a_file_that_is_not_an_extract_are_refused(smallest_runs, tmp_path):
    extract = summarize.build_extract([smallest_runs / "run_1", smallest_runs / "run_2"])
    edited_analysis = copy.deepcopy(extract)
    edited_analysis["analysis"]["primary_claims"][BEST_TUNED_SEED_CLAIM]["claim_p_value"] = 0.001
    edited_run = copy.deepcopy(extract)
    edited_run["runs"][0]["primary"]["claims"][BEST_TUNED_SEED_CLAIM]["by_family"]["least_squares"][
        "hodges_lehmann_estimate"
    ] = -5.0
    for name, edited in (("edited_analysis.json", edited_analysis), ("edited_run.json", edited_run)):
        summarize.write_extract(tmp_path / name, edited)
        with pytest.raises(summarize.RunsRefused, match="not the one computed from its runs"):
            summarize.load_extract(tmp_path / name)
    (tmp_path / "other.json").write_text(json.dumps({"format": "something else"}))
    with pytest.raises(summarize.RunsRefused, match="is not an extract of this script"):
        summarize.load_extract(tmp_path / "other.json")
    summarize.write_extract(tmp_path / "unchanged.json", extract)
    assert summarize.load_extract(tmp_path / "unchanged.json") == extract


def test_compact_json_text_reads_back_as_the_same_value_with_lists_of_numbers_on_one_line():
    value = {
        "numbers": [1, 2.5, None, "text", True],
        "nested": {"inner": {"deeper": [1, {"key": -0.125}]}, "empty_list": [], "empty_dict": {}},
        "rows": [{"a": 1, "b": [0.1, 0.2]}, {"a": 2, "b": []}],
    }
    text = summarize.compact_json_text(value)
    assert json.loads(text) == value
    assert '"numbers": [1, 2.5, null, "text", true]' in text.splitlines()[1]
    assert '  "b": [0.1, 0.2]' in text


def test_readme_table_of_returns_the_text_between_the_markers_and_refuses_misplaced_markers():
    begin, end = summarize.README_TABLE_BEGIN_MARKER, summarize.README_TABLE_END_MARKER
    block = f"{begin}\n\n| a |\n|---|\n| 1 |\n\n{end}"
    assert summarize.readme_table_of("# Title\n\nno table\n") is None
    assert summarize.readme_table_of(f"# Title\n\n{block}\n\nmore text\n") == block
    for text in (f"{block}\n{block}", f"{end}\n{begin}", f"{begin}\nno end", f"{end} without a begin"):
        with pytest.raises(ValueError, match="results table"):
            summarize.readme_table_of(text)


def test_the_readme_table_option_prints_the_readme_table_rendered_from_the_extract(smallest_runs, tmp_path):
    extract = summarize.main(
        [str(smallest_runs / "run_1"), str(smallest_runs / "run_2"), "--readme-table"]
        + ["--report-output", str(tmp_path / "readme_table.md")]
    )
    rendered = summarize.render_readme_table(extract)
    assert (tmp_path / "readme_table.md").read_text() == rendered + "\n"
    readme_text = f"# Results\n\nText before.\n\n{rendered}\n\nText after.\n"
    assert summarize.readme_table_of(readme_text) == rendered
    assert "### By training family" not in rendered and "| claim | family |" in rendered


def test_the_readme_table_and_the_committed_extract_exist_together_and_agree():
    """A check of the repository: README.md shows the results table only with the committed extract that it is
    rendered from, and then shows it exactly as render_readme_table renders it."""
    readme_table = summarize.readme_table_of((REPOSITORY_ROOT / "README.md").read_text())
    committed_extract_path = REPOSITORY_ROOT / summarize.COMMITTED_EXTRACT_PATH
    assert (readme_table is None) == (not committed_extract_path.exists())
    if readme_table is not None:
        assert readme_table == summarize.render_readme_table(summarize.load_extract(committed_extract_path))


# --------------------------------------------------------------------------------------------------
# Command line and the format of cells
# --------------------------------------------------------------------------------------------------
def test_the_command_line_refuses_runs_with_exit_code_2_and_says_why(smallest_runs, capsys):
    with pytest.raises(SystemExit) as exit_information:
        summarize.main([str(smallest_runs / "run_1"), str(smallest_runs / "run_1")])
    assert exit_information.value.code == 2
    assert "are one run listed twice" in capsys.readouterr().err


@pytest.mark.parametrize(
    "arguments, message",
    [
        ([], "give either run directories or --from-extract"),
        (["run_1", "--from-extract", "runs.json"], "give either run directories or --from-extract"),
        (["--from-extract", "runs.json", "--allow-differing-code"], "the flags cannot change that"),
        (["--from-extract", "runs.json", "--allow-differing-arguments"], "the flags cannot change that"),
        (["--from-extract", "runs.json", "--allow-differing-processors"], "the flags cannot change that"),
    ],
)
def test_the_command_line_needs_run_directories_or_an_extract_and_takes_no_flag_with_an_extract(
    capsys, arguments, message
):
    with pytest.raises(SystemExit) as exit_information:
        summarize.main(arguments)
    assert exit_information.value.code == 2
    assert message in capsys.readouterr().err


def test_the_help_gives_the_run_directories_before_expected_task_seeds_and_says_what_the_option_does(
    smallest_runs, monkeypatch, capsys
):
    """--expected-task-seeds takes every argument after it that is not an option, so the run directories must come
    first; the usage line that argparse composes would put them last."""
    monkeypatch.setenv("COLUMNS", "1000")
    run_directory = str(smallest_runs / "run_1")
    with pytest.raises(SystemExit) as exit_information:
        summarize.main(["--expected-task-seeds", "1", run_directory])
    assert exit_information.value.code == 2
    assert (
        f"error: argument --expected-task-seeds: {run_directory!r} is not a task seed; give --expected-task-seeds"
        " after the run directories" in capsys.readouterr().err
    )
    assert summarize.main([run_directory, "--expected-task-seeds", "1"])["expected_task_seeds"] == [1]
    capsys.readouterr()
    parser = summarize.build_argument_parser()
    usage = " ".join(parser.format_usage().split())
    assert "runs [runs ...] [--expected-task-seeds T [T ...]]" in usage
    assert "--from-extract FILE" in usage
    help_text = " ".join(parser.format_help().split())
    assert (
        "A listed task seed without a run counts as without a rule in every claim, family and secondary row; a run"
        " of a task seed that is not listed is refused." in help_text
    )
    assert "given more than once, its entries are joined" in help_text
    # the usage written out names every option that the parser has
    parser.usage = None
    for option in set(re.findall(r"--[a-z-]+", parser.format_usage())):
        assert option in usage, option


def test_the_module_docstring_that_help_prints_states_the_rules_of_the_analysis():
    docstring = " ".join(summarize.__doc__.split())
    step_3 = docstring[docstring.index("3. For each claim and family") : docstring.index("4. The p-value of a claim")]
    assert "in which a task seed that is equal or without a rule counts as higher." in step_3
    assert "exactly zero (equal: a tie)" in step_3
    assert "leaves zero differences out, so the script passes an equal task seed to it as a positive difference" in (
        step_3
    )
    assert "left out" not in step_3
    assert "the Runs line of the report counts the task seeds with a run" in docstring
    assert (
        "A row rests on the runs that define it and, with --expected-task-seeds, on the listed task seeds without a"
        " run" in docstring.replace("``", "")
    )


def test_format_helpers_mark_missing_values_and_write_zero_without_a_sign():
    assert summarize.format_estimate(None) == "n/a" and summarize.format_p_value(None) == "n/a"
    assert summarize.format_estimate(0.0) == "0" and summarize.format_estimate(-0.0) == "0"
    assert summarize.format_estimate(0.5) == "+0.5" and summarize.format_estimate(-0.0029281) == "-0.002928"
    assert summarize.format_p_value(0.03125) == "0.03125"


# --------------------------------------------------------------------------------------------------
# Runs of the real layout
# --------------------------------------------------------------------------------------------------
def test_the_script_combines_three_real_runs_as_their_own_files_say(smallest_runs, tmp_path):
    directories = [smallest_runs / f"run_{task_seed}" for task_seed in (1, 2, 3)]
    extract = summarize.main(
        [str(directory) for directory in directories]
        + ["--allow-differing-arguments", "--extract-output", str(tmp_path / "runs.json")]
        + ["--report-output", str(tmp_path / "report.md")]
    )
    report = (tmp_path / "report.md").read_text()
    files = [summarize.read_run(directory) for directory in directories]
    analysis = extract["analysis"]
    assert (analysis["task_seed_count"], analysis["run_count"]) == (3, 3)
    assert [difference["entry"] for difference in analysis["differences"]["arguments"]] == ["search_modes"]
    for claim_name, claim in analysis["primary_claims"].items():
        for family, statistics in claim["by_family"].items():
            numbers = []
            for _, _, summary in files:
                primary = summary["primary_analysis"]
                if not primary["available"] or primary["candidate_valid_on_selection_problems"] is False:
                    numbers.append(None)
                else:
                    numbers.append(primary["claims"][claim_name]["by_family"][family]["hodges_lehmann"]["estimate"])
            present = [number for number in numbers if number is not None]
            lower = sum(1 for number in present if number < 0.0)
            higher = sum(1 for number in present if number > 0.0)
            equal = len(present) - lower - higher
            without_a_rule = numbers.count(None)
            assert counts_of(statistics) == [lower, higher, equal, without_a_rule]
            assert without_a_rule == 1
            assert statistics["one_sided_sign_test_p_value"] == pytest.approx(
                one_sided_sign_test_by_scipy(lower, higher + equal + without_a_rule)
            )
    per_run_rows = table_after(report, "### Per run")
    for (_, selection, summary), run in zip(files[:2], extract["runs"][:2]):
        assert selection["selection_problem_set"] == "meta_training"
        best_tuned_seed = selection["best_tuned_seed"]["rule"]
        assert summary["primary_analysis"]["claims"][BEST_TUNED_SEED_CLAIM]["comparator"] == best_tuned_seed
        assert run["primary"]["claims"][BEST_TUNED_SEED_CLAIM]["comparator"] == best_tuned_seed
        rows = [
            row
            for row in per_run_rows
            if row["task seed"] == str(run["task_seed"]) and row["claim"] == f"`{BEST_TUNED_SEED_CLAIM}`"
        ]
        assert {row["comparator"] for row in rows} == {best_tuned_seed}
        assert all("best tuned seed chosen on the meta_training problems" in row["notes"] for row in rows)
    assert summarize.load_extract(tmp_path / "runs.json") == extract


def test_a_run_with_one_training_family_is_combined_and_its_family_is_named_in_the_singular(
    one_training_family_run, tmp_path
):
    """With one training family the p-value of a claim is the p-value of its family."""
    extract = summarize.main(
        [str(one_training_family_run), "--expected-task-seeds", "4", "--report-output", str(tmp_path / "report.md")]
    )
    report = (tmp_path / "report.md").read_text()
    assert extract["runs"][0]["primary_analysis"]["families"] == ["least_squares"]
    assert extract["runs"][0]["primary"]["available"] is True
    for claim in extract["analysis"]["primary_claims"].values():
        assert list(claim["by_family"]) == ["least_squares"]
        assert claim["claim_p_value"] == claim["by_family"]["least_squares"]["one_sided_sign_test_p_value"]
    assert " steps on the held-out problems of the training family least_squares, score field " in report
    assert {row["family"] for row in table_after(report, "### By training family over task seeds")} == {"least_squares"}
    # one run of one task seed: the counts are named in the singular
    readme_table = summarize.render_readme_table(extract)
    assert "Primary analysis over 1 task seed (1 run, commit " in readme_table
    assert "; with 1 task seed the adjusted p-value of a claim cannot go below " in readme_table
    failure_counts = extract["analysis"]["primary_claims"]["lower_than_constants_only"]["by_family"]["least_squares"][
        "failure_counts"
    ]
    problem_count = failure_counts["problem_count"]
    assert summarize._failure_text(failure_counts).startswith(
        f"{problem_count} {'problem' if problem_count == 1 else 'problems'} of 1 run; diverged: candidate "
    )
