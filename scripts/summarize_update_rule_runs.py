"""Summarize several runs of evolve_update_rules.py with the run as the unit of analysis.

    python scripts/summarize_update_rule_runs.py artifacts/update_rules/run_*/summary.json \
        --extract-output results/update_rules/runs.json
    python scripts/summarize_update_rule_runs.py --from-extract results/update_rules/runs.json

One run gives one evolved rule, so a statement about the search method ("evolution finds rules that beat
tuned standard optimizers") needs several runs with different seeds. For every run this script reads the
paired comparisons that the run stored (mean difference of log loss ratios over the held-out problems,
candidate minus other rule; negative means the candidate is better) and summarizes them across runs.

The other rule of a comparison is named before the held-out problems are looked at:

``constants_only``
    the rule of the evolution that could change constants but not structure;
``best tuned seed (random search)``
    of the ten seed rules after a random search over their hyperparameters, the one with the best value on
    the selection problems;
``best tuned seed (learning-rate grid)``
    the same choice among the seeds tuned over a learning-rate grid only.

Choosing the best seed on the held-out problems would favour the baseline and averaging over all seeds
would favour the evolved rule; the choice on the selection problems does neither.

Across runs the script reports the mean of the per-run differences, a percentile bootstrap interval for it
(runs are resampled), the number of runs in which the candidate is better or worse and the exact two-sided
sign test. The extract file holds the numbers every table is printed from, so the tables can be printed
again without the run directories.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from update_rule_statistics import bootstrap_mean_interval, sign_test_two_sided_p_value, wilcoxon_test  # noqa: E402

RANDOM_SEARCH_SUFFIX = "_random_search"
CANDIDATE_NAMES = ("evolved", "constants_only")
BASELINE_LABELS = (
    "constants_only",
    "best tuned seed (random search)",
    "best tuned seed (learning-rate grid)",
)
RETUNED_PREFIX = "update scale retuned, "


def load_summary(path: str) -> Dict:
    """Read a summary.json or summary.json.gz written by evolve_update_rules.py."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as handle:
        return json.load(handle)


def _selection_value(summary: Dict, rule_name: str) -> float:
    """Value of the rule's selected candidate on the selection problems; infinity when it was not valid there."""
    record = summary["selection"][rule_name]
    selection_values = record.get("selection_values") or []
    if not selection_values:
        return math.inf
    selected_index = record["selected_candidate_index"]
    if not record["valid_on_selection_problems"][selected_index] or selection_values[selected_index] is None:
        return math.inf
    return float(selection_values[selected_index])


def best_rule_on_selection_problems(summary: Dict, rule_names: Sequence[str]) -> Optional[str]:
    """The rule among ``rule_names`` with the lowest value on the selection problems (ties: by name)."""
    present_names = [name for name in rule_names if name in summary["selection"]]
    if not present_names:
        return None
    return min(present_names, key=lambda name: (_selection_value(summary, name), name))


def baseline_rule_names(summary: Dict) -> Dict[str, Optional[str]]:
    """Which rule each baseline label stands for in this run."""
    all_names = list(summary["rules"])
    random_search_names = [name for name in all_names if name.endswith(RANDOM_SEARCH_SUFFIX)]
    grid_names = [name for name in all_names if name not in CANDIDATE_NAMES and not name.endswith(RANDOM_SEARCH_SUFFIX)]
    return {
        "constants_only": "constants_only" if "constants_only" in all_names else None,
        "best tuned seed (random search)": best_rule_on_selection_problems(summary, random_search_names),
        "best tuned seed (learning-rate grid)": best_rule_on_selection_problems(summary, grid_names),
    }


def _comparison_blocks(summary: Dict) -> Dict[str, Dict]:
    """Every stored comparison under one name, e.g. 'held_out_30_steps' and
    'update scale retuned, held_out_30_steps' (the latter holds held-out families only)."""
    blocks = dict(summary["comparison"])
    for family_comparison in summary.get("comparison_update_scale_retuned", {}).values():
        for horizon_name, horizon_comparison in family_comparison.items():
            merged = blocks.setdefault(RETUNED_PREFIX + horizon_name, {"tests": {}, "rules": {}})
            for candidate_name, candidate_tests in horizon_comparison["tests"].items():
                merged["tests"].setdefault(candidate_name, {}).update(candidate_tests)
    return blocks


def _compact_test(test: Dict) -> Dict:
    return {
        "mean_difference": test["mean_difference"],
        "bootstrap_95_interval": test["bootstrap_95_interval"],
        "wilcoxon_two_sided_p": test["wilcoxon_two_sided_p"],
        "holm_adjusted_p": test.get("holm_adjusted_p"),
        "candidate_better_on_problems": test["candidate_better_on_problems"],
        "candidate_worse_on_problems": test["candidate_worse_on_problems"],
        "problems": test["problems"],
    }


def extract_run(summary: Dict) -> Dict:
    """The numbers of one run that the tables are printed from."""
    primary = summary["primary_endpoint"]
    score_field = primary["score_field"]
    baselines = baseline_rule_names(summary)
    # block name -> group name -> candidate name -> baseline label -> test
    effects: Dict[str, Dict] = {}
    for block_name, block in _comparison_blocks(summary).items():
        for candidate_name in CANDIDATE_NAMES:
            for group_name, group_tests in block["tests"].get(candidate_name, {}).items():
                field_tests = group_tests.get(score_field)
                if field_tests is None:
                    continue
                for baseline_label, baseline_name in baselines.items():
                    if baseline_name is None or baseline_name == candidate_name or baseline_name not in field_tests:
                        continue
                    effects.setdefault(block_name, {}).setdefault(group_name, {}).setdefault(candidate_name, {})[
                        baseline_label
                    ] = {"baseline_rule": baseline_name, **_compact_test(field_tests[baseline_name])}
    primary_block = summary["comparison"][primary["comparison"]]
    primary_field_tests = (
        primary_block["tests"].get(primary["candidate"], {}).get(primary["group"], {}).get(score_field)
    )
    primary_tests = None
    if primary_field_tests is not None:
        primary_tests = {
            "summary": primary_field_tests["summary"],
            "against": {
                other_name: _compact_test(test)
                for other_name, test in primary_field_tests.items()
                if other_name != "summary"
            },
        }
    evolutions = summary.get("evolutions", {})
    return {
        "task_seed": summary["arguments"]["task_seed"],
        "search_seed": summary["arguments"]["search_seed"],
        "arguments": summary["arguments"],
        "environment": summary.get("environment", {}),
        "primary_endpoint": primary,
        "baseline_rules": baselines,
        "effects": effects,
        "primary_tests": primary_tests,
        "rules": {
            candidate_name: {
                "formula": evolutions[candidate_name]["rule"],
                "is_structurally_new": evolutions[candidate_name]["rule_is_structurally_new"],
                "complexity": evolutions[candidate_name]["rule_complexity"],
                "distinct_rules_run": evolutions[candidate_name]["distinct_rules_run"],
                "genomes_evaluated": evolutions[candidate_name]["genomes_evaluated"],
            }
            for candidate_name in CANDIDATE_NAMES
            if candidate_name in evolutions
        },
        "diverged_problems": {
            block_name: {
                rule_name: rule_row["diverged_problems"]
                for rule_name, rule_row in block["rules"].items()
                if rule_row.get("diverged_problems")
            }
            for block_name, block in summary["comparison"].items()
        },
        "seconds": summary.get("seconds", {}),
    }


def across_run_statistics(differences: Sequence[float]) -> Dict:
    """Summary of one difference per run; the run is the unit of analysis."""
    values = np.asarray([value for value in differences if value is not None], dtype=float)
    if values.size == 0:
        return {"runs": 0}
    interval_lower, interval_upper = bootstrap_mean_interval(values)
    wilcoxon_p_value, wilcoxon_method = wilcoxon_test(values, np.zeros_like(values))
    return {
        "runs": int(values.size),
        "mean_difference": float(values.mean()),
        "median_difference": float(np.median(values)),
        "bootstrap_95_interval": [interval_lower, interval_upper],
        "runs_candidate_better": int((values < 0).sum()),
        "runs_candidate_worse": int((values > 0).sum()),
        "sign_test_two_sided_p": sign_test_two_sided_p_value(values),
        "wilcoxon_two_sided_p": wilcoxon_p_value,
        "wilcoxon_method": wilcoxon_method,
    }


def _effect(run: Dict, block_name: str, group_name: str, candidate_name: str, baseline_label: str) -> Optional[Dict]:
    return run["effects"].get(block_name, {}).get(group_name, {}).get(candidate_name, {}).get(baseline_label)


def comparison_rows(runs: Sequence[Dict]) -> List[Tuple[str, str]]:
    """(block name, group name) of every stored comparison: the primary one first, retuned blocks last."""
    if not runs:
        return []
    primary = runs[0]["primary_endpoint"]
    seen: List[Tuple[str, str]] = []
    for run in runs:
        for block_name, groups in run["effects"].items():
            for group_name in groups:
                if (block_name, group_name) not in seen:
                    seen.append((block_name, group_name))

    def order(row: Tuple[str, str]):
        block_name, group_name = row
        return (
            block_name.startswith(RETUNED_PREFIX),
            block_name.replace(RETUNED_PREFIX, "") != primary["comparison"],
            block_name,
            group_name != primary["group"],
            group_name,
        )

    return sorted(seen, key=order)


def aggregate_runs(runs: Sequence[Dict]) -> Dict:
    """Across-run statistics for every comparison, candidate and baseline that a run stored."""
    across: Dict[str, Dict] = {}
    for block_name, group_name in comparison_rows(runs):
        for candidate_name in CANDIDATE_NAMES:
            for baseline_label in BASELINE_LABELS:
                differences = [
                    effect["mean_difference"]
                    for effect in (_effect(run, block_name, group_name, candidate_name, baseline_label) for run in runs)
                    if effect is not None
                ]
                if differences:
                    across.setdefault(block_name, {}).setdefault(group_name, {}).setdefault(candidate_name, {})[
                        baseline_label
                    ] = across_run_statistics(differences)
    return {
        "runs": len(runs),
        "task_seeds": [run["task_seed"] for run in runs],
        "search_seeds": [run["search_seed"] for run in runs],
        "commits": sorted({run["environment"].get("commit") for run in runs if run["environment"].get("commit")}),
        "primary_endpoint": runs[0]["primary_endpoint"] if runs else None,
        "across_runs": across,
    }


def _format_difference(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:+.3f}"


def _format_interval(interval: Optional[Sequence[float]]) -> str:
    if not interval or interval[0] is None or interval[1] is None:
        return "n/a"
    return f"[{interval[0]:+.3f}, {interval[1]:+.3f}]"


def _format_p_value(p_value: Optional[float]) -> str:
    if p_value is None:
        return "n/a"
    return f"{p_value:.3f}" if p_value >= 0.001 else f"{p_value:.1e}"


def render_per_run_table(runs: Sequence[Dict]) -> str:
    """One row per run: the evolved rule against each named baseline in the primary comparison."""
    primary = runs[0]["primary_endpoint"]
    lines = [
        "| task seed | search seed | new structure |"
        + "".join(f" evolved minus {label} |" for label in BASELINE_LABELS)
        + " evolved mean lower than every tuned seed (largest p) |",
        "|---|---|---|" + "---|" * (len(BASELINE_LABELS) + 1),
    ]
    for run in runs:
        cells = []
        for baseline_label in BASELINE_LABELS:
            effect = _effect(run, primary["comparison"], primary["group"], "evolved", baseline_label)
            if effect is None:
                cells.append("n/a")
                continue
            rule_note = "" if baseline_label == "constants_only" else f"; {effect['baseline_rule']}"
            cells.append(
                f"{_format_difference(effect['mean_difference'])} {_format_interval(effect['bootstrap_95_interval'])}"
                f" (Holm p {_format_p_value(effect['holm_adjusted_p'])}{rule_note})"
            )
        primary_tests = run.get("primary_tests")
        if primary_tests is None:
            against_all = "n/a"
        else:
            is_lower = primary_tests["summary"]["candidate_mean_is_lower_than_every_baseline"]
            largest_p_value = _format_p_value(primary_tests["summary"]["largest_p_over_baselines"])
            tuned_seed_count = primary_tests["summary"]["baselines"]
            against_all = f"{'yes' if is_lower else 'no'}, {tuned_seed_count} tuned seeds ({largest_p_value})"
        rule = run["rules"].get("evolved", {})
        is_new = "yes" if rule.get("is_structurally_new") else "no"
        lines.append(
            f"| {run['task_seed']} | {run['search_seed']} | {is_new} | " + " | ".join(cells) + f" | {against_all} |"
        )
    return "\n".join(lines)


def render_across_run_table(aggregate: Dict, runs: Sequence[Dict], candidate_name: str) -> str:
    """One row per comparison and one column per baseline: mean difference over runs [95% interval], runs
    in which the candidate is better / worse, sign test p."""
    baseline_labels = [label for label in BASELINE_LABELS if label != candidate_name]
    lines = [
        "| held-out comparison | problems |"
        + "".join(f" {candidate_name} minus {label} |" for label in baseline_labels),
        "|---|---|" + "---|" * len(baseline_labels),
    ]
    for block_name, group_name in comparison_rows(runs):
        statistics_by_label = aggregate["across_runs"].get(block_name, {}).get(group_name, {}).get(candidate_name, {})
        if not statistics_by_label:
            continue
        cells = []
        for baseline_label in baseline_labels:
            statistics = statistics_by_label.get(baseline_label)
            if not statistics or not statistics.get("runs"):
                cells.append("n/a")
                continue
            cells.append(
                f"{_format_difference(statistics['mean_difference'])}"
                f" {_format_interval(statistics['bootstrap_95_interval'])};"
                f" {statistics['runs_candidate_better']} / {statistics['runs_candidate_worse']};"
                f" p {_format_p_value(statistics['sign_test_two_sided_p'])}"
            )
        lines.append(f"| {block_name} | {group_name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_report(runs: Sequence[Dict], aggregate: Dict) -> str:
    """The Markdown report: per-run primary comparison, across-run tables and the rules found."""
    if not runs:
        return "No runs."
    primary = runs[0]["primary_endpoint"]
    sections = [
        f"Runs: {len(runs)}. Score: `{primary['score_field']}`. A difference is the candidate's mean log loss ratio"
        " over held-out problems minus the other rule's; negative means the candidate is better. In the group"
        f" `{primary['group']}` every problem's value is divided by the between-seed standard deviation of its"
        " family, so the unit is that standard deviation.",
        "",
        f"Primary comparison of each run (`{primary['comparison']}`, `{primary['group']}`), with a 95% bootstrap"
        " interval over problems:",
        "",
        render_per_run_table(runs),
        "",
        "Across runs, evolved rule (mean difference over runs [95% bootstrap interval over runs]; runs in which"
        " the evolved rule is better / worse; two-sided sign test):",
        "",
        render_across_run_table(aggregate, runs, "evolved"),
        "",
        "Across runs, constants-only rule:",
        "",
        render_across_run_table(aggregate, runs, "constants_only"),
        "",
        "Rules returned by the full search:",
        "",
    ]
    for run in runs:
        rule = run["rules"].get("evolved")
        if rule is None:
            continue
        novelty = "new structure" if rule["is_structurally_new"] else "structure of a seed"
        sections.append(
            f"- task seed {run['task_seed']}, search seed {run['search_seed']} ({novelty}, complexity"
            f" {rule['complexity']}):"
        )
        sections.append("")
        sections.append("  ```")
        sections.extend("  " + line for line in rule["formula"].splitlines())
        sections.append("  ```")
    return "\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("summaries", nargs="*", help="summary.json or summary.json.gz files, one per run")
    parser.add_argument("--from-extract", default=None, help="Print the tables of an extract file written earlier.")
    parser.add_argument("--extract-output", default=None, help="Write the numbers behind the tables to this file.")
    args = parser.parse_args()
    if bool(args.summaries) == bool(args.from_extract):
        parser.error("give either summary files or --from-extract")
    if args.from_extract:
        with open(args.from_extract) as handle:
            runs = json.load(handle)["runs"]
    else:
        runs = [extract_run(load_summary(path)) for path in args.summaries]
    runs.sort(key=lambda run: (run["task_seed"], run["search_seed"]))
    aggregate = aggregate_runs(runs)
    if args.extract_output:
        os.makedirs(os.path.dirname(os.path.abspath(args.extract_output)), exist_ok=True)
        with open(args.extract_output, "w") as handle:
            json.dump({"runs": runs, "aggregate": aggregate}, handle, indent=1)
            handle.write("\n")
    print(render_report(runs, aggregate))


if __name__ == "__main__":
    main()
