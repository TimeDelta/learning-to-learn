"""Print, for both horizons of the run-0 summary at commit 57d8c65, every tuned seed's geometric means and the
paired comparison of the evolved rule with it, in both objectives."""

import json
import math

SUMMARY_PATH = "/tmp/claude-0/s/053510900313/scratchpad/baseline_run0/summary.json"

with open(SUMMARY_PATH) as handle:
    summary = json.load(handle)

print("arguments:", summary["arguments"])
for horizon_name, horizon_comparison in summary["comparison"].items():
    evolved_row = horizon_comparison["evolved"]
    print(f"\n{horizon_name}: evolved {evolved_row}")
    for seed_name, seed_row in horizon_comparison.items():
        if seed_name == "evolved":
            continue
        print(
            f"  {seed_name:10s} area {seed_row['geometric_mean_training_area_ratio']:.4f}"
            f" (mean log {seed_row['mean_training_area_log_ratio']:+.7f})"
            f" validation {seed_row['geometric_mean_final_validation_ratio']:.4f}"
            f" (mean log {seed_row['mean_final_validation_log_ratio']:+.7f})"
        )
        for objective_name in ("training_area", "final_validation"):
            print(f"      {objective_name}: {seed_row[objective_name]}")

print("\nfirst and last history entries:")
print(summary["history"][0])
print(summary["history"][-1])
print("history length", len(summary["history"]))
