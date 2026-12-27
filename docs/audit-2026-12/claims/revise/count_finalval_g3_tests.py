"""Count the tests of the 3-generation final_validation run of commit 57d8c65 (method audit) by objective, and
print the smallest p-values of each objective with their win counts."""

import json

SUMMARY_PATH = "/tmp/claude-0/s/053510900313/scratchpad/audit/method/finalval_g3/summary.json"

with open(SUMMARY_PATH) as handle:
    summary = json.load(handle)
print("arguments:", {key: summary["arguments"][key] for key in
                     ("generations", "held_out_tasks", "random_seed", "selection_objective")})
print("evolved rule:", summary["evolved_rule"])
for objective in ("final_validation", "training_area"):
    tests = []
    for horizon_name, rows_by_seed in summary["comparison"].items():
        for seed_name, row in rows_by_seed.items():
            if objective not in row:
                print(f"   ({horizon_name} {seed_name} holds no test: keys {sorted(row)[:4]} ...)")
                continue
            test = row[objective]
            tests.append((test["wilcoxon_two_sided_p"], horizon_name, seed_name, test["evolved_better_on_problems"],
                          test["problems"]))
    tests.sort()
    print(f"{objective}: {len(tests)} tests")
    for p_value, horizon_name, seed_name, better, problems in tests[:3]:
        print(f"   {horizon_name} {seed_name}: evolved better on {better}/{problems}, two-sided p {p_value:.5g}")
