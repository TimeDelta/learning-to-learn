"""Summarize one or more outputs of q3_mutation_stats.py.

Run: /home/user/.venvs/ltl/bin/python q3_summarize.py OUT1.json [OUT2.json ...]
"""
import json
import sys
from collections import Counter, defaultdict

CLASSES = [
    "identical to parent",
    "learns, better area than parent",
    "learns, worse area than parent",
    "does not learn",
    "non-finite",
]
SHORT = ["identical", "better", "worse", "no-learn", "non-finite"]

records = []
arguments = None
for path in sys.argv[1:]:
    with open(path) as handle:
        payload = json.load(handle)
    arguments = payload["arguments"]
    records.extend(payload["records"])
print(f"benchmark={arguments['benchmark']} records={len(records)}")


def table(title, key_function, rows=None, minimum=1):
    groups = defaultdict(list)
    for record in records:
        for key in key_function(record):
            groups[key].append(record)
    print(f"\n{title}")
    header = f"  {'':46s} {'n':>5s} {'genes':>6s} {'struct':>6s} " + " ".join(f"{name:>10s}" for name in SHORT) + f" {'both':>6s}"
    print(header)
    order = rows if rows is not None else sorted(groups)
    for key in order:
        group = groups.get(key, [])
        if len(group) < minimum:
            continue
        count = len(group)
        classes = Counter(record["class"] for record in group)
        both = sum(
            1
            for record in group
            if record["class"] == "learns, better area than parent"
            and record["final"] is not None
            and record["final"] < record["parent_final"]
        )
        print(
            f"  {str(key):46s} {count:5d} {sum(r['genes_changed'] for r in group) / count:6.2f}"
            f" {sum(r['structure_changed'] for r in group) / count:6.2f} "
            + " ".join(f"{classes.get(name, 0) / count:10.2f}" for name in CLASSES)
            + f" {both / count:6.2f}"
        )


print(
    "columns: n children; fraction with any gene changed; fraction with structure_signature changed; then the"
    " fraction in each class\n(identical = same losses and parameters as the parent; better/worse = learns and"
    " training-loss area below/above the parent's;\n no-learn = finite but final loss not below the initial"
    " (quadratic) or score_rule.valid False (pipeline); both = better area AND lower final loss than parent)"
)
operators = sorted({record["operator"] for record in records})
if operators == ["full"]:
    table("full mutate(): all seeds", lambda record: ["all seeds"])
    table("full mutate(): by seed", lambda record: [record["seed"]], rows=list(dict.fromkeys(r["seed"] for r in records)))
    table(
        "full mutate(): by number of distinct mutation events in the child",
        lambda record: [f"{min(len(record['events']), 4)}{'+' if len(record['events']) >= 4 else ''} event types"],
    )
    table("full mutate(): children in which the event occurred (events overlap)", lambda record: record["events"])
    table(
        "full mutate(): children with exactly one event type",
        lambda record: [f"only {record['events'][0]}"] if len(record["events"]) == 1 else [],
    )
    counts = [len(record["events"]) for record in records]
    print(f"\nmean number of distinct event types per child: {sum(counts) / len(counts):.2f}")
    by_seed = defaultdict(list)
    for record in records:
        by_seed[record["seed"]].append(len(record["events"]))
    print("mean event types per child by seed: " + ", ".join(f"{k}={sum(v) / len(v):.2f}" for k, v in by_seed.items()))
else:
    table("forced single operator: all seeds", lambda record: [record["operator"]],
          rows=[op for op in ["add_node", "delete_node", "add_connection", "delete_connection", "weight",
                              "enabled_flip", "bias", "activation", "aggregation"] if op in operators])
    table(
        "forced single operator, by detail",
        lambda record: [f"{record['operator']}: {record['detail']}"] if record["detail"] else [],
    )
    table(
        "forced single operator, simple seeds (sgd, sign_sgd, momentum, nesterov, lion)",
        lambda record: [record["operator"]] if record["seed"] in ("sgd", "sign_sgd", "momentum", "nesterov", "lion") else [],
    )
    table(
        "forced single operator, adaptive seeds (adagrad, rmsprop, adam, adamw, adabelief)",
        lambda record: [record["operator"]] if record["seed"] in ("adagrad", "rmsprop", "adam", "adamw", "adabelief") else [],
    )
