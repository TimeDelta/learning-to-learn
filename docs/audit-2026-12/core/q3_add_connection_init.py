"""Q3/Q4: does the initial weight of an added connection decide whether the child survives?

For each trial one connection is added to a tuned seed with DefaultGenome.mutate_add_connection (retried until a
connection is really added). The child is scored twice: with the weight neat-python drew (N(0, 0.1), from
weight_init_mean/weight_init_stdev in neat-config-update-rules) and with the same sign but a magnitude drawn
log-uniformly from [1e-4, 1e-2]. Problems: make_problems(4, 1000), 30 steps, evolve_update_rules.score_rule.

Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_add_connection_init.py [trials_per_seed]
"""
import copy
import math
import os
import pickle
import random
import sys
from collections import Counter, defaultdict

SCRATCH = "/tmp/claude-0/s/053510900313/scratchpad/audit/core"
sys.path.insert(0, SCRATCH)
from common import make_config

import evolve_update_rules as eur
import update_rule_graph as urg

trials_per_seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20
config = make_config()
genome_config = config.genome_config
urg.build_seed_genomes(genome_config)
with open(os.path.join(SCRATCH, "tuned_pipeline8.pkl"), "rb") as handle:
    tuned = pickle.load(handle)
problems = eur.make_problems(4, random_seed=1_000)
SCALARS = {urg.INPUT_KEY_BY_NAME[name] for name in ("loss", "previous_loss", "step")}
CAP = math.log(1.0e3)


def outcome(genome):
    score = eur.score_rule(genome, genome_config, problems, 30)
    finite = all(value < CAP for value in score.per_problem_training_area_log_ratio)
    return score, finite, tuple(score.per_problem_training_area_log_ratio) + tuple(
        score.per_problem_final_validation_log_ratio
    )


def classify(parent, child):
    parent_score, _, parent_print = parent
    child_score, finite, child_print = child
    if not finite:
        return "non-finite"
    if child_print == parent_print:
        return "identical"
    if not child_score.valid:
        return "not valid"
    return "better" if child_score.training_area_log_ratio < parent_score.training_area_log_ratio else "worse"


random.seed(0)
results = defaultdict(Counter)  # (arm, source kind) -> class counts
for name, seed in tuned.items():
    parent = outcome(seed)
    for _ in range(trials_per_seed):
        for _attempt in range(50):
            child = copy.deepcopy(seed)
            before = set(child.connections)
            child.mutate_add_connection(genome_config)
            added = set(child.connections) - before
            if added:
                break
        else:
            continue
        (key,) = added
        source = key[0]
        kind = "scalar input" if source in SCALARS else ("tensor input" if source < 0 else "node")
        default_child = outcome(child)
        default_class = classify(parent, default_child)
        small = copy.deepcopy(child)
        sign = 1.0 if child.connections[key].weight >= 0 else -1.0
        small.connections[key].weight = sign * 10 ** random.uniform(-4.0, -2.0)
        small_class = classify(parent, outcome(small))
        for group in ("all", kind):
            results[("N(0, 0.1) [config]", group)][default_class] += 1
            results[("magnitude 1e-4..1e-2", group)][small_class] += 1
            if default_class != "identical":
                results[("N(0, 0.1) [config], functional only", group)][default_class] += 1
                results[("magnitude 1e-4..1e-2, functional only", group)][small_class] += 1

classes = ["identical", "better", "worse", "not valid", "non-finite"]
print(f"{'arm':42s} {'source':13s} {'n':>4s} " + " ".join(f"{name:>10s}" for name in classes))
for (arm, group), counts in sorted(results.items(), key=lambda item: (item[0][1], item[0][0])):
    total = sum(counts.values())
    print(f"{arm:42s} {group:13s} {total:4d} " + " ".join(f"{counts.get(name, 0) / total:10.2f}" for name in classes))
