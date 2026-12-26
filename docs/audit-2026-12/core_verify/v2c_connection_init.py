"""core-2 (3): the same added connection with the configured initial weight N(0, 0.1) and with a small weight
sign * 10**U(-4, -2). Verifier's own paired test; 4 meta-training problems, 30 steps.

    v2c_connection_init.py ADDITIONS_PER_SEED RANDOM_SEED OUT.pkl
"""
import copy
import pickle
import random
import sys

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify")
from vcommon import VERIFY, make_config

import evolve_update_rules as eur
import update_rule_graph as urg

config = make_config()
gc = config.genome_config
urg.build_seed_genomes(gc)
with open(f"{VERIFY}/tuned_mine.pkl", "rb") as handle:
    tuned = pickle.load(handle)
problems = eur.make_problems(4, random_seed=1_000)
per_seed, random_seed, output = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
SCALARS = {urg.INPUT_KEY_BY_NAME[name] for name in ("loss", "previous_loss", "step")}


def classify(score, parent):
    diverged = (not score.per_problem_training_area_log_ratio) or any(value >= eur.LOG_RATIO_CAP for value in score.per_problem_training_area_log_ratio)
    if diverged:
        return "non-finite"
    if (score.per_problem_training_area_log_ratio == parent.per_problem_training_area_log_ratio
            and score.per_problem_final_validation_log_ratio == parent.per_problem_final_validation_log_ratio):
        return "identical"
    if not score.valid:
        return "not valid"
    return "better" if score.training_area_log_ratio < parent.training_area_log_ratio else "worse"


random.seed(random_seed)
records = []
for name, seed in tuned.items():
    parent = eur.score_rule(seed, gc, problems, 30)
    done = 0
    while done < per_seed:
        configured = copy.deepcopy(seed)
        before = set(configured.connections)
        configured.mutate_add_connection(gc)
        added = set(configured.connections) - before
        if not added:
            continue  # the operator did not add anything (existing key, two outputs, cycle): draw again
        done += 1
        (key,) = added
        small = copy.deepcopy(configured)
        small.connections[key].weight = random.choice((-1.0, 1.0)) * 10.0 ** random.uniform(-4.0, -2.0)
        source = "scalar input" if key[0] in SCALARS else ("tensor input" if key[0] < 0 else "node")
        records.append(
            {
                "seed": name,
                "source": source,
                "configured_weight": configured.connections[key].weight,
                "configured": classify(eur.score_rule(configured, gc, problems, 30), parent),
                "small": classify(eur.score_rule(small, gc, problems, 30), parent),
            }
        )
with open(output, "wb") as handle:
    pickle.dump(records, handle)
print("wrote", len(records))
