"""core-2 (2): one forced operator per child, verifier's own implementation.

    v2b_operators.py CHILDREN_PER_SEED RANDOM_SEED OUT.pkl [operator,operator,...]

Scored with score_rule on the first 4 meta-training problems, 30 steps (as in the finding).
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
children_per_seed, random_seed, output = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
ALL = ["add_node", "delete_node", "add_connection", "delete_connection", "weight", "enabled_flip", "bias", "activation", "aggregation"]
operators = sys.argv[4].split(",") if len(sys.argv) > 4 else ALL


class ForcedWeightConfig:
    """What LogScaleConnectionGene.mutate reads, with the weight draw forced and the enabled draw off."""

    weight_mutate_rate = 1.0
    enabled_mutate_rate = 0.0
    weight_min_value = gc.weight_min_value
    weight_max_value = gc.weight_max_value


def apply(child, operator):
    if operator == "add_node":
        child.mutate_add_node(gc)
    elif operator == "delete_node":
        child.mutate_delete_node(gc)
    elif operator == "add_connection":
        child.mutate_add_connection(gc)
    elif operator == "delete_connection":
        child.mutate_delete_connection()
    elif operator == "weight":
        random.choice(list(child.connections.values())).mutate(ForcedWeightConfig)
    elif operator == "enabled_flip":
        gene = random.choice(list(child.connections.values()))
        gene.enabled = not gene.enabled
    elif operator == "bias":
        node = random.choice(list(child.nodes.values()))
        node.bias = max(gc.bias_min_value, min(gc.bias_max_value, node.bias + random.gauss(0.0, gc.bias_mutate_power)))
    elif operator == "activation":
        node = random.choice(list(child.nodes.values()))
        node.activation = random.choice([name for name in gc.activation_options if name != node.activation])
    elif operator == "aggregation":
        node = random.choice(list(child.nodes.values()))
        node.aggregation = random.choice([name for name in gc.aggregation_options if name != node.aggregation])
    else:
        raise ValueError(operator)


random.seed(random_seed)
parent_scores = {name: eur.score_rule(seed, gc, problems, 30) for name, seed in tuned.items()}
records = []
for operator in operators:
    for name, seed in tuned.items():
        parent = parent_scores[name]
        for _ in range(children_per_seed):
            child = copy.deepcopy(seed)
            apply(child, operator)
            score = eur.score_rule(child, gc, problems, 30)
            diverged = (not score.per_problem_training_area_log_ratio) or any(value >= eur.LOG_RATIO_CAP for value in score.per_problem_training_area_log_ratio)
            identical = (
                score.per_problem_training_area_log_ratio == parent.per_problem_training_area_log_ratio
                and score.per_problem_final_validation_log_ratio == parent.per_problem_final_validation_log_ratio
            )
            if diverged:
                outcome = "non-finite"
            elif identical:
                outcome = "identical"
            elif not score.valid:
                outcome = "not valid"
            elif score.training_area_log_ratio < parent.training_area_log_ratio:
                outcome = "better"
            else:
                outcome = "worse"
            records.append({"operator": operator, "seed": name, "outcome": outcome})
with open(output, "wb") as handle:
    pickle.dump(records, handle)
print("wrote", len(records))
