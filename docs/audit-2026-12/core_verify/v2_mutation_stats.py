"""core-2 (1) and core-4: one mutate() on tuned seeds, verifier's own classification.

    v2_mutation_stats.py count           -> only the fraction of children with a non-weight change (no scoring)
    v2_mutation_stats.py score SEEDS CHILDREN RANDOM_SEED OUT.pkl
"""
import copy
import pickle
import random
import sys

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify")
from vcommon import VERIFY, live_complexity, live_shape, make_config

import numpy as np
import torch

import evolve_update_rules as eur
import update_rule_graph as urg

config = make_config()
genome_config = config.genome_config
urg.build_seed_genomes(genome_config)
with open(f"{VERIFY}/tuned_mine.pkl", "rb") as handle:
    tuned = pickle.load(handle)


def gene_changes(parent, child):
    """(weight_changed, non_weight_changed)"""
    weight_changed = False
    non_weight = set(parent.connections) != set(child.connections) or set(parent.nodes) != set(child.nodes)
    for key in set(parent.connections) & set(child.connections):
        a, b = parent.connections[key], child.connections[key]
        if a.weight != b.weight:
            weight_changed = True
        if a.enabled != b.enabled:
            non_weight = True
    for key in set(parent.nodes) & set(child.nodes):
        a, b = parent.nodes[key], child.nodes[key]
        if (a.bias, a.response, a.activation, a.aggregation) != (b.bias, b.response, b.activation, b.aggregation):
            non_weight = True
    return weight_changed, non_weight


mode = sys.argv[1]
if mode == "count":
    random.seed(12345)
    children_per_seed = 4000
    print(f"fraction of one-mutate() children with a non-weight gene change ({children_per_seed} per seed), nodes/edges of the seed")
    for name, seed in tuned.items():
        non_weight_count = weight_only = unchanged = 0
        for _ in range(children_per_seed):
            child = copy.deepcopy(seed)
            child.mutate(genome_config)
            weight_changed, non_weight = gene_changes(seed, child)
            non_weight_count += non_weight
            weight_only += weight_changed and not non_weight
            unchanged += (not weight_changed) and (not non_weight)
        print(f"  {name:10s} nodes={len(seed.nodes):2d} edges={len(seed.connections):2d}  non-weight change {non_weight_count / children_per_seed:.3f}"
              f"  weights only {weight_only / children_per_seed:.3f}  no gene changed {unchanged / children_per_seed:.3f}")
    sys.exit(0)

seed_names, children_per_seed, random_seed, output = sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
problems = eur.make_problems(8, random_seed=1_000)
random.seed(random_seed)
seed_signatures = {eur.structure_signature(seed) for seed in tuned.values()}
records = []
for name in seed_names:
    seed = tuned[name]
    parent_score = eur.score_rule(seed, genome_config, problems, 30)
    for _ in range(children_per_seed):
        child = copy.deepcopy(seed)
        child.mutate(genome_config)
        weight_changed, non_weight = gene_changes(seed, child)
        if weight_changed or non_weight:
            score = eur.score_rule(child, genome_config, problems, 30)
        else:
            score = parent_score
        diverged = any(value >= eur.LOG_RATIO_CAP for value in score.per_problem_training_area_log_ratio) or not score.per_problem_training_area_log_ratio
        same_losses = (
            score.per_problem_training_area_log_ratio == parent_score.per_problem_training_area_log_ratio
            and score.per_problem_final_validation_log_ratio == parent_score.per_problem_final_validation_log_ratio
        )
        records.append(
            {
                "seed": name,
                "weight_changed": weight_changed,
                "non_weight": non_weight,
                "valid": score.valid,
                "diverged": diverged,
                "same_losses": same_losses,
                "better_area": score.valid and not diverged and score.training_area_log_ratio < parent_score.training_area_log_ratio,
                "signature_changed_vs_parent": eur.structure_signature(child) != eur.structure_signature(seed),
                "signature_not_a_seed": eur.structure_signature(child) not in seed_signatures,
                "live_shape_same_as_parent": live_shape(child) == live_shape(seed),
                "rule_complexity": urg.rule_complexity(child),
                "live_complexity": live_complexity(child),
            }
        )
with open(output, "wb") as handle:
    pickle.dump(records, handle)
print("wrote", len(records), "records to", output)
