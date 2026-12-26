"""Verifier's evolution harness for core-1 / core-2 / core-4.

    v_evolve.py ARM GENERATIONS RANDOM_SEED [SNAPSHOT_GENERATIONS comma separated]

ARM: full (repository config), weights_only (8 non-weight rates set to 0), proposed (auditor's
proposed_operators.py + enabled_mutate_rate 0), single_structural (repository config with neat-python's
single_structural_mutation = true; my own extra arm).
Follows evolve_update_rules.main(): seed python/numpy/torch first, then config, problems, tuned seeds, evolve().
"""
import copy
import os
import pickle
import random
import sys
import time

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify")
from vcommon import AUDIT, STRUCTURAL_RATES, VERIFY, live_complexity, live_shape, make_config, write_config

import numpy as np
import torch
from scipy.stats import wilcoxon

import evolve_update_rules as eur
import update_rule_graph as urg

arm, generations, random_seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
snapshots = [int(value) for value in sys.argv[4].split(",")] if len(sys.argv) > 4 else []
snapshots = sorted(set(snapshots + [generations]))

random.seed(random_seed)
np.random.seed(random_seed)
torch.manual_seed(random_seed)

genome_class = urg.UpdateRuleGenome
if arm == "full":
    config_path = os.path.join("/home/user/learning-to-learn", "neat-config-update-rules")
elif arm == "weights_only":
    config_path = write_config(f"cfg-weights-only-{os.getpid()}", {name: "0.0" for name in STRUCTURAL_RATES})
elif arm == "proposed":
    sys.path.insert(0, AUDIT)
    import proposed_operators

    genome_class = proposed_operators.UpdateRuleGenome
    config_path = write_config(f"cfg-proposed-{os.getpid()}", {"enabled_mutate_rate": "0.0"})
elif arm == "single_structural":
    text_path = write_config(f"cfg-single-{os.getpid()}", {})
    with open(text_path) as handle:
        text = handle.read().replace("enabled_default         = True", "enabled_default         = True\nsingle_structural_mutation = true")
    assert "single_structural_mutation = true" in text
    with open(text_path, "w") as handle:
        handle.write(text)
    config_path = text_path
else:
    raise SystemExit(f"unknown arm {arm}")
config = make_config(config_path, genome_class)
genome_config = config.genome_config

meta_train = eur.make_problems(8, random_seed=1_000)
held_out = eur.make_problems(40, random_seed=2_000_000)
urg.build_seed_genomes(genome_config)  # node counter side effect of tune_seed_learning_rates
with open(os.path.join(VERIFY, "tuned_mine.pkl"), "rb") as handle:
    tuned = pickle.load(handle)
if genome_class is not urg.UpdateRuleGenome:
    for genome in tuned.values():
        genome.__class__ = genome_class

seed_signatures = {eur.structure_signature(seed) for seed in tuned.values()}
seed_shapes = {live_shape(seed): name for name, seed in tuned.items()}

per_generation = []
best_so_far = {"genome": None, "area": None}
snapshot_genomes = {}
original_assign = eur.assign_pareto_fitness


def recording_assign(genomes, scores, selection_objective="training_area"):
    original_assign(genomes, scores, selection_objective)
    valid = [genome for genome in genomes if scores[genome.key].valid]
    for genome in genomes:  # same rule as evolve(): first strictly better valid genome wins
        score = scores[genome.key]
        if score.valid and (best_so_far["area"] is None or score.training_area_log_ratio < best_so_far["area"]):
            best_so_far["genome"] = copy.deepcopy(genome)
            best_so_far["area"] = score.training_area_log_ratio
    new_by_signature = [genome for genome in valid if eur.structure_signature(genome) not in seed_signatures]
    per_generation.append(
        {
            "valid": len(valid),
            "population": len(genomes),
            "signature_new": len(new_by_signature),
            "signature_new_but_seed_live_shape": sum(1 for genome in new_by_signature if live_shape(genome) in seed_shapes),
            "best_area": best_so_far["area"],
            "evaluations": len(genomes),
        }
    )
    if len(per_generation) in snapshots:
        snapshot_genomes[len(per_generation)] = copy.deepcopy(best_so_far["genome"])


eur.assign_pareto_fitness = recording_assign
start = time.perf_counter()
best_genome, best_score, history = eur.evolve(config, tuned, meta_train, 30, generations, "training_area")
elapsed = time.perf_counter() - start

print(f"arm={arm} generations={generations} random_seed={random_seed} ({elapsed:.0f}s)")
print("gen: valid/pop | 'structurally new' by structure_signature (evolve's own count) | of those, live shape of a seed | best meta-train area so far")
for index, (row, repo_row) in enumerate(zip(per_generation, history)):
    assert repo_row["structurally_new"] == row["signature_new"]
    print(f"  {index:2d}: {row['valid']:2d}/{row['population']}  new {row['signature_new']:2d}  mislabelled {row['signature_new_but_seed_live_shape']:2d}  best {row['best_area']:.4f}")
print("total rule evaluations:", sum(row["evaluations"] for row in per_generation))
assert best_so_far["area"] == best_score.training_area_log_ratio

seed_scores_30 = {name: eur.score_rule(tuned[name], genome_config, held_out, 30) for name in ("adabelief", "adam")}
seed_scores_150 = {name: eur.score_rule(tuned[name], genome_config, held_out, 150) for name in ("adabelief",)}
results = {}
for generation_count in snapshots:
    genome = snapshot_genomes[generation_count]
    print(f"\nbest rule after {generation_count} generations:")
    print("  " + urg.describe_update_rule(genome).replace("\n", "\n  "))
    signature_new = eur.structure_signature(genome) not in seed_signatures
    print(f"  structure_signature says new: {signature_new}; live shape equals seed: {seed_shapes.get(live_shape(genome), 'NONE (new live structure)')}")
    print(f"  rule_complexity {urg.rule_complexity(genome)}; live complexity {live_complexity(genome)}")
    row = {}
    for steps, seed_scores in ((30, seed_scores_30), (150, seed_scores_150)):
        score = eur.score_rule(genome, genome_config, held_out, steps)
        mine = np.array(score.per_problem_training_area_log_ratio)
        line = f"  held-out {steps:3d} steps: area={np.exp(score.training_area_log_ratio):.4f} validation={np.exp(score.final_validation_log_ratio):.4f}"
        for name, seed_score in seed_scores.items():
            other = np.array(seed_score.per_problem_training_area_log_ratio)
            p_value = wilcoxon(mine, other).pvalue if np.any(mine != other) else 1.0
            line += (f" | {name} area={np.exp(seed_score.training_area_log_ratio):.4f}, rule faster on "
                     f"{int((mine < other).sum())}/40 (p={p_value:.3g})")
        print(line)
        row[steps] = {"area_log": score.training_area_log_ratio, "per_problem": list(mine)}
    results[generation_count] = {"genome": genome, "scores": row}
with open(os.path.join(VERIFY, f"evolve_{arm}_g{generations}_s{random_seed}.pkl"), "wb") as handle:
    pickle.dump({"results": results, "per_generation": per_generation}, handle)
if arm != "full":
    os.remove(config_path)
