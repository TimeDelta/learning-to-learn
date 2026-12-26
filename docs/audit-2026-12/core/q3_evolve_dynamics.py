"""Q3: where does the gain of a short evolve() run come from: new structure or retuned coefficients?

Runs evolve_update_rules.evolve (unchanged) with the repository's NEAT config ("full") or with a copy in
which every operator except weight mutation is switched off ("weights_only"), from the same tuned seeds, the
same meta-training problems (make_problems(8, 1000)) and the same random seed. Reports, per generation, how
many genomes still have the live structure of a seed, and for the returned rule its formula, its live
structure and its training-loss area on the 40 held-out problems of README run 0 (make_problems(40, 2_000_000)).

Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_evolve_dynamics.py VARIANT GENERATIONS RANDOM_SEED
"""
import copy
import json
import os
import pickle
import random
import sys
import time
import warnings

SCRATCH = "/tmp/claude-0/s/053510900313/scratchpad/audit/core"
sys.path.insert(0, SCRATCH)
from common import REPO
from liveness import live_complexity, skeleton

import neat
import numpy as np
import torch
from scipy.stats import wilcoxon

import evolve_update_rules as eur
import update_rule_graph as urg

variant, generations, random_seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
torch.set_num_threads(1)

config_path = os.path.join(REPO, "neat-config-update-rules")
if variant == "weights_only":
    text = open(config_path).read()
    for name in ("conn_add_prob", "conn_delete_prob", "node_add_prob", "node_delete_prob", "activation_mutate_rate",
                 "aggregation_mutate_rate", "bias_mutate_rate", "enabled_mutate_rate"):
        lines = []
        for line in text.split("\n"):
            if line.split("=")[0].strip() == name:
                line = f"{name} = 0.0"
            lines.append(line)
        text = "\n".join(lines)
    config_path = os.path.join(SCRATCH, "neat-config-weights-only")
    with open(config_path, "w") as handle:
        handle.write(text)
genome_class = urg.UpdateRuleGenome
if variant == "proposed":  # the operator changes of finding core-2, see proposed_operators.py
    import proposed_operators

    genome_class = proposed_operators.UpdateRuleGenome
    text = open(config_path).read().replace("enabled_mutate_rate     = 0.01", "enabled_mutate_rate     = 0.0")
    assert "enabled_mutate_rate     = 0.0" in text
    config_path = os.path.join(SCRATCH, "neat-config-proposed")
    with open(config_path, "w") as handle:
        handle.write(text)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    config = neat.Config(
        genome_class, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation, config_path
    )
genome_config = config.genome_config

meta_train = eur.make_problems(8, random_seed=1_000)
held_out = eur.make_problems(40, random_seed=2_000_000)
urg.build_seed_genomes(genome_config)  # moves the node counter past the seed keys, as tune_seed_learning_rates does
with open(os.path.join(SCRATCH, "tuned_pipeline8.pkl"), "rb") as handle:
    tuned = pickle.load(handle)  # output of evolve_update_rules.tune_seed_learning_rates on meta_train
for genome in tuned.values():  # generation 0 is made by deepcopy + mutate, so the seeds must carry the class
    genome.__class__ = genome_class
seed_skeletons = {skeleton(genome): name for name, genome in tuned.items()}

history = []
original_assign = eur.assign_pareto_fitness
# Every seed has its own hidden-node keys and crossover never mixes two seeds, so a genome's ancestor seed is
# the one whose hidden keys it still carries (sgd has none: genomes without any seed key are counted as sgd).
seed_of_hidden_key = {
    key: name for name, genome in tuned.items() for key in genome.nodes if key >= len(urg.OUTPUT_NAMES)
}


def lineage(genome):
    names = {seed_of_hidden_key[key] for key in genome.nodes if key in seed_of_hidden_key}
    if not names:
        return "sgd/none"
    return "+".join(sorted(names))


def recording_assign(genomes, scores, selection_objective="training_area"):
    original_assign(genomes, scores, selection_objective)
    valid = [genome for genome in genomes if scores[genome.key].valid]
    ranked = sorted(genomes, key=lambda genome: genome.fitness, reverse=True)
    top = ranked[: int(np.ceil(0.3 * len(ranked)))]
    history.append(
        {
            "population": len(genomes),
            "valid": len(valid),
            "valid_with_a_seed_skeleton": sum(1 for genome in valid if skeleton(genome) in seed_skeletons),
            "signature_new_but_seed_skeleton": sum(
                1
                for genome in valid
                if skeleton(genome) in seed_skeletons
                and eur.structure_signature(genome) not in {eur.structure_signature(seed) for seed in tuned.values()}
            ),
            "top30pct_with_a_seed_skeleton": sum(1 for genome in top if skeleton(genome) in seed_skeletons),
            "top30pct": len(top),
            "best_area": min((scores[genome.key].training_area_log_ratio for genome in valid), default=None),
            "lineages": dict(__import__("collections").Counter(lineage(genome) for genome in genomes)),
            "top_lineages": dict(__import__("collections").Counter(lineage(genome) for genome in top)),
        }
    )


eur.assign_pareto_fitness = recording_assign
random.seed(random_seed)
np.random.seed(random_seed)
torch.manual_seed(random_seed)
start = time.perf_counter()
best_genome, best_score, _ = eur.evolve(config, tuned, meta_train, 30, generations, "training_area")
elapsed = time.perf_counter() - start

print(f"variant={variant} generations={generations} random_seed={random_seed} ({elapsed:.0f}s)")
print("generation: valid/population | valid genomes with the live structure of a seed | of those, counted as"
      " 'structurally new' by structure_signature | top 30% by fitness with a seed's live structure | best area")
for index, row in enumerate(history):
    print(
        f"  {index:2d}: {row['valid']:2d}/{row['population']}  seed-structure {row['valid_with_a_seed_skeleton']:2d}"
        f"  mislabelled-new {row['signature_new_but_seed_skeleton']:2d}"
        f"  top30% seed-structure {row['top30pct_with_a_seed_skeleton']:2d}/{row['top30pct']}"
        f"  best meta-train area {row['best_area']:.4f}"
    )
print("\nancestor seed of the genomes, per generation (whole population | top 30% by fitness):")
for index, row in enumerate(history):
    print(f"  {index:2d}: {dict(sorted(row['lineages'].items(), key=lambda item: -item[1]))} | "
          f"{dict(sorted(row['top_lineages'].items(), key=lambda item: -item[1]))}")
best_skeleton = skeleton(best_genome)
seed_signatures = {eur.structure_signature(seed) for seed in tuned.values()}
print("\nreturned rule:")
print("  " + urg.describe_update_rule(best_genome).replace("\n", "\n  "))
print(f"  structure_signature says structurally new: {eur.structure_signature(best_genome) not in seed_signatures}")
print(f"  live structure equals the seed: {seed_skeletons.get(best_skeleton, 'none (new live structure)')}")
print(f"  rule_complexity {urg.rule_complexity(best_genome)}; complexity of the live part {live_complexity(best_genome)}")
print(f"  meta-train area log ratio {best_score.training_area_log_ratio:.4f}"
      f" (best tuned seed {min(eur.score_rule(g, genome_config, meta_train, 30).training_area_log_ratio for g in tuned.values()):.4f})")

rules = {"returned": best_genome, "adabelief": tuned["adabelief"], "adam": tuned["adam"], "sgd": tuned["sgd"]}
scores = {name: eur.score_rule(genome, genome_config, held_out, 30) for name, genome in rules.items()}
print("\nheld-out, 30 steps, 40 problems: geometric-mean training area ratio / validation ratio")
returned_area = np.array(scores["returned"].per_problem_training_area_log_ratio)
for name, score in scores.items():
    line = (f"  {name:10s} area={np.exp(score.training_area_log_ratio):.4f}"
            f" validation={np.exp(score.final_validation_log_ratio):.4f}")
    if name != "returned":
        other = np.array(score.per_problem_training_area_log_ratio)
        p_value = wilcoxon(returned_area, other).pvalue if np.any(returned_area != other) else 1.0
        line += f"   returned faster on {int((returned_area < other).sum())}/40 (p={p_value:.3g})"
    print(line)
with open(os.path.join(SCRATCH, f"dynamics_{variant}_g{generations}_s{random_seed}.pkl"), "wb") as handle:
    pickle.dump({"best": best_genome, "history": history}, handle)
