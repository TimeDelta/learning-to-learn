"""Q3: in a generation-0 population built like evolve(), (a) where do function-preserving structural children
rank under assign_pareto_fitness, and (b) what does crossover between two mutants of the same seed give?

Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_generation0.py
"""
import copy
import math
import os
import pickle
import random
import sys
from collections import Counter

SCRATCH = "/tmp/claude-0/s/053510900313/scratchpad/audit/core"
sys.path.insert(0, SCRATCH)
from common import make_config

import numpy as np
import torch

import evolve_update_rules as eur
import update_rule_graph as urg

config = make_config()
genome_config = config.genome_config
urg.build_seed_genomes(genome_config)
with open(os.path.join(SCRATCH, "tuned_pipeline8.pkl"), "rb") as handle:
    tuned = pickle.load(handle)
problems = eur.make_problems(8, random_seed=1_000)
seed_list = list(tuned.values())
seed_names = list(tuned)


def fingerprint(score):
    return tuple(score.per_problem_training_area_log_ratio) + tuple(score.per_problem_final_validation_log_ratio)


neutral_total = neutral_top = neutral_front0 = 0
neutral_fronts = Counter()
crossover_classes = Counter()
crossover_total = 0
for random_seed in (0, 1, 2):
    random.seed(random_seed)
    population = []
    for index in range(config.pop_size):
        genome = copy.deepcopy(seed_list[index % len(seed_list)])
        genome.key = 1000 + index
        genome.fitness = None
        if index >= len(seed_list):
            genome.mutate(genome_config)
        population.append(genome)
    scores = {genome.key: eur.score_rule(genome, genome_config, problems, 30) for genome in population}
    eur.assign_pareto_fitness(population, scores, "training_area")
    ranked = sorted(population, key=lambda genome: genome.fitness, reverse=True)
    cutoff = int(math.ceil(config.reproduction_config.survival_threshold * len(ranked)))
    top_keys = {genome.key for genome in ranked[:cutoff]}
    seed_fingerprints = [fingerprint(scores[1000 + index]) for index in range(len(seed_list))]
    for index, genome in enumerate(population):
        if index < len(seed_list):
            continue
        parent_index = index % len(seed_list)
        same_function = fingerprint(scores[genome.key]) == seed_fingerprints[parent_index]
        more_complex = urg.rule_complexity(genome) > urg.rule_complexity(seed_list[parent_index])
        if same_function and more_complex:
            neutral_total += 1
            neutral_top += genome.key in top_keys
            front = 0 if genome.fitness > 0 else int(math.ceil(-genome.fitness))
            neutral_fronts[front] += 1
    print(
        f"random_seed={random_seed}: valid {sum(score.valid for score in scores.values())}/60;"
        f" fronts of the ten unmutated seeds: "
        f"{[0 if population[i].fitness > 0 else int(math.ceil(-population[i].fitness)) for i in range(len(seed_list))]}"
    )

    # (b) crossover between two different valid mutants of the same seed, no mutation afterwards
    for parent_index in range(len(seed_list)):
        mutants = [
            genome
            for index, genome in enumerate(population)
            if index >= len(seed_list)
            and index % len(seed_list) == parent_index
            and scores[genome.key].valid
            and fingerprint(scores[genome.key]) != seed_fingerprints[parent_index]
        ]
        pairs = [(a, b) for i, a in enumerate(mutants) for b in mutants[i + 1 :]]
        random.shuffle(pairs)
        for a, b in pairs[:3]:
            child = urg.UpdateRuleGenome(50_000 + crossover_total)
            child.configure_crossover(a, b, genome_config)
            score = eur.score_rule(child, genome_config, problems, 30)
            crossover_total += 1
            child_print = fingerprint(score)
            if child_print == fingerprint(scores[a.key]) or child_print == fingerprint(scores[b.key]):
                crossover_classes["same function as one parent"] += 1
            elif child_print == seed_fingerprints[parent_index]:
                crossover_classes["same function as the unmutated seed"] += 1
            elif not score.valid:
                crossover_classes["new function, not valid"] += 1
            elif score.training_area_log_ratio < min(
                scores[a.key].training_area_log_ratio, scores[b.key].training_area_log_ratio
            ):
                crossover_classes["new function, valid, better area than both parents"] += 1
            else:
                crossover_classes["new function, valid, not better than both parents"] += 1

print(
    f"\n(a) children with the same per-problem losses as their seed but higher rule_complexity: {neutral_total}"
    f" in 3 populations; Pareto front index counts {dict(sorted(neutral_fronts.items()))};"
    f" inside the top {int(100 * config.reproduction_config.survival_threshold)}% by fitness (the parents of the"
    f" next generation when the population is one species): {neutral_top}"
)
print(f"(b) crossover of two valid, function-changing mutants of the same seed ({crossover_total} children):")
for name, count in crossover_classes.most_common():
    print(f"    {name}: {count}")
