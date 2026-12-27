"""core-2 (3): add_node on a disabled connection; species in generation 0; neutral splits in generation 0.

    v2d_split_species.py split
    v2d_split_species.py species
    v2d_split_species.py generation0 SEED[,SEED...]
"""
import copy
import os
import pickle
import random
import sys

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify")
from vcommon import VERIFY, make_config, write_config

import neat
import numpy as np
import torch

import evolve_update_rules as eur
import update_rule_graph as urg

mode = sys.argv[1]
config = make_config()
gc = config.genome_config
urg.build_seed_genomes(gc)
with open(f"{VERIFY}/tuned_mine.pkl", "rb") as handle:
    tuned = pickle.load(handle)


def updates(genome, steps=4):
    optimizer = urg.UpdateRuleOptimizer(genome, gc)
    generator = torch.Generator().manual_seed(3)
    out = []
    for step in range(steps):
        parameter = torch.randn(4, generator=generator, dtype=torch.float64)
        gradient = torch.randn(4, generator=generator, dtype=torch.float64)
        loss = torch.tensor(0.8 + 0.1 * step, dtype=torch.float64)
        out.append(optimizer.step(loss, loss + 0.3, [("w", parameter)], [gradient])["w"] - parameter)
    return torch.nan_to_num(torch.stack(out), nan=1e300, posinf=1e301, neginf=-1e301)


def generation_zero(neat_config, random_seed):
    """The first lines of evolve_update_rules.evolve, after seeding as main() does."""
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    population = neat.Population(neat_config)
    next_key = max(population.population) + 1
    initial_population = {}
    seed_list = list(tuned.values())
    parent_of = {}
    for index in range(neat_config.pop_size):
        genome = copy.deepcopy(seed_list[index % len(seed_list)])
        genome.key = next_key + index
        genome.fitness = None
        if index >= len(seed_list):
            genome.mutate(neat_config.genome_config)
        initial_population[genome.key] = genome
        parent_of[genome.key] = list(tuned)[index % len(seed_list)]
    population.population = initial_population
    population.species.speciate(neat_config, population.population, population.generation)
    return population, parent_of


if mode == "split":
    random.seed(77)
    total = disabled_split = changed = changed_without = 0
    for name, seed in tuned.items():
        for _ in range(200):
            child = copy.deepcopy(seed)
            child.mutate_add_node(gc)
            disabled_before = {key for key, gene in child.connections.items() if not gene.enabled}
            keys_before = set(child.connections)
            child.mutate_add_node(gc)
            new_keys = set(child.connections) - keys_before
            (new_node,) = {key[1] for key in new_keys} & {key[0] for key in new_keys}
            split_edge = (next(key[0] for key in new_keys if key[1] == new_node), next(key[1] for key in new_keys if key[0] == new_node))
            was_disabled = split_edge in disabled_before
            differs = not torch.equal(updates(child), updates(seed))
            total += 1
            disabled_split += was_disabled
            changed += differs
            changed_without += differs and not was_disabled
    print(f"{total} children with two add_node calls: the second split an already disabled edge in {disabled_split};"
          f" updates differ from the seed's in {changed} (without a disabled split: {changed_without})")
    child = copy.deepcopy(tuned["sgd"])
    child.mutate_add_node(gc)
    print("one add_node on sgd: updates equal the seed's:", bool(torch.equal(updates(child), updates(tuned["sgd"]))),
          "| rule_complexity", urg.rule_complexity(tuned["sgd"]), "->", urg.rule_complexity(child))
elif mode == "species":
    for threshold in ("3.0", "2.0"):
        path = write_config(f"cfg-species-{threshold}-{os.getpid()}", {"compatibility_threshold": threshold})
        neat_config = make_config(path)
        urg.build_seed_genomes(neat_config.genome_config)
        counts, sizes = [], []
        for random_seed in range(5):
            population, _ = generation_zero(neat_config, random_seed)
            counts.append(len(population.species.species))
            sizes.append(sorted((len(s.members) for s in population.species.species.values()), reverse=True))
        print(f"compatibility_threshold {threshold}: species in generation 0 for seeds 0..4: {counts}; sizes for seed 0: {sizes[0]}")
        os.remove(path)
    distances = {}
    names = list(tuned)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            distances[(a, b)] = tuned[a].distance(tuned[b], gc)
    values = sorted(distances.values())
    print(f"pairwise distance between tuned seeds: min {values[0]:.2f}, median {values[len(values) // 2]:.2f}, max {values[-1]:.2f}; pairs above 3.0: {sum(v > 3.0 for v in values)} of {len(values)}")
else:
    problems = eur.make_problems(8, random_seed=1_000)
    seed_scores = {name: eur.score_rule(genome, gc, problems, 30) for name, genome in tuned.items()}
    rows = []
    for random_seed in (int(value) for value in sys.argv[2].split(",")):
        population, parent_of = generation_zero(config, random_seed)
        genomes = list(population.population.values())
        scores = {}
        for index, genome in enumerate(genomes):
            scores[genome.key] = seed_scores[parent_of[genome.key]] if index < len(tuned) else eur.score_rule(genome, gc, problems, 30)
        eur.assign_pareto_fitness(genomes, scores)
        ranked = sorted(genomes, key=lambda genome: genome.fitness, reverse=True)
        top = {genome.key for genome in ranked[: int(np.ceil(0.3 * len(ranked)))]}
        neutral = [
            genome
            for index, genome in enumerate(genomes)
            if index >= len(tuned)
            and scores[genome.key].valid
            and scores[genome.key].per_problem_training_area_log_ratio == seed_scores[parent_of[genome.key]].per_problem_training_area_log_ratio
            and scores[genome.key].per_problem_final_validation_log_ratio == seed_scores[parent_of[genome.key]].per_problem_final_validation_log_ratio
            and urg.rule_complexity(genome) > urg.rule_complexity(tuned[parent_of[genome.key]])
        ]
        in_top = sum(genome.key in top for genome in neutral)
        valid = sum(score.valid for score in scores.values())
        print(f"random_seed {random_seed}: valid {valid}/60; children with the parent's losses and higher rule_complexity: {len(neutral)};"
              f" of those in the top 30% by fitness: {in_top}; their fitness: {[round(genome.fitness, 2) for genome in neutral]}")
        rows.append((len(neutral), in_top))
    print("total:", sum(row[0] for row in rows), "neutral-but-more-complex children,", sum(row[1] for row in rows), "in the top 30%")
