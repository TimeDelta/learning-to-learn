"""Behaviour checks for novelty.py and relative_rank_stagnation.py (run with cwd holding neat-config files)."""
import copy
import itertools
import logging
import random
import sys
import warnings
from types import SimpleNamespace

REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/scripts")
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

import neat
import torch

torch.set_num_threads(1)
from novelty import NoveltyArchive, graph_behavior_descriptor  # noqa: E402
from relative_rank_stagnation import RelativeRankStagnation  # noqa: E402

print("=== 1. graph_behavior_descriptor on the 26 legacy seed genomes")
from diagnose_offspring_validity import build_population  # noqa: E402

population, config = build_population("neat-config")
legacy = {}
for key, genome in sorted(population.population.items()):
    name = genome.optimizer_path.split("/")[-1].replace("_backprop.pt", "")
    legacy[name] = graph_behavior_descriptor(genome)
groups = {}
for name, descriptor in legacy.items():
    groups.setdefault(tuple(round(v, 9) for v in descriptor), []).append(name)
print("distinct descriptors: %d of %d seeds" % (len(groups), len(legacy)))
for descriptor, names in groups.items():
    if len(names) > 1:
        print("   identical descriptor for:", ", ".join(names))
dist = lambda a, b: sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5
pairs = sorted((dist(legacy[a], legacy[b]), a, b) for a, b in itertools.combinations(legacy, 2))
print("   largest pairwise distance %.4f (%s vs %s); median %.4f" % (pairs[-1][0], pairs[-1][1], pairs[-1][2], pairs[len(pairs) // 2][0]))
print("   example descriptor (adam):", tuple(round(v, 4) for v in legacy["adam"]))

print("\n=== 2. graph_behavior_descriptor on update-rule genomes (the search space that executes)")
from update_rule_graph import UpdateRuleGenome, UpdateRuleOptimizer, build_seed_genomes  # noqa: E402

rule_config = neat.Config(UpdateRuleGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation,
                          "neat-config-update-rules")
seeds = build_seed_genomes(rule_config.genome_config)
rule_desc = {name: graph_behavior_descriptor(genome) for name, genome in seeds.items()}
for name, descriptor in rule_desc.items():
    print("   %-10s %s" % (name, tuple(round(v, 4) for v in descriptor)))
print("   components 4..8 (attribute count and node-type ratios) are zero for every rule:",
      all(all(v == 0.0 for v in d[3:]) for d in rule_desc.values()))
same = [(a, b) for a, b in itertools.combinations(rule_desc, 2) if rule_desc[a] == rule_desc[b]]
print("   seed-rule pairs with identical descriptors:", same)
adam = seeds["adam"]
variant = copy.deepcopy(adam)
changed = 0
for key, node in variant.nodes.items():
    if key >= 0 and node.activation == "sqrt":
        node.activation = "square"
        changed += 1
for connection in variant.connections.values():
    connection.weight *= 100.0
print("   adam with every sqrt node turned into square (%d nodes) and all weights x100: descriptor unchanged -> %s" % (
    changed, graph_behavior_descriptor(variant) == graph_behavior_descriptor(adam)))

print("\n=== 3. NoveltyArchive with a population that does not change (elites that persist)")
random.seed(0)
descriptors = {i: tuple(random.random() for _ in range(8)) for i in range(30)}
archive = NoveltyArchive(k=15, max_size=512, min_fill=15, insertion_probability=0.2)
newcomer = tuple(random.random() for _ in range(8))
for generation in range(0, 61):
    scores = archive.score_population(descriptors)
    if generation in (0, 1, 5, 10, 20, 40, 60):
        with_new = dict(descriptors)
        with_new[999] = newcomer
        new_score = archive.score_population(with_new)[999]
        distinct = len(set(archive.entries))
        print("   generation %2d: mean novelty of the 30 persistent genomes %.4f (min %.4f) | newcomer %.4f | archive %d entries, %d distinct" % (
            generation, sum(scores.values()) / len(scores), min(scores.values()), new_score, len(archive.entries), distinct))
    archive.update(descriptors, scores, descriptors.keys())

print("\n=== 4. RelativeRankStagnation")


def make_species(fitness_by_species):
    species = {}
    for sid, fitness in fitness_by_species.items():
        member = SimpleNamespace(fitness=fitness)
        species[sid] = SimpleNamespace(key=sid, members={sid: member}, fitness=None, fitness_history=[],
                                       last_improved=None, created=0)
    return SimpleNamespace(species=species)


def run_case(title, trajectory, species_elitism, max_stagnation=3, generations=8):
    cfg = SimpleNamespace(species_fitness_func="max", max_stagnation=max_stagnation, species_elitism=species_elitism,
                          rank_tolerance=1e-6, fitness_tolerance=1e-9)
    stagnation = RelativeRankStagnation(cfg, neat.reporting.ReporterSet())
    species_set = make_species(trajectory(0))
    print("   " + title)
    for generation in range(generations):
        for sid, fitness in trajectory(generation).items():
            if sid in species_set.species:
                species_set.species[sid].members[sid].fitness = fitness
        result = stagnation.update(species_set, generation)
        flagged = sorted(sid for sid, _, stagnant in result if stagnant)
        print("      generation %d fitness %s -> stagnant: %s" % (
            generation, {sid: round(s.members[sid].fitness, 2) for sid, s in species_set.species.items()}, flagged))
        for sid in flagged:
            del species_set.species[sid]


run_case("a) leader 'A' improves every generation, others constant; species_elitism=0, max_stagnation=3",
         lambda g: {"A": 5.0 + g, "B": 3.0, "C": 2.0}, species_elitism=0)
run_case("b) 'B' improves by 0.5 per generation but the leader improves by 1.0; species_elitism=1, max_stagnation=3",
         lambda g: {"A": 5.0 + g, "B": 3.0 + 0.5 * g, "C": 2.0}, species_elitism=1)
run_case("c) nobody improves; species_elitism=1, max_stagnation=3 (C survives when it is not in the top 1?)",
         lambda g: {"A": 5.0, "B": 3.0, "C": 2.0}, species_elitism=1)
