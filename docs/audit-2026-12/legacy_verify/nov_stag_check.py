"""Reviewer's checks for legacy-5 (novelty.py, relative_rank_stagnation.py, DefaultStagnation on rank fitness).

Run with cwd = a scratch directory holding neat-config, neat-config-update-rules and computation_graphs/.
"""
import copy
import itertools
import logging
import random
import statistics
import sys
import warnings

REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

import neat  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

from novelty import NoveltyArchive, graph_behavior_descriptor  # noqa: E402
from relative_rank_stagnation import RelativeRankStagnation  # noqa: E402

# ------------------------------------------------------------------ A. descriptor on update-rule genomes
import update_rule_graph as urg  # noqa: E402

rule_cfg = neat.Config(
    urg.UpdateRuleGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation,
    "neat-config-update-rules",
)
seeds = urg.build_seed_genomes(rule_cfg.genome_config)
print("A. update-rule seeds:", list(seeds))
desc = {name: graph_behavior_descriptor(g) for name, g in seeds.items()}
for name, d in desc.items():
    print("   %-10s len=%d %s" % (name, len(d), [round(x, 4) for x in d]))
print("   A1 positions 4..8 (1-based) all zero for every rule:", all(all(x == 0.0 for x in d[3:]) for d in desc.values()))
dups = {}
for name, d in desc.items():
    dups.setdefault(d, []).append(name)
print("   A2 groups with identical descriptor:", [names for names in dups.values() if len(names) > 1])


def one_step(genome):
    """Parameter after two steps of the rule on a fixed gradient sequence."""
    opt = urg.UpdateRuleOptimizer(genome, rule_cfg.genome_config)
    opt.reset()
    p = torch.tensor([1.0, -2.0, 0.5])
    grads = [torch.tensor([0.3, -0.7, 0.05]), torch.tensor([0.2, -0.9, -0.4])]
    loss = torch.tensor(1.0)
    prev = torch.tensor(0.0)
    for g in grads:
        p = opt.step(loss, prev, [("w", p)], [g])["w"]
        prev = loss
    return p


adam = seeds["adam"]
variant = copy.deepcopy(adam)
n_sqrt = 0
for key, node in variant.nodes.items():
    if node.activation == "sqrt":
        node.activation = "square"
        n_sqrt += 1
for conn in variant.connections.values():
    conn.weight *= 100.0
print("   A3 adam variant: %d sqrt node(s) -> square, all weights x100" % n_sqrt)
print("      descriptor identical:", graph_behavior_descriptor(variant) == graph_behavior_descriptor(adam))
pa, pv = one_step(adam), one_step(variant)
print("      parameters after 2 steps, adam   :", [round(float(x), 6) for x in pa])
print("      parameters after 2 steps, variant:", [("%.4g" % float(x)) for x in pv])
print("      behaviour identical:", bool(torch.allclose(pa, pv)))
for a, b in (("nesterov", "lion"), ("adagrad", "rmsprop"), ("adamw", "adabelief")):
    print("      %s vs %s: descriptor equal=%s, 2-step parameters equal=%s" % (
        a, b, desc[a] == desc[b], bool(torch.allclose(one_step(seeds[a]), one_step(seeds[b])))))

# ------------------------------------------------------------------ B. descriptor on the 26 legacy seeds
from genome import OptimizerGenome  # noqa: E402
from main import load_guided_population_overrides, override_initial_population  # noqa: E402
from population import GuidedPopulation  # noqa: E402
from reproduction import GuidedReproduction  # noqa: E402

cfg = neat.Config(OptimizerGenome, GuidedReproduction, neat.DefaultSpeciesSet, RelativeRankStagnation, "neat-config")
for k, v in load_guided_population_overrides("neat-config").items():
    setattr(cfg, k, v)
pop = GuidedPopulation(cfg)
override_initial_population(pop, cfg)
legacy = {}
for key, g in pop.population.items():
    legacy[g.optimizer_path.split("/")[-1].replace("_backprop.pt", "")] = graph_behavior_descriptor(g)
groups = {}
for name, d in legacy.items():
    groups.setdefault(d, []).append(name)
print("\nB. legacy seeds: %d genomes, %d distinct descriptors" % (len(legacy), len(groups)))
for names in groups.values():
    if len(names) > 1:
        print("   identical:", sorted(names))

# ------------------------------------------------------------------ C. archive with an unchanging population
print("\nC. NoveltyArchive with an unchanging population")


def simulate(descriptors, generations, report, seed, k=15, max_size=512, min_fill=15, p=0.2):
    random.seed(seed)
    archive = NoveltyArchive(k=k, max_size=max_size, min_fill=min_fill, insertion_probability=p)
    for gen in range(generations + 1):
        scores = archive.score_population(descriptors)
        if gen in report:
            print("   gen %2d: mean novelty %.4f min %.4f | archive entries=%d distinct=%d" % (
                gen, statistics.fmean(scores.values()), min(scores.values()), len(archive.entries),
                len(set(archive.entries))))
        archive.update(descriptors, scores, list(descriptors.keys()))


print("  C1 the 26 legacy-seed descriptors as a fixed population (k=15, min_fill=15, p=0.2, seed 123)")
simulate({i: d for i, d in enumerate(legacy.values())}, 60, (0, 10, 20, 40, 60), seed=123)
print("  C2 the auditor's set-up: random.seed(0), 30 uniform 8-dim descriptors, then one 8-dim newcomer draw")
random.seed(0)
fixed = {i: tuple(random.random() for _ in range(8)) for i in range(30)}
_newcomer = tuple(random.random() for _ in range(8))
state = random.getstate()
archive = NoveltyArchive(k=15, max_size=512, min_fill=15, insertion_probability=0.2)
random.setstate(state)
for gen in range(61):
    scores = archive.score_population(fixed)
    if gen in (0, 10, 20, 40, 60):
        print("   gen %2d: mean novelty %.4f min %.4f | archive entries=%d distinct=%d" % (
            gen, statistics.fmean(scores.values()), min(scores.values()), len(archive.entries), len(set(archive.entries))))
    archive.update(fixed, scores, fixed.keys())

# ------------------------------------------------------------------ D. RelativeRankStagnation
print("\nD. RelativeRankStagnation")
from neat.species import Species  # noqa: E402


class G:
    def __init__(self, key, fitness):
        self.key, self.fitness = key, fitness


def stagnation_case(title, traj, species_elitism, max_stagnation, generations):
    params = {"species_fitness_func": "max", "max_stagnation": str(max_stagnation),
              "species_elitism": str(species_elitism), "rank_tolerance": "1e-6"}
    conf = RelativeRankStagnation.parse_config(params)
    stag = RelativeRankStagnation(conf, neat.reporting.ReporterSet())
    names = list(traj(0))
    sset = type("SS", (), {})()
    sset.species = {}
    for idx, name in enumerate(names):
        s = Species(name, 0)
        s.members = {idx: G(idx, traj(0)[name])}
        sset.species[name] = s
    print("  " + title)
    first_flag = {}
    for gen in range(generations):
        for name, s in sset.species.items():
            for m in s.members.values():
                m.fitness = traj(gen)[name]
        result = stag.update(sset, gen)
        flagged = sorted(sid for sid, _, st in result if st)
        for sid in flagged:
            first_flag.setdefault(sid, gen)
        if flagged:
            print("     gen %d fitness=%s stagnant=%s" % (gen, {n: traj(gen)[n] for n in sset.species}, flagged))
        for sid in flagged:
            del sset.species[sid]
    print("     first generation flagged:", first_flag or "never")


stagnation_case("D1 elitism=0 max_stagnation=3: leader A 5,6,7,8,...; B, C constant",
                lambda g: {"A": 5.0 + g, "B": 3.0, "C": 2.0}, 0, 3, 6)
stagnation_case("D2 elitism=1 max_stagnation=3: A +1.0/gen, B +0.5/gen (3.0,3.5,4.0,4.5), C constant",
                lambda g: {"A": 5.0 + g, "B": 3.0 + 0.5 * g, "C": 2.0}, 1, 3, 6)
stagnation_case("D3 shipped values elitism=5 max_stagnation=25, 7 species all improving +0.1/gen in parallel",
                lambda g: {n: v + 0.1 * g for n, v in zip("ABCDEFG", (7, 6, 5, 4, 3, 2, 1))}, 5, 25, 30)
stagnation_case("D4 control, elitism=0 max_stagnation=3: B overtakes the gap (B +2/gen, A +1/gen)",
                lambda g: {"A": 5.0 + g, "B": 0.0 + 2 * g, "C": -3.0}, 0, 3, 5)

# ------------------------------------------------------------------ E. DefaultStagnation on the rank fitness
print("\nE. neat.DefaultStagnation fed by evolve_update_rules.assign_pareto_fitness")
import evolve_update_rules as eur  # noqa: E402

stag = neat.DefaultStagnation(rule_cfg.stagnation_config, neat.reporting.ReporterSet())
print("   config: max_stagnation=%s species_elitism=%s" % (
    rule_cfg.stagnation_config.max_stagnation, rule_cfg.stagnation_config.species_elitism))
names = ["sgd", "momentum", "rmsprop", "adam"]
genomes = []
for idx, name in enumerate(names):
    g = copy.deepcopy(seeds[name])
    g.key = 100 + idx
    genomes.append(g)
sset = type("SS", (), {})()
sset.species = {}
for g in genomes:
    s = Species(g.key, 0)
    s.members = {g.key: g}
    sset.species[g.key] = s
# lower is better; every species improves its training-area log ratio by 5% per generation, order unchanged
area = {100: -1.00, 101: -1.10, 102: -1.20, 103: -1.30}
fitness_trace = {k: [] for k in area}
first_flag = {}
for gen in range(0, 41):
    scores = {k: eur.RuleScore(True, v, v, [v], [v]) for k, v in area.items()}
    eur.assign_pareto_fitness(genomes, scores, "training_area")
    for g in genomes:
        fitness_trace[g.key].append(g.fitness)
    result = stag.update(sset, gen)
    for sid, _, st in result:
        if st:
            first_flag.setdefault(sid, gen)
    area = {k: v * 1.05 for k, v in area.items()}
for k in fitness_trace:
    vals = fitness_trace[k]
    print("   species %d (%s): rank fitness gen0=%.4f gen40=%.4f distinct values=%d; absolute score %.3f -> %.3f; "
          "first flagged stagnant: %s" % (k, names[k - 100], vals[0], vals[-1], len(set(round(v, 9) for v in vals)),
                                          {100: -1.0, 101: -1.1, 102: -1.2, 103: -1.3}[k],
                                          {100: -1.0, 101: -1.1, 102: -1.2, 103: -1.3}[k] * 1.05 ** 40,
                                          first_flag.get(k, "never")))
