"""Generation 0 of run 0 rebuilt with the code path of evolve(): speciation, distances, structurally-new flag,
bit-identity with the parent seed, neutral edge splits over EVERY edge of tuned AdaBelief."""
import copy
import json
import time
from collections import Counter

from vc import *

run = 0
seed_like_main(run)
config = new_config()
meta, _ = problems_like_main(run, 8, 1)
factors = {k: v["best_factor"] for k, v in json.load(open("/tmp/claude-0/s/053510900313/scratchpad/baseline_run0/summary.json"))["seed_tuning"].items()}
seeds = urg.build_seed_genomes(config.genome_config)
tuned = {}
for name, seed in seeds.items():
    g = urg.scale_learning_rate(seed, factors[name])
    g.seed_name = name
    tuned[name] = g
seed_list = list(tuned.values())

# --- the first lines of evolve() ---
population = neat.Population(config)
print("after neat.Population(config): species", {sid: len(s.members) for sid, s in population.species.species.items()},
      "| representative connections:", len(next(iter(population.species.species.values())).representative.connections),
      "| nodes:", len(next(iter(population.species.species.values())).representative.nodes))
next_key = max(population.population) + 1
initial_population, family = {}, {}
for index in range(config.pop_size):
    genome = copy.deepcopy(seed_list[index % len(seed_list)])
    genome.key = next_key + index
    genome.fitness = None
    if index >= len(seed_list):
        genome.mutate(config.genome_config)
    initial_population[genome.key] = genome
    family[genome.key] = seed_list[index % len(seed_list)].seed_name
population.population = initial_population
population.reproduction.genome_indexer = iter(range(next_key + config.pop_size, 10**9))
population.species.speciate(config, population.population, population.generation)
sp = population.species.species
print("after speciating the seeded population: species", {sid: len(s.members) for sid, s in sp.items()})
rep = next(iter(sp.values())).representative
dist = lambda a, b: a.distance(b, config.genome_config)
print("representative family:", family[rep.key], "| unmutated seed copy:", rep.key < next_key + len(seed_list),
      "| max distance from representative to the 60 genomes: %.3f | threshold %.1f" % (max(dist(rep, g) for g in initial_population.values()), config.species_set_config.compatibility_threshold))
keys = list(initial_population)
within, between = [], []
for i, a in enumerate(keys):
    for b in keys[i + 1:]:
        (within if family[a] == family[b] else between).append(dist(initial_population[a], initial_population[b]))
print("within-family distances: n %d median %.3f max %.3f | between-family: n %d min %.3f median %.3f max %.3f" % (
    len(within), np.median(within), max(within), len(between), min(between), np.median(between), max(between)))
for thr in (3.0, 1.2):
    cfg2 = new_config()
    cfg2.species_set_config.compatibility_threshold = thr
    fresh = neat.DefaultSpeciesSet(cfg2.species_set_config, neat.reporting.ReporterSet())
    fresh.speciate(config, initial_population, 0)
    sizes = sorted((len(s.members) for s in fresh.species.values()), reverse=True)
    pure = sum(1 for s in fresh.species.values() if len({family[k] for k in s.members}) == 1)
    print(f"fresh DefaultSpeciesSet threshold {thr}: {len(sizes)} species sizes {sizes}; single-family species {pure}")

# --- structurally new vs functionally identical ---
t0 = time.perf_counter()
sigs = {eur.structure_signature(s) for s in seed_list}
seed_scores = {name: eur.score_rule(g, config.genome_config, meta, 30) for name, g in tuned.items()}
valid = new_valid = identical_new = 0
kinds = Counter()
scores0 = {}
for key, genome in initial_population.items():
    s = eur.score_rule(genome, config.genome_config, meta, 30)
    scores0[key] = s
    ref = seed_scores[family[key]]
    is_new = eur.structure_signature(genome) not in sigs
    same = (s.per_problem_training_area_log_ratio == ref.per_problem_training_area_log_ratio and s.per_problem_final_validation_log_ratio == ref.per_problem_final_validation_log_ratio)
    valid += s.valid
    if s.valid and is_new:
        new_valid += 1
        identical_new += same
        if same:
            kinds[(family[key], urg.rule_complexity(genome) - urg.rule_complexity(tuned[family[key]]))] += 1
print(f"generation 0: valid {valid}/60; structurally new among valid {new_valid}; of those bit-identical per-problem scores to parent seed: {identical_new}; (family, complexity delta): {dict(kinds)}  [{time.perf_counter()-t0:.0f}s]")
# front sizes in generation 0 and who the two elites / 18 parents are
genomes = list(initial_population.values())
eur.assign_pareto_fitness(genomes, scores0, "training_area")
vals = [g for g in genomes if scores0[g.key].valid]
front0 = [g for g in vals if g.fitness > 0]
ranked = sorted(genomes, key=lambda g: -g.fitness)
print("generation 0: front-0 size", len(front0), "| families in front 0:", dict(Counter(family[g.key] for g in front0)),
      "| elites (top 2):", [(family[g.key], round(g.fitness, 3)) for g in ranked[:2]],
      "| families among the 18 parents:", dict(Counter(family[g.key] for g in ranked[:18])))
best_val = min(vals, key=lambda g: scores0[g.key].final_validation_log_ratio)
simplest = min(vals, key=lambda g: urg.rule_complexity(g))
print("   best-validation genome: family %s fitness %.3f rank %d | simplest valid genome: family %s fitness %.3f rank %d" % (
    family[best_val.key], best_val.fitness, ranked.index(best_val), family[simplest.key], simplest.fitness, ranked.index(simplest)))

# --- neutral split on every enabled edge of tuned AdaBelief ---
base = tuned["adabelief"]
a = seed_scores["adabelief"]
results = Counter()
maxdiff = 0.0
cplx = Counter()
for edge in [k for k, c in base.connections.items() if c.enabled]:
    child = copy.deepcopy(base)
    conn = child.connections[edge]
    new_id = config.genome_config.get_new_node_key(child.nodes)
    ng = child.create_node(config.genome_config, new_id)
    child.nodes[new_id] = ng
    conn.enabled = False
    child.add_connection(config.genome_config, edge[0], new_id, 1.0, True)
    child.add_connection(config.genome_config, new_id, edge[1], conn.weight, True)
    assert (ng.activation, ng.aggregation, ng.bias, ng.response) == ("identity", "sum", 0.0, 1.0), (ng.activation, ng.aggregation, ng.bias, ng.response)
    b = eur.score_rule(child, config.genome_config, meta, 30)
    d = max(abs(x - y) for x, y in zip(a.per_problem_training_area_log_ratio + a.per_problem_final_validation_log_ratio,
                                        b.per_problem_training_area_log_ratio + b.per_problem_final_validation_log_ratio))
    maxdiff = max(maxdiff, d)
    results[(eur.structure_signature(child) in sigs, d == 0.0)] += 1
    cplx[urg.rule_complexity(child) - urg.rule_complexity(base)] += 1
print("AdaBelief: complexity", urg.rule_complexity(base), "| splits tried", sum(results.values()), "| (signature among seeds, score diff exactly 0):", dict(results),
      "| complexity delta:", dict(cplx), "| max |diff| %.2e" % maxdiff)
import inspect
src = inspect.getsource(neat.DefaultGenome.mutate_add_node)
print("mutate_add_node source uses weight 1.0 and old weight:", "1.0, True" in src and "conn_to_split.weight" in src)
