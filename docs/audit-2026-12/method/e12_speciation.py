"""E12: why is there one species? Rebuild generation 0 of run 0 as evolve() does and look at the genome distances."""
import copy
import pickle

from common import *
from update_rule_graph import build_seed_genomes, scale_learning_rate

run = 0
config = make_config()
seed_all(run)
saved = pickle.load(open(os.path.join(SCRATCH, f"tuned_run{run}.pkl"), "rb"))
seeds = build_seed_genomes(config.genome_config)
tuned = {}
for name, seed in seeds.items():
    g = scale_learning_rate(seed, saved["table"][name]["best_factor"])
    g.seed_name = name
    tuned[name] = g
seed_list = list(tuned.values())
population = neat.Population(config)
print("species after neat.Population(config) on the throwaway random population:", len(population.species.species),
      "| representative has %d connections" % len(next(iter(population.species.species.values())).representative.connections))
next_key = max(population.population) + 1
initial, family = {}, {}
for index in range(config.pop_size):
    genome = copy.deepcopy(seed_list[index % len(seed_list)])
    genome.key = next_key + index
    genome.fitness = None
    if index >= len(seed_list):
        genome.mutate(config.genome_config)
    initial[genome.key] = genome
    family[genome.key] = seed_list[index % len(seed_list)].seed_name
population.population = initial
population.species.speciate(config, population.population, population.generation)
species = population.species.species
print("species after speciating the seeded population:", {sid: len(s.members) for sid, s in species.items()})
rep = next(iter(species.values())).representative
print("representative of species 1 comes from seed family:", family[rep.key], "| its distance to the other 59 genomes: max %.3f (threshold %.1f)" % (
    max(rep.distance(g, config.genome_config) for g in initial.values()), config.species_set_config.compatibility_threshold))
keys = list(initial)
within, between = [], []
for i, a in enumerate(keys):
    for b in keys[i + 1:]:
        d = initial[a].distance(initial[b], config.genome_config)
        (within if family[a] == family[b] else between).append(d)
print("pairwise distance within a seed family: median %.3f, 95th percentile %.3f, max %.3f" % (np.median(within), np.quantile(within, 0.95), max(within)))
print("pairwise distance between seed families: min %.3f, 5th percentile %.3f, median %.3f, max %.3f" % (min(between), np.quantile(between, 0.05), np.median(between), max(between)))
for threshold in (3.0, 2.0, 1.5, 1.2, 1.0, 0.8):
    fresh = neat.DefaultSpeciesSet(config.species_set_config, neat.reporting.ReporterSet())
    config.species_set_config.compatibility_threshold = threshold
    fresh.speciate(config, initial, 0)
    sizes = sorted((len(s.members) for s in fresh.species.values()), reverse=True)
    pure = sum(1 for s in fresh.species.values() if len({family[k] for k in s.members}) == 1)
    print(f"   fresh DefaultSpeciesSet, compatibility_threshold {threshold}: {len(sizes)} species, sizes {sizes}, single-family species {pure}")
