"""method-3 proposal 1: neat.Population(config, initial_state=...) starts a fresh genome indexer at 1.
Do child keys collide with the keys of the seeded genomes when the indexer is not reset (line 331 of evolve())?"""
import copy
import itertools

from vc import *


def build(reset_indexer, first_key):
    seed_like_main(0)
    config = new_config()
    seeds = list(urg.build_seed_genomes(config.genome_config).values())
    pop = {}
    for index in range(config.pop_size):
        g = copy.deepcopy(seeds[index % 10]); g.key = first_key + index; g.fitness = None
        if index >= 10:
            g.mutate(config.genome_config)
        pop[g.key] = g
    species = neat.DefaultSpeciesSet(config.species_set_config, neat.reporting.ReporterSet())
    species.speciate(config, pop, 0)
    p = neat.Population(config, initial_state=(pop, species, 0))
    if reset_indexer:
        p.reproduction.genome_indexer = iter(range(first_key + config.pop_size, 10**9))
    return p


def run(p, generations):
    birth = {}
    out = []
    for generation in range(generations):
        for k, g in p.population.items():
            birth.setdefault(id(g), (generation, k))
        ranked = sorted(p.population.values(), key=lambda g: birth[id(g)])  # the oldest genomes are the fittest, so the two elites are the first two seeds
        for rank, g in enumerate(ranked):
            g.fitness = float(len(ranked) - rank)
        elite_ids = {id(g) for g in ranked[:2]}
        new = p.reproduction.reproduce(p.config, p.species, p.config.pop_size, p.generation)
        survived = sum(1 for g in new.values() if id(g) in elite_ids)
        out.append((len(new), survived))
        p.population = new
        p.species.speciate(p.config, p.population, p.generation)
        p.generation += 1
    return out


for label, reset, first_key in (("keys 61-120, indexer not reset (proposal as written on top of the current key choice)", False, 61),
                                ("keys 61-120, indexer reset as at line 331", True, 61),
                                ("keys 1-60, indexer not reset", False, 1)):
    p = build(reset, first_key)
    print("%-86s (population after reproduction, elites of 2 that survived) per generation: %s" % (label, run(p, 4)))
