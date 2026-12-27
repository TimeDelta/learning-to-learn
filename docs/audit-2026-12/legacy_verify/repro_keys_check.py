"""Reviewer: GuidedReproduction.reproduce called once on the seeded population, as shipped and with the key
handling proposed in legacy-3 emulated from outside (no repository file is changed).
Guided children come from a stub (the surrogate is not trained here); NEAT children take the real path."""
import itertools, logging, random, sys, warnings
REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
import numpy as np, torch, neat
torch.set_num_threads(1)
from genome import OptimizerGenome
from main import override_initial_population
from population import GuidedPopulation
from relative_rank_stagnation import RelativeRankStagnation
from reproduction import GuidedReproduction

def run(mode, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    cfg = neat.Config(OptimizerGenome, GuidedReproduction, neat.DefaultSpeciesSet, RelativeRankStagnation, "neat-config")
    pop = GuidedPopulation(cfg)
    first_key_before = next(pop.reproduction.genome_indexer)       # peek: what the indexer would hand out next
    pop.reproduction.genome_indexer = itertools.chain([first_key_before], pop.reproduction.genome_indexer)
    override_initial_population(pop, cfg)
    keys = sorted(pop.population)
    for i, g in enumerate(pop.population.values()):
        g.fitness = 1.0 + random.random()
    elitism = cfg.reproduction_config.elitism
    expected = {}
    for sid, s in pop.species.species.items():
        members = sorted(s.members.items(), key=lambda kv: kv[1].fitness, reverse=True)
        for gid, g in members[:elitism]:
            expected[gid] = g
    best_key = max(pop.population, key=lambda k: pop.population[k].fitness)

    def stub(members, repro_config, quota):
        kids = []
        for i in range(quota):
            kid = cfg.genome_type(i if mode == "as shipped" else None)   # real code builds guided children with key=i
            kid.invalid_graph = True; kid.skip_evaluation = True; kid.invalid_reason = "inactive_optimizer"; kid.fitness = None
            kids.append(kid)
        return kids
    pop.reproduction.guide_fn = stub
    if mode != "as shipped":
        pop.reproduction.genome_indexer = itertools.count(max(pop.population) + 1)      # proposed change (2)
    new_pop = pop.reproduction.reproduce(cfg, pop.species, cfg.pop_size, 0, pop.task)
    lost = [k for k, g in expected.items() if new_pop.get(k) is not g]
    print("%-28s seed %d: seed keys %d..%d, indexer would start at %d | species=%d expected elites=%d lost=%d best key %d survived=%s | "
          "returned population=%d (pop_size %d)" % (
              mode, seed, keys[0], keys[-1], first_key_before, len(pop.species.species) if hasattr(pop.species, "species") else -1,
              len(expected), len(lost), best_key, new_pop.get(best_key) is pop.population[best_key], len(new_pop), cfg.pop_size), flush=True)

run({"shipped": "as shipped", "fixed": "indexer reset + fresh keys"}[sys.argv[1]], int(sys.argv[2]))
