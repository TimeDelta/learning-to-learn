"""(1) How robust is 'compatibility_threshold = 1.2 gives 10 single-family species of 6' to the RNG seed of the
initial mutations? (2) Does neat.Population accept initial_state as the proposed change needs? (3) What is the
generation-0 representative? (4) scipy wilcoxon with zero_method='pratt' and an explicit method."""
import copy
import inspect
import pickle
import warnings
from collections import Counter

from vc import *

base = pickle.load(open(os.path.join(OUT, "base_run0.pkl"), "rb"))


def initial_population(rng_seed):
    seed_like_main(rng_seed)
    config = new_config()
    seeds = urg.build_seed_genomes(config.genome_config)
    seed_list = []
    for name, seed in seeds.items():
        g = urg.scale_learning_rate(seed, base["table"][name]["best_factor"]); g.seed_name = name
        seed_list.append(g)
    population = neat.Population(config)
    next_key = max(population.population) + 1
    pop, fam = {}, {}
    for index in range(config.pop_size):
        g = copy.deepcopy(seed_list[index % 10]); g.key = next_key + index; g.fitness = None
        if index >= 10:
            g.mutate(config.genome_config)
        pop[g.key] = g; fam[g.key] = seed_list[index % 10].seed_name
    return config, population, pop, fam, next_key


for thr in (1.0, 1.2, 1.5):
    out = []
    for rng_seed in range(10):
        config, population, pop, fam, _ = initial_population(rng_seed)
        config.species_set_config.compatibility_threshold = thr
        fresh = neat.DefaultSpeciesSet(config.species_set_config, neat.reporting.ReporterSet())
        fresh.speciate(config, pop, 0)
        sizes = sorted((len(s.members) for s in fresh.species.values()), reverse=True)
        pure = sum(1 for s in fresh.species.values() if len({fam[k] for k in s.members}) == 1)
        out.append((len(sizes), pure, sizes == [6] * 10))
    print("threshold %.1f, RNG seeds 0-9: (species, single-family species, exactly ten of six) = %s" % (thr, out))

config, population, pop, fam, next_key = initial_population(0)
population.population = pop
population.species.speciate(config, pop, 0)
rep = next(iter(population.species.species.values())).representative
print("generation-0 representative: key offset %d (>= 10 means a mutated copy), family %s, connections %s, node biases %s" % (
    rep.key - next_key, fam[rep.key], {k: (round(c.weight, 4), c.enabled) for k, c in rep.connections.items()}, {k: n.bias for k, n in rep.nodes.items()}))
sgd_seed = pop[next_key]
empty = neat.Population(new_config()).population
e = next(iter(empty.values()))
print("   distance(empty genome, unmutated SGD seed) = %.3f; distance(empty genome, representative) = %.3f" % (e.distance(sgd_seed, config.genome_config), e.distance(rep, config.genome_config)))
print("neat.Population.__init__ signature:", inspect.signature(neat.Population.__init__))
# proposed construction
species_set = neat.DefaultSpeciesSet(config.species_set_config, neat.reporting.ReporterSet())
config.species_set_config.compatibility_threshold = 1.2
species_set.speciate(config, pop, 0)
p2 = neat.Population(config, initial_state=(pop, species_set, 0))
print("Population(config, initial_state=...) built: population %d, species %d, generation %d" % (len(p2.population), len(p2.species.species), p2.generation))
from scipy.stats import wilcoxon
d = np.random.default_rng(3).normal(-0.05, 0.1, 40); d[:2] = 0
for kw in (dict(zero_method="pratt", method="exact"), dict(zero_method="pratt", method="asymptotic"), dict(zero_method="wilcox", method="exact")):
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            p = wilcoxon(d, np.zeros(40), **kw).pvalue
        print("   wilcoxon with two zeros,", kw, "-> p = %.5g" % p, "| warnings:", [str(x.message)[:90] for x in w])
    except Exception as ex:
        print("   wilcoxon with two zeros,", kw, "-> raises", type(ex).__name__, str(ex)[:120])
