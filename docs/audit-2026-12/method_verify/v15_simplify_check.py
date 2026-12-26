"""method-5 proposal: (1) would the proposed folding rules change any seed's complexity? (2) is 'fold a constant node
into the consumer's bias' correct for the constant the finding cites (reciprocal(1.014) in the run-0 rule)?
method-6: does score_rule consume any global RNG? method-3: key collisions with Population(initial_state=...)."""
import copy
import itertools
import pickle

from vc import *

seed_like_main(0)
config = new_config()
gc = config.genome_config
meta, held = problems_like_main(0, 8, 1)
seeds = urg.build_seed_genomes(gc)
PINS = urg.PIN_NAME_BY_KEY

print("== 1. seeds under the proposed folding rules")
for name, g in seeds.items():
    req = urg.required_node_keys(g)
    incoming = {k: [(s, c.weight) for (s, t), c in g.connections.items() if t == k and c.enabled] for k in req}
    fold_identity = [k for k in req if k not in PINS and g.nodes[k].activation == "identity" and g.nodes[k].bias == 0 and g.nodes[k].response == 1 and len(incoming[k]) == 1]
    single_input_agg = [k for k in req if len(incoming[k]) == 1 and g.nodes[k].aggregation != "sum"]
    constant_nodes = [k for k in req if k not in PINS and not incoming[k]]
    zero_edges = [(s, k) for k in req for s, w in incoming[k] if w == 0]
    out_pins_single_identity = [k for k in req if k in PINS and g.nodes[k].activation == "identity" and g.nodes[k].bias == 0 and len(incoming[k]) == 1]
    print("   %-9s complexity %2d | hidden identity/bias 0/one input: %s | non-sum aggregation of one input: %s | constant hidden nodes: %s | zero-weight edges: %s | output pins that are identity of one input: %d" % (
        name, urg.rule_complexity(g), fold_identity, single_input_agg, constant_nodes, zero_edges, len(out_pins_single_identity)))

print("== 2. constant folding on the run-0 rule (node 46 = reciprocal(1.014), consumer node 47 has product aggregation)")
g0 = pickle.load(open("/tmp/claude-0/s/053510900313/scratchpad/baseline_run0/best_genome.pkl", "rb"))
const = float(gc.activation_defs.get("reciprocal")(torch.as_tensor(g0.nodes[46].bias, dtype=torch.float32)))
w = g0.connections[(46, 47)].weight
print("   node 47: %s/%s, constant input value %.6f, edge weight %.4f" % (g0.nodes[47].activation, g0.nodes[47].aggregation, const, w))
as_written = copy.deepcopy(g0); as_written.connections[(46, 47)].enabled = False; as_written.nodes[47].bias += w * const
aware = copy.deepcopy(g0); aware.connections[(46, 47)].enabled = False; aware.connections[(42, 47)].weight *= w * const
base = eur.score_rule(g0, gc, meta, 30)
for label, variant in (("constant folded into the consumer's bias (proposal as written)", as_written), ("constant folded into the other factor's weight", aware)):
    s = eur.score_rule(variant, gc, meta, 30)
    d = np.abs(np.array(s.per_problem_training_area_log_ratio) - np.array(base.per_problem_training_area_log_ratio))
    print("   %-64s complexity %d -> %d, valid %s, meta area %+.4f (original %+.4f), max per-problem difference %.2e" % (
        label, urg.rule_complexity(g0), urg.rule_complexity(variant), s.valid, s.training_area_log_ratio, base.training_area_log_ratio, d.max()))

print("== 3. global RNG use inside score_rule")
import random as pyrandom
before = (pyrandom.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state().clone())
eur.score_rule(seeds["adam"], gc, meta, 30)
after = (pyrandom.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state().clone())
print("   python random unchanged: %s, numpy unchanged: %s, torch unchanged: %s" % (before[0] == after[0], bool((before[1] == after[1]).all()), bool((before[2] == after[2]).all())))

print("== 4. Population(config, initial_state=...) without resetting reproduction.genome_indexer")
seed_like_main(0)
config2 = new_config()
seeds2 = list(urg.build_seed_genomes(config2.genome_config).values())
pop = {}
for index in range(config2.pop_size):
    g = copy.deepcopy(seeds2[index % 10]); g.key = 61 + index; g.fitness = None
    if index >= 10:
        g.mutate(config2.genome_config)
    pop[g.key] = g
species = neat.DefaultSpeciesSet(config2.species_set_config, neat.reporting.ReporterSet())
species.speciate(config2, pop, 0)
p = neat.Population(config2, initial_state=(pop, species, 0))
print("   first key the new population's indexer hands out: %d (initial genomes hold keys 61-120)" % next(copy.copy(p.reproduction.genome_indexer)))
sizes, lost = [], []
state = {"gen": 0}


def fitness(pairs, cfg):
    keys = [k for k, _ in pairs]
    sizes.append(len(keys))
    for rank, (k, genome) in enumerate(sorted(pairs, key=lambda kv: -kv[0])):  # the newest genomes get the lowest fitness, the oldest the highest
        genome.fitness = float(rank)
    state["elite_ids"] = {id(genome) for k, genome in pairs if genome.fitness >= len(keys) - 2}


def run_generations(population, n):
    out = []
    for _ in range(n):
        fitness(list(population.population.items()), population.config)
        elites = {k: id(g) for k, g in population.population.items() if id(g) in state["elite_ids"]}
        population.population = population.reproduction.reproduce(population.config, population.species, population.config.pop_size, population.generation)
        survived = sum(1 for k, i in elites.items() if k in population.population and id(population.population[k]) == i)
        out.append((len(population.population), len(elites), survived))
        population.species.speciate(population.config, population.population, population.generation)
        population.generation += 1
    return out


print("   per generation (population size after reproduction, elites expected, elites that survived):", run_generations(p, 4))
