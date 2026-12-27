"""core-6: what scale_learning_rate does on genomes that are not fresh seeds; and a stricter test of the proposed fix."""
import copy
import glob
import pickle
import random
import sys

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify")
from vcommon import AUDIT, VERIFY, make_config

import neat
import torch

import evolve_update_rules as eur
import update_rule_graph as urg

config = make_config()
gc = config.genome_config
seeds = urg.build_seed_genomes(gc)
UPDATE = urg.OUTPUT_KEY_BY_NAME["parameter_update"]

print("1. are the recorded learning-rate keys exactly the edges into parameter_update, for every seed?")
print("  ", all(set(seed.learning_rate_connection_keys) == {key for key in seed.connections if key[1] == UPDATE} for seed in seeds.values()))

print("2. a child made by neat.DefaultReproduction.reproduce (real call, one generation)")
random.seed(0)
population = neat.Population(config)
members = {}
for index, seed in enumerate(seeds.values()):
    genome = copy.deepcopy(seed)
    genome.key = 1000 + index
    genome.fitness = float(index)
    members[genome.key] = genome
population.population = members
population.reproduction.genome_indexer = iter(range(5000, 10**9))
population.species.speciate(config, population.population, 0)
next_generation = population.reproduction.reproduce(config, population.species, config.pop_size, 0)
children = [genome for key, genome in next_generation.items() if key >= 5000]
elites = [genome for key, genome in next_generation.items() if key < 5000]
print(f"   {len(children)} children, {len(elites)} elites carried over")
print("   children with learning_rate_connection_keys:", sum(hasattr(child, "learning_rate_connection_keys") for child in children),
      "| with seed_name:", sum(hasattr(child, "seed_name") for child in children))
print("   elites with learning_rate_connection_keys:", sum(hasattr(elite, "learning_rate_connection_keys") for elite in elites))
unchanged = 0
for child in children:
    scaled = urg.scale_learning_rate(child, 0.1)
    unchanged += all(scaled.connections[key].weight == child.connections[key].weight for key in child.connections)
print(f"   scale_learning_rate(child, 0.1) leaves every weight unchanged in {unchanged}/{len(children)}")

print("3. returned genomes of my evolution runs (pickles in the verify directory)")
for path in sorted(glob.glob(f"{VERIFY}/evolve_*.pkl")):
    with open(path, "rb") as handle:
        data = pickle.load(handle)
    for generation_count, entry in data["results"].items():
        genome = entry["genome"]
        scaled = urg.scale_learning_rate(genome, 0.1)
        same = all(scaled.connections[key].weight == genome.connections[key].weight for key in genome.connections)
        print(f"   {path.split('/')[-1]} gen {generation_count}: has attribute {hasattr(genome, 'learning_rate_connection_keys')},"
              f" has seed_name {hasattr(genome, 'seed_name')}, scale_learning_rate is a no-op: {same}")

print("4. generation-0 style children (deepcopy + one mutate), 100 per seed")
random.seed(1)
total = key_error = disabled = kept = 0
for seed in seeds.values():
    for _ in range(100):
        child = copy.deepcopy(seed)
        child.mutate(gc)
        total += 1
        kept += hasattr(child, "learning_rate_connection_keys")
        try:
            urg.scale_learning_rate(child, 0.5)
        except KeyError:
            key_error += 1
            continue
        disabled += any(not child.connections[key].enabled for key in child.learning_rate_connection_keys)
print(f"   {total} children: attribute kept in {kept}; scale_learning_rate raises KeyError in {key_error}; a recorded edge is disabled in {disabled}")

print("5. evolve_update_rules.tune-style retuning of a reproduce()-made child: ten factors, how many distinct scores?")
problems = eur.make_problems(2, random_seed=1_000)
child = next(child for child in children if eur.score_rule(child, gc, problems, 10).valid)
values = {factor: eur.score_rule(urg.scale_learning_rate(child, factor), gc, problems, 10).training_area_log_ratio for factor in eur.LEARNING_RATE_FACTORS}
print("   distinct scores:", len(set(values.values())), "| 'best factor' chosen by min():", min(values, key=values.get))

print("6. bridge: update_rule_vae_bridge.py line 316")
print("  ", open("/home/user/learning-to-learn/update_rule_vae_bridge.py").read().split("\n")[315].strip())

print("7. the proposed attribute-free scale_update (auditor's function), stricter test: same inputs at every step,"
      " is update_t(scaled) == factor * update_t(original) for t = 1..5?")
sys.path.insert(0, AUDIT)
source = open(f"{AUDIT}/q3_scale_any_genome.py").read()
namespace = {}
start = source.index("def scale_update")
end = source.index("def first_update")
exec("import copy\nimport update_rule_graph as urg\nfrom neat.genes import DefaultNodeGene\nUPDATE = urg.OUTPUT_KEY_BY_NAME['parameter_update']\n" + source[start:end], namespace)
scale_update = namespace["scale_update"]


def updates(genome, steps=5):
    """Updates produced on a fixed input sequence (the parameter fed in does not depend on the rule's own output)."""
    optimizer = urg.UpdateRuleOptimizer(genome, gc)
    generator = torch.Generator().manual_seed(3)
    out = []
    for step in range(steps):
        parameter = torch.randn(4, generator=generator, dtype=torch.float64)
        gradient = torch.randn(4, generator=generator, dtype=torch.float64)
        loss = torch.tensor(0.8 + 0.1 * step, dtype=torch.float64)
        new = optimizer.step(loss, loss + 0.3, [("w", parameter)], [gradient])["w"]
        out.append(new - parameter)
    return torch.stack(out)


random.seed(4)
tested = first_ok = all_ok = feeds_other = feeds_other_and_breaks = not_plain = 0
for seed in seeds.values():
    for _ in range(300):
        child = copy.deepcopy(seed)
        for _ in range(random.randint(1, 4)):
            child.mutate(gc)
        base = updates(child)
        if not torch.isfinite(base).all() or float(base.abs().max()) > 1e12 or float(base.abs().max()) == 0.0:
            continue
        tested += 1
        scaled = updates(scale_update(child, gc, 0.3))
        tolerance = 1e-9 * (1.0 + float(base.abs().max()))
        ok_first = bool(torch.allclose(scaled[0], 0.3 * base[0], rtol=1e-6, atol=tolerance))
        ok_all = bool(torch.allclose(scaled, 0.3 * base, rtol=1e-6, atol=tolerance))
        first_ok += ok_first
        all_ok += ok_all
        node = child.nodes[UPDATE]
        not_plain += not (node.activation == "identity" and node.aggregation == "sum" and node.response == 1.0)
        feeds = any(key[0] == UPDATE and connection.enabled for key, connection in child.connections.items())
        feeds_other += feeds
        feeds_other_and_breaks += feeds and not ok_all
print(f"   {tested} mutated children with finite non-zero updates; parameter_update not a plain sum in {not_plain}")
print(f"   first update scaled exactly: {first_ok}/{tested}; all five updates scaled exactly: {all_ok}/{tested}")
print(f"   children in which parameter_update feeds another node through an enabled edge: {feeds_other}; of those, later updates not scaled: {feeds_other_and_breaks}")
same_weights = all(
    all(abs(scale_update(seed, gc, 0.3).connections[key].weight - urg.scale_learning_rate(seed, 0.3).connections[key].weight) < 1e-15 for key in seed.connections)
    for seed in seeds.values()
)
print("   on the ten seeds scale_update gives the same weights as scale_learning_rate:", same_weights)
