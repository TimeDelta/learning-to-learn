"""Q3 (structure): node keys, attributes on children, crossover between seeds, speciation, structural validity.

Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
          /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_structure.py
"""
import copy
import random
import sys

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core")
from common import make_config, quadratic_loss, run_rule

import neat
import torch

import update_rule_graph as urg
from update_rule_vae_bridge import canonical_form

config = make_config()
genome_config = config.genome_config
seeds = urg.build_seed_genomes(genome_config)

print("=== 1. node keys ===")
hidden_keys_by_seed = {name: {key for key in genome.nodes if key >= len(urg.OUTPUT_NAMES)} for name, genome in seeds.items()}
all_hidden = [key for keys in hidden_keys_by_seed.values() for key in keys]
print(f"  hidden keys over the ten seeds: {len(all_hidden)} keys, {len(set(all_hidden))} distinct, range {min(all_hidden)}..{max(all_hidden)}")
probe = copy.deepcopy(seeds["adam"])
first_new_key = genome_config.get_new_node_key(probe.nodes)
print(f"  first key handed out by genome_config.get_new_node_key after build_seed_genomes: {first_new_key}")

# build_seed_genomes called a second time on the same config (the pytest fixture does this for every test)
random.seed(0)
child_a = copy.deepcopy(seeds["sgd"])
child_a.mutate_add_node(genome_config)
key_a = max(child_a.nodes)
seeds_again = urg.build_seed_genomes(genome_config)
child_b = copy.deepcopy(seeds_again["lion"])
child_b.mutate_add_node(genome_config)
key_b = max(child_b.nodes)
print(f"  new hidden key in a child of sgd: {key_a}; after a second build_seed_genomes, new hidden key in a child of lion: {key_b}")
print(f"  -> unrelated nodes share a key: {key_a == key_b}")
try:
    child_a.mutate_add_node(genome_config)  # the counter was rewound below a key child_a already holds
    child_a.mutate_add_node(genome_config)
    print("  mutating the older child again: no error")
except AssertionError as error:
    print(f"  mutating the older child again raises AssertionError in get_new_node_key ({error!r})")

seeds = urg.build_seed_genomes(genome_config)

print("\n=== 2. attributes learning_rate_connection_keys / seed_name on children ===")
random.seed(1)
parent1, parent2 = copy.deepcopy(seeds["adam"]), copy.deepcopy(seeds["adam"])
parent1.fitness, parent2.fitness = 1.0, 0.5
bred = urg.UpdateRuleGenome(777)
bred.configure_crossover(parent1, parent2, genome_config)
print(
    "  child made the way neat.DefaultReproduction.reproduce makes it (genome_type(key).configure_crossover):"
    f" has learning_rate_connection_keys={hasattr(bred, 'learning_rate_connection_keys')},"
    f" has seed_name={hasattr(bred, 'seed_name')}"
)
scaled = urg.scale_learning_rate(bred, 0.1)
same = all(scaled.connections[key].weight == bred.connections[key].weight for key in bred.connections)
print(f"  scale_learning_rate(child, 0.1) leaves every weight unchanged (silent no-op): {same}")

stale_missing = stale_disabled = total = raised = 0
random.seed(2)
for name, seed in seeds.items():
    for _ in range(100):
        child = copy.deepcopy(seed)  # how evolve() builds generation 0
        child.mutate(genome_config)
        total += 1
        keys = child.learning_rate_connection_keys
        missing = [key for key in keys if key not in child.connections]
        disabled = [key for key in keys if key in child.connections and not child.connections[key].enabled]
        stale_missing += bool(missing)
        stale_disabled += bool(disabled)
        try:
            urg.scale_learning_rate(child, 0.5)
        except KeyError:
            raised += 1
print(
    f"  deepcopy+mutate children (generation 0 of evolve): {total}; learning-rate key deleted in {stale_missing},"
    f" learning-rate edge disabled (split by add_node or flipped) in {stale_disabled};"
    f" scale_learning_rate raises KeyError for {raised}"
)

print("\n=== 3. crossover between two different seeds ===")
random.seed(3)
identical_to_fitter = mixtures = 0
shared_connection_keys = 0
for name1, seed1 in seeds.items():
    for name2, seed2 in seeds.items():
        if name1 == name2:
            continue
        a, b = copy.deepcopy(seed1), copy.deepcopy(seed2)
        a.fitness, b.fitness = 1.0, 0.0  # a is the fitter parent
        shared_connection_keys += len(set(a.connections) & set(b.connections))
        child = urg.UpdateRuleGenome(999)
        child.configure_crossover(a, b, genome_config)
        if canonical_form(child) == canonical_form(a) and set(child.nodes) == set(a.nodes):
            identical_to_fitter += 1
        else:
            mixtures += 1
print(
    f"  90 ordered seed pairs: child identical to the fitter parent in {identical_to_fitter}, anything else in {mixtures};"
    f" connection keys shared between the two parents, summed over pairs: {shared_connection_keys}"
)

print("\n=== 4. speciation of generation 0 under neat-config-update-rules ===")
distances = []
names = list(seeds)
for i, name1 in enumerate(names):
    for name2 in names[i + 1 :]:
        distances.append((seeds[name1].distance(seeds[name2], genome_config), name1, name2))
distances.sort()
print(f"  genome.distance between default seeds: min {distances[0][0]:.3f} ({distances[0][1]}, {distances[0][2]}),"
      f" max {distances[-1][0]:.3f} ({distances[-1][1]}, {distances[-1][2]}); compatibility_threshold = "
      f"{config.species_set_config.compatibility_threshold}")
scaled_distances = []
for factor1 in (0.01, 300.0):
    for factor2 in (0.01, 300.0):
        for i, name1 in enumerate(names):
            for name2 in names[i + 1 :]:
                scaled_distances.append(
                    urg.scale_learning_rate(seeds[name1], factor1).distance(
                        urg.scale_learning_rate(seeds[name2], factor2), genome_config
                    )
                )
print(f"  the same with learning rates scaled by 0.01 or 300 (extremes of LEARNING_RATE_FACTORS): max {max(scaled_distances):.3f}")

random.seed(4)
population = {}
seed_list = list(seeds.values())
for index in range(config.pop_size):
    genome = copy.deepcopy(seed_list[index % len(seed_list)])
    genome.key = 1000 + index
    if index >= len(seed_list):
        genome.mutate(genome_config)
    population[genome.key] = genome
species_set = neat.DefaultSpeciesSet(config.species_set_config, neat.reporting.ReporterSet())
species_set.speciate(config, population, 0)
print(f"  species formed from a generation-0 population built like evolve(): {len(species_set.species)}"
      f" (sizes {[len(s.members) for s in species_set.species.values()]})")

print("\n=== 5. structural validity of mutated children (1 to 8 successive mutate() calls) ===")
random.seed(5)
torch.manual_seed(0)
initial_values = [torch.randn(3, 2), torch.randn(4)]
problems = {"missing output node": 0, "dangling connection endpoint": 0, "connection into an input pin": 0,
            "connection between two outputs": 0, "interpreter raised": 0, "wrong output shape": 0}
count = 0
for name, seed in seeds.items():
    for _ in range(60):
        child = copy.deepcopy(seed)
        for _ in range(random.randint(1, 8)):
            child.mutate(genome_config)
        count += 1
        if any(key not in child.nodes for key in urg.OUTPUT_KEY_BY_NAME.values()):
            problems["missing output node"] += 1
        for (source, target), connection in child.connections.items():
            if connection.key != (source, target) or target not in child.nodes or (source >= 0 and source not in child.nodes):
                problems["dangling connection endpoint"] += 1
            if target < 0:
                problems["connection into an input pin"] += 1
            if source in urg.OUTPUT_KEY_BY_NAME.values() and target in urg.OUTPUT_KEY_BY_NAME.values():
                problems["connection between two outputs"] += 1
        try:
            final_values = run_rule(child, genome_config, initial_values, 3)
            if [value.shape for value in final_values] != [value.shape for value in initial_values]:
                problems["wrong output shape"] += 1
        except Exception as error:  # noqa: BLE001
            problems["interpreter raised"] += 1
            print("   ", type(error).__name__, error)
print(f"  {count} children: {problems}")
