"""core-4: does rule_complexity count machinery that cannot reach parameter_update? Verifier's own check."""
import copy
import random
import sys

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify")
from vcommon import live_complexity, live_edges, live_nodes, live_shape, make_config

import torch

import evolve_update_rules as eur
import update_rule_graph as urg

config = make_config()
gc = config.genome_config
seeds = urg.build_seed_genomes(gc)


def trajectory(genome, steps=6, dtype=torch.float64):
    """Parameters after each step on fixed pseudo-data (gradient depends on the parameter and the step)."""
    optimizer = urg.UpdateRuleOptimizer(genome, gc)
    generator = torch.Generator().manual_seed(7)
    values = {"a": torch.randn(2, 3, generator=generator, dtype=dtype), "b": torch.randn(4, generator=generator, dtype=dtype)}
    previous = torch.tensor(0.0, dtype=dtype)
    out = []
    for step in range(steps):
        gradients = [torch.sin(value * (1.3 + step)) + 0.3 * value for value in values.values()]
        loss = sum((value**2).sum() for value in values.values()) / 10.0 + 0.7
        values = optimizer.step(loss, previous, list(values.items()), gradients)
        previous = loss
        out.append(torch.cat([value.flatten() for value in values.values()]))
    return torch.stack(out)


# ---- 1. hand-built example: SGD plus an accumulator written to next_state_2 that nothing reads --------
sgd = seeds["sgd"]
dead = copy.deepcopy(sgd)
square_key = gc.get_new_node_key(dead.nodes)
node = urg.DefaultNodeGene(square_key)
node.bias, node.response, node.activation, node.aggregation = 0.0, 1.0, "square", "sum"
dead.nodes[square_key] = node
for key, weight in (((urg.INPUT_KEY_BY_NAME["gradient"], square_key), 1.0),
                    ((square_key, urg.OUTPUT_KEY_BY_NAME["next_state_2"]), 1.0),
                    ((urg.INPUT_KEY_BY_NAME["state_2"], urg.OUTPUT_KEY_BY_NAME["next_state_2"]), 1.0)):
    gene = urg._new_connection_gene(gc, key)
    gene.weight, gene.enabled = weight, True
    dead.connections[key] = gene
print("1. sgd + dead accumulator: same trajectory", bool(torch.equal(trajectory(sgd), trajectory(dead))),
      "| rule_complexity", urg.rule_complexity(sgd), "->", urg.rule_complexity(dead),
      "| live complexity", live_complexity(dead),
      "| structure_signature differs", eur.structure_signature(sgd) != eur.structure_signature(dead))
print("   required_node_keys(sgd) =", sorted(urg.required_node_keys(sgd)), "(all four outputs, whatever is connected)")

# ---- 2. 1000 children after 1..4 mutations ---------------------------------------------------------
random.seed(2026)
total = inflated = changed = cyclic = nonfinite_equal = 0
excess = []
by_seed = {}
for name, seed in seeds.items():
    for _ in range(100):
        child = copy.deepcopy(seed)
        for _ in range(random.randint(1, 4)):
            child.mutate(gc)
        total += 1
        full, live = urg.rule_complexity(child), live_complexity(child)
        assert live <= full
        if full > live:
            inflated += 1
            excess.append(full - live)
            by_seed[name] = by_seed.get(name, 0) + 1
        pruned = copy.deepcopy(child)
        keep = set(live_edges(child))
        for key, connection in pruned.connections.items():
            if connection.enabled and key not in keep:
                connection.enabled = False
        try:
            a, b = trajectory(child), trajectory(pruned)
        except ValueError:
            cyclic += 1
            continue
        if not torch.equal(torch.nan_to_num(a, nan=1e300, posinf=1e301, neginf=-1e301), torch.nan_to_num(b, nan=1e300, posinf=1e301, neginf=-1e301)):
            changed += 1
print(f"2. {total} children (1-4 mutate() calls; {cyclic} cyclic): rule_complexity > live complexity in {inflated} "
      f"({inflated / total:.0%}); mean excess {sum(excess) / max(1, len(excess)):.2f}, max {max(excess)}")
print(f"   trajectory changed when every enabled edge outside the live part is disabled: {changed}")
print("   inflated children per seed (of 100):", by_seed)

# ---- 3. one mutate(): how often does a single added connection land on a dead next_state output? ----
random.seed(5)
count = dead_target = 0
for name, seed in seeds.items():
    for _ in range(300):
        child = copy.deepcopy(seed)
        before = set(child.connections)
        child.mutate_add_connection(gc)
        added = set(child.connections) - before
        if added:
            count += 1
            (key,) = added
            dead_target += key[1] not in live_nodes(child)
print(f"3. forced add_connection: {count} added, {dead_target} ({dead_target / count:.0%}) end on a node that cannot reach parameter_update")

# ---- 4. structure_signature on forced add_node children ------------------------------------------
random.seed(11)
new = same_behaviour = same_live_shape = 0
n = 0
for name, seed in seeds.items():
    for _ in range(20):
        child = copy.deepcopy(seed)
        child.mutate_add_node(gc)
        n += 1
        new += eur.structure_signature(child) != eur.structure_signature(seed)
        same_behaviour += bool(torch.equal(trajectory(child), trajectory(seed)))
        same_live_shape += live_shape(child) == live_shape(seed)
print(f"4. forced add_node on seeds: {n} children; structure_signature differs from parent {new}; identical trajectory {same_behaviour};"
      f" same key-free live shape {same_live_shape}")
shapes = {name: live_shape(seed) for name, seed in seeds.items()}
print("   distinct key-free live shapes among the ten seeds:", len(set(shapes.values())),
      "| equal pairs:", [(a, b) for a in shapes for b in shapes if a < b and shapes[a] == shapes[b]])
print("   distinct structure_signature among the ten seeds:", len({eur.structure_signature(seed) for seed in seeds.values()}))
