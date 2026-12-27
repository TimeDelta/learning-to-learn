"""A scale_learning_rate that needs no stored attribute and works on any genome (seed, child of reproduction,
genome decoded by the VAE bridge): if the parameter_update node is a plain sum, scale what enters it; otherwise
move its function into a new hidden node and scale the one edge from that node. Checked against the current
function on the seeds, and on mutated children by 'first update == factor * original first update'.

Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_scale_any_genome.py
"""
import copy, random, sys
import torch
S = "/tmp/claude-0/s/053510900313/scratchpad/audit/core"
sys.path.insert(0, S)
from common import make_config
import update_rule_graph as urg
from neat.genes import DefaultNodeGene
torch.set_num_threads(1)
UPDATE = urg.OUTPUT_KEY_BY_NAME["parameter_update"]


def scale_update(genome, genome_config, factor):
    scaled = copy.deepcopy(genome)
    node = scaled.nodes[UPDATE]
    plain = node.activation == "identity" and node.aggregation == "sum" and node.response == 1.0
    if not plain:  # push the node's function into a fresh hidden node, leave a plain sum behind
        key = genome_config.get_new_node_key(scaled.nodes)
        inner = DefaultNodeGene(key)
        inner.bias, inner.response, inner.activation, inner.aggregation = node.bias, node.response, node.activation, node.aggregation
        scaled.nodes[key] = inner
        for (source, target) in [k for k in scaled.connections if k[1] == UPDATE]:
            gene = scaled.connections.pop((source, target))
            moved = urg._new_connection_gene(genome_config, (source, key))
            moved.weight, moved.enabled = gene.weight, gene.enabled
            scaled.connections[(source, key)] = moved
        link = urg._new_connection_gene(genome_config, (key, UPDATE))
        link.weight, link.enabled = 1.0, True
        scaled.connections[(key, UPDATE)] = link
        node.bias, node.response, node.activation, node.aggregation = 0.0, 1.0, "identity", "sum"
    node.bias *= factor
    for (source, target), connection in scaled.connections.items():
        if target == UPDATE:
            connection.weight *= factor
    return scaled


def first_update(genome, genome_config):
    optimizer = urg.UpdateRuleOptimizer(genome, genome_config)
    # float64, so that (parameter + update) - parameter recovers the update to ~1e-16 instead of ~1e-7
    parameter = torch.tensor([0.3, -1.2, 2.0], dtype=torch.float64)
    gradient = torch.tensor([0.5, -0.25, 1.5], dtype=torch.float64)
    new = optimizer.step(torch.tensor(0.8, dtype=torch.float64), torch.tensor(1.1, dtype=torch.float64),
                         [("w", parameter)], [gradient])["w"]
    return new - parameter


config = make_config(); gc = config.genome_config
seeds = urg.build_seed_genomes(gc)
same_as_current = all(
    all(abs(scale_update(seed, gc, 0.3).connections[k].weight - urg.scale_learning_rate(seed, 0.3).connections[k].weight) < 1e-15
        for k in seed.connections) for seed in seeds.values())
print("on the ten seeds the attribute-free version gives the same weights as scale_learning_rate:", same_as_current)
random.seed(0)
total = exact = noop_current = not_plain = skipped = 0
for name, seed in seeds.items():
    for _ in range(100):
        child = copy.deepcopy(seed)
        for _ in range(random.randint(1, 4)):
            child.mutate(gc)
        try:
            base = first_update(child, gc)
        except ValueError:
            skipped += 1
            continue
        if not torch.isfinite(base).all() or float(base.abs().max()) > 1e15:
            skipped += 1
            continue
        total += 1
        node = child.nodes[UPDATE]
        not_plain += not (node.activation == "identity" and node.aggregation == "sum" and node.response == 1.0)
        new = first_update(scale_update(child, gc, 0.3), gc)
        exact += bool(torch.allclose(new, 0.3 * base, rtol=1e-6, atol=1e-13 * (1.0 + float(base.abs().max()))))
        reproduced = urg.UpdateRuleGenome(child.key)     # what neat's reproduce() hands back: no attribute
        reproduced.nodes, reproduced.connections = child.nodes, child.connections
        current = first_update(urg.scale_learning_rate(reproduced, 0.3), gc)
        noop_current += bool(torch.equal(current, base))
print(f"{total} mutated children with a finite first update (skipped {skipped}); parameter_update node no longer a plain sum in {not_plain}")
print(f"  attribute-free version: first update == 0.3 * original in {exact}/{total}")
print(f"  current scale_learning_rate on the same genomes as neat's reproduce() returns them: update unchanged in {noop_current}/{total}")
