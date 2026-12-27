"""Check the stated cause of dead offspring and how much of each seed's computation is visible to the genome."""
import copy
import logging
import sys
import warnings

REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/scripts")
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

import torch

torch.set_num_threads(1)
from diagnose_offspring_validity import build_population  # noqa: E402

population, config = build_population("neat-config")


def count_nodes(block):
    top = 0
    nested = 0
    for node in block.nodes():
        top += 1
        for inner in node.blocks():
            a, b = count_nodes(inner)
            nested += a + b
    return top, nested


print("seed                 genome nodes/conns | TorchScript forward graph: top-level nodes, nodes inside nested blocks |"
      " has serialized_module, graph_ir")
rows = []
for key, genome in sorted(population.population.items()):
    name = genome.optimizer_path.split("/")[-1].replace("_backprop.pt", "")
    module = torch.jit.load(genome.optimizer_path)
    top, nested = count_nodes(module.graph)
    graph_dict = getattr(genome, "graph_dict", None) or {}
    rows.append((name, len(genome.nodes), len(genome.connections), top, nested,
                 getattr(genome, "serialized_module", None) is not None, "graph_ir" in graph_dict))
for row in rows:
    print("%-20s %3d / %3d           | %3d top-level, %4d nested (%.0f%% of all nodes are nested) | %s, %s" % (
        row[0], row[1], row[2], row[3], row[4], 100.0 * row[4] / max(1, row[3] + row[4]), row[5], row[6]))
tot_top = sum(r[3] for r in rows)
tot_nested = sum(r[4] for r in rows)
print("all seeds: top-level %d, nested %d -> %.1f%% of TorchScript nodes live inside loop/if blocks" % (
    tot_top, tot_nested, 100.0 * tot_nested / (tot_top + tot_nested)))

seed = population.population[9]  # adam
print("\nchild of", seed.optimizer_path)
parent = copy.deepcopy(seed)
parent.fitness = 0.0
child = config.genome_type(999)
child.configure_crossover(parent, parent, config.genome_config)
print("  after configure_crossover (no mutate): serialized_module is None ->", getattr(child, "serialized_module", None) is None,
      "| graph_dict is None ->", getattr(child, "graph_dict", None) is None,
      "| nodes/conns", len(child.nodes), len(child.connections))
child.compile_optimizer(config.genome_config)
optimizer = child.optimizer
print("  compiled optimizer:", type(optimizer).__name__, getattr(optimizer, "original_name", ""))
model = torch.nn.Linear(3, 1)
x = torch.randn(8, 3)
loss = (model(x) ** 2).mean()
out = optimizer(loss, torch.zeros(()), list(model.named_parameters()))
print("  forward() returns keys", sorted(out.keys()), "for a model whose parameters are", [n for n, _ in model.named_parameters()])
print("  value under key '0' equals the loss:", bool(torch.allclose(next(iter(out.values())), loss)))
