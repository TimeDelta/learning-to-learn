"""Reviewer: (1) why an unmutated child does not update parameters; (2) share of TorchScript nodes inside nested blocks."""
import copy, glob, logging, os, random, sys, warnings
REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
import torch, torch.nn as nn, neat
torch.set_num_threads(1); random.seed(5); torch.manual_seed(5)
from genome import OptimizerGenome
import graph_builder
from main import load_guided_population_overrides, override_initial_population
from population import GuidedPopulation
from relative_rank_stagnation import RelativeRankStagnation
from reproduction import GuidedReproduction

cfg = neat.Config(OptimizerGenome, GuidedReproduction, neat.DefaultSpeciesSet, RelativeRankStagnation, "neat-config")
pop = GuidedPopulation(cfg)
override_initial_population(pop, cfg)
by_name = {g.optimizer_path.split("/")[-1].replace("_backprop.pt", ""): g for g in pop.population.values()}

built = []
orig_init = graph_builder.DynamicOptimizerModule.__init__
def spy(self, *a, **k):
    built.append(1); return orig_init(self, *a, **k)
graph_builder.DynamicOptimizerModule.__init__ = spy

lin = nn.Linear(3, 1)
x = torch.randn(8, 3); y = torch.randn(8, 1)
def call(opt):
    loss = ((lin(x) - y) ** 2).mean().reshape(1)
    out = opt(loss, torch.zeros(1), list(lin.named_parameters()))
    return dict(out)

print("1. cause check")
for name in ("adam", "gradient_descent", "radam"):
    seed = by_name[name]
    print("  seed %-17s serialized_module is None=%s graph_dict keys=%s" % (
        name, seed.serialized_module is None, sorted(k for k in seed.graph_dict if k != "node_attributes")))
    out = call(seed.optimizer)
    changed = any(not torch.equal(out[k], p) for k, p in lin.named_parameters() if k in out)
    print("      seed optimizer returns keys %s; any parameter value changed: %s" % (sorted(out), changed))
    parent = copy.deepcopy(seed); parent.fitness = 0.0
    child = cfg.genome_type(9000)
    child.configure_crossover(parent, parent, cfg.genome_config)
    print("      child after configure_crossover only: serialized_module=%r graph_dict=%r nodes=%d connections=%d" % (
        child.serialized_module, child.graph_dict, len(child.nodes), len(child.connections)))
    n_before = len(built)
    child.compile_optimizer(cfg.genome_config)
    print("      compile_optimizer built DynamicOptimizerModule: %s; graph_dict keys now %s; module class %s" % (
        len(built) > n_before, sorted(child.graph_dict), getattr(child.optimizer, "original_name", type(child.optimizer).__name__)))
    out = call(child.optimizer)
    print("      child optimizer returns keys %s for model parameters %s; shapes %s" % (
        sorted(out), [k for k, _ in lin.named_parameters()], {k: tuple(v.shape) for k, v in out.items()}))
    # mutate() path: does it matter?
    child2 = cfg.genome_type(9001); child2.configure_crossover(parent, parent, cfg.genome_config)
    had = child2.serialized_module
    child2.mutate(cfg.genome_config)
    print("      serialized_module before mutate: %r, after: %r" % (had, child2.serialized_module))

print("\n2. TorchScript nodes: top level vs inside nested blocks")
def count(block):
    top = 0; nested = 0
    for node in block.nodes():
        top += 1
        for sub in node.blocks():
            t, n = count(sub)
            nested += t + n
    return top, nested
tot_top = tot_nested = 0
rows = {}
for path in sorted(glob.glob(REPO + "/computation_graphs/optimizers/*.pt")):
    name = os.path.basename(path).replace("_backprop.pt", "")
    m = torch.jit.load(path)
    top, nested = count(m.graph)
    rows[name] = (top, nested, len(by_name[name].nodes))
    tot_top += top; tot_nested += nested
for name in ("adam", "adafactor", "gradient_descent"):
    print("  %-17s top-level nodes=%d nested nodes=%d node genes=%d" % ((name,) + rows[name]))
print("  all %d seeds: top-level=%d nested=%d total=%d nested share=%.1f%%; node genes per genome %d..%d" % (
    len(rows), tot_top, tot_nested, tot_top + tot_nested, 100 * tot_nested / (tot_top + tot_nested),
    min(r[2] for r in rows.values()), max(r[2] for r in rows.values())))
print("  genes == top-level nodes + 3 input pins for every seed:", all(r[2] == r[0] + 3 for r in rows.values()),
      [(n, r) for n, r in rows.items() if r[2] != r[0] + 3][:6])
