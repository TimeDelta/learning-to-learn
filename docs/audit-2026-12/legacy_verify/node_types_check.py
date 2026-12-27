"""Reviewer: what do seed genomes hold as node_type, and is the novelty descriptor stable across processes/seeds?"""
import logging, random, sys, warnings, collections
REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
import neat, torch
torch.set_num_threads(1)
seed = int(sys.argv[1]); random.seed(seed); torch.manual_seed(seed)
from genome import OptimizerGenome
from main import load_guided_population_overrides, override_initial_population
from population import GuidedPopulation
from relative_rank_stagnation import RelativeRankStagnation
from reproduction import GuidedReproduction
from novelty import graph_behavior_descriptor
cfg = neat.Config(OptimizerGenome, GuidedReproduction, neat.DefaultSpeciesSet, RelativeRankStagnation, "neat-config")
print("config.genome_config node_type_default=%r node_type_options=%r" % (
    getattr(cfg.genome_config, "node_type_default", "<absent>"), getattr(cfg.genome_config, "node_type_options", "<absent>")))
pop = GuidedPopulation(cfg)
override_initial_population(pop, cfg)
by_name = {g.optimizer_path.split("/")[-1].replace("_backprop.pt", ""): g for g in pop.population.values()}
g = by_name["adam"]
ts_kinds = collections.Counter(n.kind() for n in g.optimizer.graph.nodes())
gene_types = collections.Counter(str(n.node_type) for n in g.nodes.values())
kind_attr = collections.Counter(str(n.dynamic_attributes.get("__node_kind__")) for n in g.nodes.values())
print("adam TorchScript top-level node kinds:", dict(ts_kinds))
print("adam NodeGene.node_type values     :", dict(gene_types))
print("adam NodeGene __node_kind__ attrs   :", dict(kind_attr))
match = sum(1 for n in g.nodes.values() if n.dynamic_attributes.get("__node_kind__") == n.node_type)
print("adam nodes whose node_type equals the TorchScript kind recorded in __node_kind__: %d of %d" % (match, len(g.nodes)))
tot = 0; tot_match = 0
for name, gg in by_name.items():
    for n in gg.nodes.values():
        k = n.dynamic_attributes.get("__node_kind__")
        if k is None: continue
        tot += 1; tot_match += (k == n.node_type)
print("all seeds: node genes with a recorded TorchScript kind: %d; node_type equal to it: %d" % (tot, tot_match))
desc = {name: graph_behavior_descriptor(gg) for name, gg in by_name.items()}
groups = collections.defaultdict(list)
for name, d in desc.items(): groups[d].append(name)
print("seed %d: distinct descriptors %d of %d; identical groups: %s" % (seed, len(groups), len(desc), sorted(sorted(v) for v in groups.values() if len(v) > 1)))
print("adam descriptor:", [round(x, 4) for x in desc["adam"]])
