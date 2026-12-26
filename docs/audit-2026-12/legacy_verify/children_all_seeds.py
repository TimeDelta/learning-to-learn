"""Reviewer: for all 26 seeds, does the seed, a crossover-only child and a mutated child change any model parameter?
Independent of scripts/diagnose_offspring_validity.py: a plain Linear(3,1) model and my own activity test."""
import copy, logging, random, sys, warnings
REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
import torch, torch.nn as nn, neat
torch.set_num_threads(1); random.seed(11); torch.manual_seed(11)
from genome import OptimizerGenome
from main import override_initial_population
from population import GuidedPopulation
from relative_rank_stagnation import RelativeRankStagnation
from reproduction import GuidedReproduction
cfg = neat.Config(OptimizerGenome, GuidedReproduction, neat.DefaultSpeciesSet, RelativeRankStagnation, "neat-config")
pop = GuidedPopulation(cfg)
override_initial_population(pop, cfg)
x = torch.randn(16, 3); y = torch.randn(16, 1)
def active(opt):
    """True if two consecutive optimizer calls change at least one parameter of a fresh model."""
    lin = nn.Linear(3, 1)
    before = {k: v.detach().clone() for k, v in lin.named_parameters()}
    prev = torch.zeros(1)
    for _ in range(2):
        loss = ((lin(x) - y) ** 2).mean().reshape(1)
        out = dict(opt(loss, prev, list(lin.named_parameters())))
        if not all(k in out and tuple(out[k].shape) == tuple(before[k].shape) for k in before):
            return False, sorted(out)
        lin.load_state_dict({k: out[k].detach() for k in before}); prev = loss.detach()
    return any(not torch.equal(before[k], p.detach()) for k, p in lin.named_parameters()), sorted(out)
n_seed = n_child = n_mut = n_mut_total = errors = 0
keysets = set()
for g in pop.population.values():
    ok, _ = active(g.optimizer); n_seed += ok
    parent = copy.deepcopy(g); parent.fitness = 0.0
    child = cfg.genome_type(9000); child.configure_crossover(parent, parent, cfg.genome_config)
    child.compile_optimizer(cfg.genome_config)
    ok, keys = active(child.optimizer); n_child += ok; keysets.add(tuple(keys))
    for j in range(3):
        m = cfg.genome_type(9100 + j); m.configure_crossover(parent, parent, cfg.genome_config)
        m.mutate(cfg.genome_config)
        n_mut_total += 1
        try:
            m.compile_optimizer(cfg.genome_config)
            ok, keys = active(m.optimizer); n_mut += ok; keysets.add(tuple(keys))
        except Exception as exc:
            errors += 1
print("seeds active as loaded: %d/26" % n_seed)
print("crossover-only children active: %d/26" % n_child)
print("children active after one mutate(): %d/%d (compile or call raised for %d)" % (n_mut, n_mut_total, errors))
print("key sets returned by children:", sorted(keysets))
