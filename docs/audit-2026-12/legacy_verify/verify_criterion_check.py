"""Reviewer: what legacy-6 change (3) would flag. For each of the 26 seeds, run the repository's evaluate_optimizer
(25 steps, ManyLossMinimaModel on the run's RegressionTask, same initial model for every seed) and compare the final
training and validation loss with the untouched model's.  usage: verify_criterion_check.py SEED"""
import logging, math, random, sys, warnings
REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
warnings.filterwarnings("ignore")
import numpy as np, torch
seed = int(sys.argv[1])
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
logging.disable(logging.CRITICAL)
import neat
from genome import OptimizerGenome
from main import override_initial_population
from models import ManyLossMinimaModel
from population import GuidedPopulation
from relative_rank_stagnation import RelativeRankStagnation
from reproduction import GuidedReproduction
config = neat.Config(OptimizerGenome, GuidedReproduction, neat.DefaultSpeciesSet, RelativeRankStagnation, "neat-config")
pop = GuidedPopulation(config)
override_initial_population(pop, config)
width = pop.task.train_data.num_input_features
model = ManyLossMinimaModel(width)
def losses(m):
    with torch.enable_grad():
        tr = float(pop.task.evaluate_metrics(m, pop.task.train_data).detach().sum())
        va = float(pop.task.evaluate_metrics(m, pop.task.valid_data).detach().sum())
    return tr, va
tr0, va0 = losses(model)
rows = []
for g in pop.population.values():
    name = g.optimizer_path.split("/")[-1].replace("_backprop.pt", "")
    m = ManyLossMinimaModel(width); m.load_state_dict(model.state_dict())
    try:
        res = pop.evaluate_optimizer(g.optimizer, m, steps=25)
    except Exception as exc:
        rows.append((name, None, None, "raised %s" % type(exc).__name__)); continue
    if res is None:
        rows.append((name, None, None, "invalid")); continue
    tr, va = losses(m)
    rows.append((name, tr, va, ""))
ok = [r for r in rows if r[1] is not None]
train_up = sorted(r[0] for r in ok if not math.isfinite(r[1]) or r[1] > tr0)
valid_up = sorted(r[0] for r in ok if not math.isfinite(r[2]) or r[2] > va0)
print("seed %d (input width %d): untouched model train %.4f valid %.4f | evaluated %d of 26, problems %s" % (
    seed, width, tr0, va0, len(ok), [(r[0], r[3]) for r in rows if r[1] is None]))
print("   final TRAINING loss above initial: %d %s" % (len(train_up), train_up))
print("   final VALIDATION loss above initial: %d %s" % (len(valid_up), valid_up))
rn = [r for r in ok if r[0] == "rmsprop_norm"]
if rn:
    print("   rmsprop_norm final train %.4g valid %.4g" % (rn[0][1], rn[0][2]))
