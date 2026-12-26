"""Reviewer: run the adafactor seed through GuidedPopulation.evaluate_optimizer for tasks with 1, 2, 5 input features."""
import logging, random, sys, warnings
REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
import numpy as np, torch, neat
torch.set_num_threads(1)
from genome import OptimizerGenome
from main import override_initial_population
from models import ManyLossMinimaModel
from population import GuidedPopulation
from relative_rank_stagnation import RelativeRankStagnation
from reproduction import GuidedReproduction
from tasks import RegressionTask
from metrics import MSELoss

random.seed(0); np.random.seed(0); torch.manual_seed(0)
cfg = neat.Config(OptimizerGenome, GuidedReproduction, neat.DefaultSpeciesSet, RelativeRankStagnation, "neat-config")
pop = GuidedPopulation(cfg)
override_initial_population(pop, cfg)
by_name = {g.optimizer_path.split("/")[-1].replace("_backprop.pt", ""): g for g in pop.population.values()}
retries = []
orig_reset = GuidedPopulation._reset_optimizer_state
def spy(optimizer, named_params):
    if named_params is not None:
        retries.append(1)
    return orig_reset(optimizer, named_params)
GuidedPopulation._reset_optimizer_state = staticmethod(spy)
for width in (1, 2, 5, 10):
    random.seed(1); np.random.seed(1); torch.manual_seed(1)
    pop.task = RegressionTask(true_dims=3, observed_dims=width, metrics=[MSELoss()], num_samples=200, train_ratio=0.6, silent=True)
    for name in ("adafactor", "adam"):
        retries.clear()
        model = ManyLossMinimaModel(pop.task.train_data.num_input_features)
        try:
            res = pop.evaluate_optimizer(by_name[name].optimizer, model, steps=25)
            out = "finished; validation MSE %.4f" % list(res[1].values())[0]
        except Exception as exc:  # noqa: BLE001
            out = "RAISED %s: %s" % (type(exc).__name__, str(exc).strip().splitlines()[-1])
        print("input features=%2d %-9s state-reset retries in 25 steps=%2d -> %s" % (width, name, len(retries), out))
