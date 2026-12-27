"""E13: does giving each task more samples than the model has parameters remove the conflict between the
training-area objective and validation loss? Same generator (tasks.RegressionTask), num_samples=5000 instead of
random.randint(100, 1000); 16 problems; seeds at their run-0 tuned learning rates (not retuned)."""
import math
import pickle
import random
import time
import warnings

from common import *
from models import ManyLossMinimaModel
from scipy.stats import spearmanr
from tasks import RegressionTask
from update_rule_graph import UpdateRuleOptimizer, build_seed_genomes, scale_learning_rate

config = make_config()
table = pickle.load(open(os.path.join(SCRATCH, "tuned_run0.pkl"), "rb"))["table"]
seeds = build_seed_genomes(config.genome_config)
NOISE_VARIANCE = (math.pi / 10) ** 2


def make_problems_n(count, seed, num_samples):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    problems = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(count):
            task = RegressionTask.random_init(num_samples=num_samples, silent=True)
            model = ManyLossMinimaModel(task.train_data.inputs.shape[-1])
            problems.append(eur.EvaluationProblem(
                torch.tensor(task.train_data.inputs, dtype=torch.float32), torch.tensor(task.train_data.outputs, dtype=torch.float32),
                torch.tensor(task.valid_data.inputs, dtype=torch.float32), torch.tensor(task.valid_data.outputs, dtype=torch.float32),
                {n: p.detach().clone() for n, p in model.named_parameters()}, model))
    return problems


def trajectory(genome, problem, steps):
    opt = UpdateRuleOptimizer(genome, config.genome_config)
    params = {n: v.clone().requires_grad_(True) for n, v in problem.initial_parameters.items()}
    prev = torch.zeros(())
    train, valid = [], []
    for _ in range(steps + 1):
        with torch.no_grad():
            valid.append(float(eur._mean_squared_error(problem, params, problem.validation_inputs, problem.validation_targets)))
        loss = eur._mean_squared_error(problem, params, problem.train_inputs, problem.train_targets)
        train.append(float(loss.detach()))
        if len(train) == steps + 1 or not math.isfinite(train[-1]):
            break
        names = list(params)
        grads = torch.autograd.grad(loss, [params[n] for n in names], allow_unused=True)
        new = opt.step(loss.detach(), prev, [(n, params[n].detach()) for n in names], grads)
        params = {n: new[n].detach().requires_grad_(True) for n in names}
        prev = loss.detach()
    return np.array(train), np.array(valid)


names = ["sgd", "nesterov", "rmsprop", "adam", "adabelief", "lion"]
for label, num_samples in (("current: 100-1000 samples per task", None), ("5000 samples per task", 5000)):
    t0 = time.perf_counter()
    problems = make_problems_n(16, 4242, num_samples)
    n_train = [p.train_inputs.shape[0] for p in problems]
    n_param = [sum(v.numel() for v in p.initial_parameters.values()) for p in problems]
    rows = {}
    for name in names:
        genome = scale_learning_rate(seeds[name], table[name]["best_factor"])
        trajs = [trajectory(genome, p, 150) for p in problems]
        ok = [t for t in trajs if len(t[0]) == 151]
        area30 = np.mean([math.log(np.mean(t[0][:30]) / t[0][0]) for t in ok])
        area150 = np.mean([math.log(np.mean(t[0][:150]) / t[0][0]) for t in ok])
        v30 = np.mean([math.log(t[1][30] / t[1][0]) for t in ok])
        v150 = np.mean([math.log(t[1][150] / t[1][0]) for t in ok])
        rows[name] = (area30, v30, area150, v150, sum(1 for t in ok if t[1][150] > t[1][30]), sum(1 for t in ok if t[0][150] < NOISE_VARIANCE), len(ok))
    print(f"{label}: median training samples {int(np.median(n_train))}, median parameters {int(np.median(n_param))}  ({time.perf_counter()-t0:.0f}s)")
    for name, r in rows.items():
        print(f"   {name:10s} area ratio 30: {math.exp(r[0]):.3f}  validation ratio 30: {math.exp(r[1]):.3f} | area 150: {math.exp(r[2]):.3f} validation 150: {math.exp(r[3]):.3f}"
              f" | validation at 150 above validation at 30 on {r[4]}/{r[6]} problems; training loss below noise variance at 150 on {r[5]}/{r[6]}")
    print("   Spearman over these %d seeds between training area and final validation: 30 steps %+.2f, 150 steps %+.2f" % (
        len(names), spearmanr([rows[n][0] for n in names], [rows[n][1] for n in names]).statistic,
        spearmanr([rows[n][2] for n in names], [rows[n][3] for n in names]).statistic))
