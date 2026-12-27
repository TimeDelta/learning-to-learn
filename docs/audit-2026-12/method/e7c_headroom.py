"""E7c: how much room does the benchmark leave below tuned SGD on validation loss?
For each of the 40 held-out problems of run 0: validation loss after every step (150 steps) for three
validation-tuned seeds; 'oracle' = best validation loss over rules and steps (early stopping with hindsight).
Also where the training loss sits relative to the label-noise variance (pi/10)^2."""
import math
import pickle
import time

from common import *
from update_rule_graph import UpdateRuleOptimizer, build_seed_genomes, scale_learning_rate

run = 0
config = make_config()
seed_all(run)
held = eur.make_problems(40, random_seed=2_000_000 + run)
table = pickle.load(open(os.path.join(SCRATCH, "validation_tuned_run0.pkl"), "rb"))["table"]
area_table = pickle.load(open(os.path.join(SCRATCH, "tuned_run0.pkl"), "rb"))["table"]
seeds = build_seed_genomes(config.genome_config)
NOISE_VARIANCE = (math.pi / 10) ** 2


def trajectory(genome, problem, steps):
    opt = UpdateRuleOptimizer(genome, config.genome_config)
    opt.reset()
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


t0 = time.perf_counter()
rules = {
    "sgd (validation-tuned)": scale_learning_rate(seeds["sgd"], table["sgd"]["best_factor"]),
    "adam (validation-tuned)": scale_learning_rate(seeds["adam"], table["adam"]["best_factor"]),
    "adabelief (area-tuned)": scale_learning_rate(seeds["adabelief"], area_table["adabelief"]["best_factor"]),
}
out = {}
for name, genome in rules.items():
    out[name] = [trajectory(genome, p, 150) for p in held]
print("%.1fs" % (time.perf_counter() - t0))
init_valid = np.array([out["sgd (validation-tuned)"][i][1][0] for i in range(40)])
init_train = np.array([out["sgd (validation-tuned)"][i][0][0] for i in range(40)])
print("initial validation loss: median %.3f; label-noise variance %.4f; geometric mean of noise variance / initial validation loss: %.4f" % (
    float(np.median(init_valid)), NOISE_VARIANCE, math.exp(np.mean(np.log(NOISE_VARIANCE / init_valid)))))
for name, trajs in out.items():
    v30 = np.array([t[1][30] / t[1][0] for t in trajs])
    v150 = np.array([t[1][-1] / t[1][0] for t in trajs])
    vbest = np.array([t[1].min() / t[1][0] for t in trajs])
    best_step = np.array([int(t[1].argmin()) for t in trajs])
    tr30 = np.array([t[0][30] for t in trajs])
    tr150 = np.array([t[0][-1] for t in trajs])
    print(f"{name:26s} validation ratio at 30: {math.exp(np.log(v30).mean()):.4f}; at 150: {math.exp(np.log(v150).mean()):.4f};"
          f" best over steps: {math.exp(np.log(vbest).mean()):.4f} (median best step {int(np.median(best_step))});"
          f" problems with training loss below the noise variance at 30: {int((tr30 < NOISE_VARIANCE).sum())}/40, at 150: {int((tr150 < NOISE_VARIANCE).sum())}/40;"
          f" problems whose validation loss at 150 is above its value at 30: {int((v150 > v30).sum())}/40")
oracle = np.min(np.stack([[t[1].min() / t[1][0] for t in trajs] for trajs in out.values()]), axis=0)
sgd30 = np.array([t[1][30] / t[1][0] for t in out["sgd (validation-tuned)"]])
print("oracle (best rule and step per problem, chosen on validation itself): %.4f; tuned SGD at 30 steps: %.4f; headroom in log units: %.4f" % (
    math.exp(np.log(oracle).mean()), math.exp(np.log(sgd30).mean()), float(np.log(sgd30).mean() - np.log(oracle).mean())))
print("problems where the oracle is more than 5%% below tuned SGD at 30 steps: %d/40" % int((oracle < 0.95 * sgd30).sum()))
pickle.dump(out, open(os.path.join(SCRATCH, "headroom_run0.pkl"), "wb"))
