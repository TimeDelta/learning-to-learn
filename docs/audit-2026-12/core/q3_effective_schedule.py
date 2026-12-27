"""What did the returned rules change? Feed each rule the gradients of one common trajectory (the grid-tuned
AdaBelief seed's own run) and print mean|update| relative to the AdaBelief seed's, by step.
A constant ratio is a retuned learning rate; a ratio growing with the step is a step-size schedule.

Needs the dynamics_*.pkl files written by q3_evolve_dynamics.py.
Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_effective_schedule.py
"""
import itertools, os, pickle, sys
import numpy as np
import torch
S = "/tmp/claude-0/s/053510900313/scratchpad/audit/core"
sys.path.insert(0, S)
from common import make_config
import evolve_update_rules as eur
import update_rule_graph as urg
torch.set_num_threads(1)
config = make_config(); gc = config.genome_config
urg.build_seed_genomes(gc)
tuned = pickle.load(open(os.path.join(S, "tuned_pipeline8.pkl"), "rb"))
load = lambda name: pickle.load(open(os.path.join(S, name), "rb"))["best"]

def scheduled(centered, key):
    b = urg._RuleBuilder(gc, key, itertools.count(20_000 * key))
    direction = urg._adam_direction(b, 0.9, 0.999, 1e-8, centered=centered)
    schedule = b.node([("step", 1.0)], activation="sqrt")
    scaled = b.node([(direction, 1.0), (schedule, 1.0)], aggregation="product")
    b.output("parameter_update", [], learning_rate_inputs=[(scaled, -0.001 * 30)])
    return b.finish()

rules = {
    "tuned adam seed": tuned["adam"],
    "hand-written adabelief * sqrt(step), factor 30": scheduled(True, 2),
    "weights-only, 10 gen, seed 0": load("dynamics_weights_only_g10_s0.pkl"),
    "weights-only, 8 gen, seed 1": load("dynamics_weights_only_g8_s1.pkl"),
    "weights-only, 5 gen, seed 2": load("dynamics_weights_only_g5_s2.pkl"),
    "full config, 8 gen, seed 0": load("dynamics_full_g8_s0.pkl"),
    "full config, 8 gen, seed 1 (max node)": load("dynamics_full_g8_s1.pkl"),
    "full config, 5 gen, seed 2 (tanh node)": load("dynamics_full_g5_s2.pkl"),
}
STEPS = 30
problems = eur.make_problems(40, random_seed=2_000_000)[:10]
ratios = {name: np.zeros(STEPS) for name in rules}
for problem in problems:
    reference = urg.UpdateRuleOptimizer(tuned["adabelief"], gc)
    others = {name: urg.UpdateRuleOptimizer(genome, gc) for name, genome in rules.items()}
    parameters = {name: value.clone().requires_grad_(True) for name, value in problem.initial_parameters.items()}
    previous_loss = torch.zeros(())
    for step in range(STEPS):
        loss = eur._mean_squared_error(problem, parameters, problem.train_inputs, problem.train_targets)
        names = list(parameters)
        gradients = torch.autograd.grad(loss, [parameters[name] for name in names], allow_unused=True)
        named = [(name, parameters[name].detach()) for name in names]
        new_values = reference.step(loss.detach(), previous_loss, named, gradients)
        size = lambda values: float(sum((values[name] - parameters[name].detach()).abs().sum() for name in names))
        reference_size = size(new_values)
        for rule_name, optimizer in others.items():
            ratios[rule_name][step] += size(optimizer.step(loss.detach(), previous_loss, named, gradients)) / reference_size
        parameters = {name: new_values[name].detach().requires_grad_(True) for name in names}
        previous_loss = loss.detach()
shown = (1, 2, 3, 5, 10, 15, 20, 30)
print("sum|update| of the rule / sum|update| of the grid-tuned AdaBelief seed, same gradients, mean over 10 held-out problems")
print(f"  {'step':48s}" + "".join(f"{s:>7d}" for s in shown) + "   log-log slope over steps 2..30")
for name, total in ratios.items():
    mean = total / len(problems)
    slope = np.polyfit(np.log(np.arange(2, STEPS + 1)), np.log(mean[1:]), 1)[0]
    print(f"  {name:48s}" + "".join(f"{mean[s - 1]:7.2f}" for s in shown) + f"   {slope:5.2f}")
