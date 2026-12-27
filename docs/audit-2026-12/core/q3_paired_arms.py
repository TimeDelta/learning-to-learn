"""Paired comparison of the two arms of q3_evolve_dynamics.py (repository config vs weights-only copy) on the
40 held-out problems of README run 0, for every evolution seed and budget that was run with both arms.

Needs the dynamics_*.pkl files written by q3_evolve_dynamics.py.
Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_paired_arms.py
"""
import os, pickle, sys
import numpy as np
S = "/tmp/claude-0/s/053510900313/scratchpad/audit/core"
sys.path.insert(0, S)
from common import make_config
from scipy.stats import wilcoxon
import torch
import evolve_update_rules as eur
import update_rule_graph as urg
torch.set_num_threads(1)
config = make_config(); gc = config.genome_config
urg.build_seed_genomes(gc)
tuned = pickle.load(open(os.path.join(S, "tuned_pipeline8.pkl"), "rb"))
held_out = eur.make_problems(40, random_seed=2_000_000)
pairs = [("5 generations, seed 0", "dynamics_full_g5_s0.pkl", "dynamics_weights_only_g5_s0.pkl"),
         ("5 generations, seed 1", "dynamics_full_g5_s1.pkl", "dynamics_weights_only_g5_s1.pkl"),
         ("5 generations, seed 2", "dynamics_full_g5_s2.pkl", "dynamics_weights_only_g5_s2.pkl"),
         ("8 generations, seed 0 (weights-only: the 10-generation run, best unchanged since generation 6)",
          "dynamics_full_g8_s0.pkl", "dynamics_weights_only_g10_s0.pkl"),
         ("8 generations, seed 1", "dynamics_full_g8_s1.pkl", "dynamics_weights_only_g8_s1.pkl")]
load = lambda name: pickle.load(open(os.path.join(S, name), "rb"))["best"]
for steps in (30, 150):
    base = eur.score_rule(tuned["adabelief"], gc, held_out, steps)
    print(f"held-out, {steps} steps, 40 problems; grid-tuned AdaBelief seed: area={np.exp(base.training_area_log_ratio):.4f}"
          f" validation={np.exp(base.final_validation_log_ratio):.4f}")
    for label, full_path, control_path in pairs:
        full = eur.score_rule(load(full_path), gc, held_out, steps)
        control = eur.score_rule(load(control_path), gc, held_out, steps)
        a = np.array(full.per_problem_training_area_log_ratio)
        b = np.array(control.per_problem_training_area_log_ratio)
        p = wilcoxon(a, b).pvalue
        print(f"  {label}\n      full config: area={np.exp(full.training_area_log_ratio):.4f} validation={np.exp(full.final_validation_log_ratio):.4f}"
              f" | weights-only: area={np.exp(control.training_area_log_ratio):.4f} validation={np.exp(control.final_validation_log_ratio):.4f}"
              f" | weights-only faster on {int((b < a).sum())}/40 (two-sided Wilcoxon p={p:.3g})")
