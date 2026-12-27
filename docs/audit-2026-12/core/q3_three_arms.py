"""Three arms of q3_evolve_dynamics.py at 5 generations (300 rule evaluations), evolution seeds 0..2, scored on
the 40 held-out problems of README run 0: repository config, weights-only copy, proposed operators
(proposed_operators.py). Paired two-sided Wilcoxon tests are against the repository-config rule of the same seed.

Needs dynamics_{full,weights_only,proposed}_g5_s{0,1,2}.pkl.
Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_three_arms.py
"""
import os, pickle, sys
import numpy as np
S = "/tmp/claude-0/s/053510900313/scratchpad/audit/core"
sys.path.insert(0, S)
from common import make_config
from liveness import skeleton
from scipy.stats import wilcoxon
import torch
import evolve_update_rules as eur
import update_rule_graph as urg
torch.set_num_threads(1)
config = make_config(); gc = config.genome_config
urg.build_seed_genomes(gc)
tuned = pickle.load(open(os.path.join(S, "tuned_pipeline8.pkl"), "rb"))
seed_skeletons = {skeleton(genome): name for name, genome in tuned.items()}
held_out = eur.make_problems(40, random_seed=2_000_000)
load = lambda name: pickle.load(open(os.path.join(S, name), "rb"))["best"]
arms = ("full", "weights_only", "proposed")
for steps in (30, 150):
    base = eur.score_rule(tuned["adabelief"], gc, held_out, steps)
    base_area = np.array(base.per_problem_training_area_log_ratio)
    print(f"held-out, {steps} steps, 40 problems; grid-tuned AdaBelief seed: area={np.exp(base.training_area_log_ratio):.4f}"
          f" validation={np.exp(base.final_validation_log_ratio):.4f}")
    mean_log = {arm: [] for arm in arms}
    for seed in (0, 1, 2):
        scores = {arm: eur.score_rule(load(f"dynamics_{arm}_g5_s{seed}.pkl"), gc, held_out, steps) for arm in arms}
        full_area = np.array(scores["full"].per_problem_training_area_log_ratio)
        for arm in arms:
            genome = load(f"dynamics_{arm}_g5_s{seed}.pkl")
            area = np.array(scores[arm].per_problem_training_area_log_ratio)
            mean_log[arm].append(scores[arm].training_area_log_ratio)
            line = (f"  seed {seed} {arm:13s} area={np.exp(scores[arm].training_area_log_ratio):.4f}"
                    f" validation={np.exp(scores[arm].final_validation_log_ratio):.4f}"
                    f" | faster than AdaBelief on {int((area < base_area).sum()):2d}/40 (p={wilcoxon(area, base_area).pvalue:.2g})")
            if arm != "full":
                line += f" | faster than the repository-config rule on {int((area < full_area).sum()):2d}/40 (p={wilcoxon(area, full_area).pvalue:.2g})"
            line += f" | live structure: {seed_skeletons.get(skeleton(genome), 'new')}, complexity {urg.rule_complexity(genome)}"
            print(line)
    for arm in arms:
        print(f"  geometric mean over the three seeds, {arm:13s}: area={np.exp(np.mean(mean_log[arm])):.4f}"
              f"   log-gain over AdaBelief {base.training_area_log_ratio - np.mean(mean_log[arm]):+.4f}")
