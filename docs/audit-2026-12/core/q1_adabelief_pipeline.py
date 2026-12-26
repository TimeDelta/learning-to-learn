"""Q1 follow-up: does the missing "+ eps" in the AdaBelief seed's second moment change the README baseline?

The README tables name AdaBelief as the fastest tuned seed in all three runs. The seed computes
    s_t = b2*s_{t-1} + (1-b2)*(g_t-m_t)^2            (update_rule_graph.py:512)
while Zhuang et al. 2020 (Algorithm 2) and the reference implementation compute
    s_t = b2*s_{t-1} + (1-b2)*(g_t-m_t)^2 + eps.
The paper's rule is expressible in the search space: give the second-moment node bias=eps.

Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
          /tmp/claude-0/s/053510900313/scratchpad/audit/core/q1_adabelief_pipeline.py [random_seed]
"""
import itertools
import sys
import time

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core")
from common import make_config

import numpy as np
import torch
from scipy.stats import wilcoxon

import update_rule_graph as urg
from evolve_update_rules import LEARNING_RATE_FACTORS, make_problems, score_rule, selection_value

random_seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
config = make_config()
genome_config = config.genome_config
seeds = urg.build_seed_genomes(genome_config)


def build_paper_adabelief(epsilon_inside: float, epsilon_outside: float = 1e-8, learning_rate: float = 0.001):
    builder = urg._RuleBuilder(genome_config, 900, itertools.count(10_000))
    beta1, beta2 = 0.9, 0.999
    first_moment = builder.node([("state_0", beta1), ("gradient", 1.0 - beta1)])
    deviation_squared = builder.node([("gradient", 1.0), (first_moment, -1.0)], activation="square")
    second_moment = builder.node([("state_1", beta2), (deviation_squared, 1.0 - beta2)], bias=epsilon_inside)
    builder.output("next_state_0", [(first_moment, 1.0)])
    builder.output("next_state_1", [(second_moment, 1.0)])
    first_moment_corrected = urg._bias_corrected(builder, first_moment, beta1)
    second_moment_corrected = urg._bias_corrected(builder, second_moment, beta2)
    root = builder.node([(second_moment_corrected, 1.0)], activation="sqrt")
    inverse_root = builder.node([(root, 1.0)], activation="reciprocal", bias=epsilon_outside)
    direction = builder.node([(first_moment_corrected, 1.0), (inverse_root, 1.0)], aggregation="product")
    builder.output("parameter_update", [], learning_rate_inputs=[(direction, -learning_rate)])
    return builder.finish()


rules = {
    "adabelief seed (no eps in s_t)": seeds["adabelief"],
    "adabelief paper (eps=1e-8 in s_t)": build_paper_adabelief(1e-8),
    "adabelief official default (eps=1e-16)": build_paper_adabelief(1e-16, 1e-16),
    "adam seed": seeds["adam"],
}

meta_train = make_problems(8, random_seed=1_000 + random_seed)
held_out = make_problems(40, random_seed=2_000_000 + random_seed)

start = time.perf_counter()
tuned = {}
print(f"random_seed={random_seed}; tuning by training_area on 8 meta-training problems, 30 steps")
for name, genome in rules.items():
    results = {}
    for factor in LEARNING_RATE_FACTORS:
        score = score_rule(urg.scale_learning_rate(genome, factor), genome_config, meta_train, 30)
        results[factor] = selection_value(score, "training_area")
    best_factor = min(results, key=results.get)
    tuned[name] = urg.scale_learning_rate(genome, best_factor)
    print(f"  {name:40s} best factor {best_factor:6g}  meta-train area log ratio {results[best_factor]:.4f}")
print(f"  ({time.perf_counter() - start:.1f}s)")

for steps in (30, 150):
    scores = {name: score_rule(genome, genome_config, held_out, steps) for name, genome in tuned.items()}
    print(f"\nheld-out, {steps} steps (40 problems): geometric-mean training area ratio / validation ratio")
    reference = np.array(scores["adabelief seed (no eps in s_t)"].per_problem_training_area_log_ratio)
    reference_validation = np.array(scores["adabelief seed (no eps in s_t)"].per_problem_final_validation_log_ratio)
    for name, score in scores.items():
        line = (
            f"  {name:40s} area={np.exp(score.training_area_log_ratio):.4f}"
            f" validation={np.exp(score.final_validation_log_ratio):.4f}"
        )
        if not name.startswith("adabelief seed"):
            area = np.array(score.per_problem_training_area_log_ratio)
            validation = np.array(score.per_problem_final_validation_log_ratio)
            p_area = wilcoxon(reference, area).pvalue if np.any(reference != area) else 1.0
            p_validation = (
                wilcoxon(reference_validation, validation).pvalue if np.any(reference_validation != validation) else 1.0
            )
            line += (
                f"   seed faster on {int((reference < area).sum())}/40 (p={p_area:.3g}),"
                f" seed lower validation on {int((reference_validation < validation).sum())}/40 (p={p_validation:.3g})"
            )
        print(line)
