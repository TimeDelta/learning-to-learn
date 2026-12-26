"""LogScaleConnectionGene.mutate as a random walk: where does a weight that starts at 1.0, 0.3 or -0.03 go?

Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_weight_walk.py
"""
import sys, random, math
sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core")
from common import make_config
import update_rule_graph as urg
config = make_config(); gc = config.genome_config
saved = gc.weight_mutate_rate, gc.enabled_mutate_rate
gc.weight_mutate_rate, gc.enabled_mutate_rate = 1.0, 0.0   # force a weight step on every call
random.seed(0)
def walk(start, steps, flips=True):
    gene = urg.LogScaleConnectionGene((-1, 0)); gene.weight = start; gene.enabled = True
    if not flips:
        urg.LogScaleConnectionGene.SIGN_FLIP_PROBABILITY = 0.0
    for _ in range(steps):
        gene.mutate(gc)
    urg.LogScaleConnectionGene.SIGN_FLIP_PROBABILITY = 0.02
    return gene.weight
for start in (1.0, 2.0, 0.3, 0.9):
    for steps in (1, 5, 20):
        ends = [walk(start, steps, flips=False) for _ in range(4000)]
        above = sum(e >= 1.0 for e in ends) / len(ends)
        band = sum(0.5 < e < 1.0 for e in ends) / len(ends)
        below = sum(e <= 0.5 for e in ends) / len(ends)
        print(f"  start {start:4.1f}, {steps:2d} weight mutations (sign flips off): P(w >= 1) = {above:.3f}   P(0.5 < w < 1) = {band:.3f}   P(w <= 0.5) = {below:.3f}")
crossed = 0
trials = 4000
for _ in range(trials):
    gene = urg.LogScaleConnectionGene((-1, 0)); gene.weight = 0.8; gene.enabled = True
    urg.LogScaleConnectionGene.SIGN_FLIP_PROBABILITY = 0.0
    for _ in range(50):
        gene.mutate(gc)
        if gene.weight >= 1.0:
            crossed += 1
            break
urg.LogScaleConnectionGene.SIGN_FLIP_PROBABILITY = 0.02
print(f"  start 0.8: reached w >= 1 within 50 weight mutations in {crossed}/{trials} walks (a symmetric log-scale walk would in most)")
ends = [walk(-0.03, 20) for _ in range(4000)]
print(f"  start -0.03 (a tuned learning-rate edge), 20 mutations with sign flips on: P(sign flipped at the end) = {sum(e > 0 for e in ends)/len(ends):.3f}")
gc.weight_mutate_rate, gc.enabled_mutate_rate = saved
