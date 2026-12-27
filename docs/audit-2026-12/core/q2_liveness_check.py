"""Is it safe to restrict the interpreter, rule_complexity and the novelty signature to the LIVE part of a rule
(liveness.live_nodes_and_edges: what can reach parameter_update, following state_k back to next_state_k)?
Disable every edge outside the live part and compare the parameter trajectory with the unpruned genome.

Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q2_liveness_check.py
"""
import copy, random, sys
import torch
S = "/tmp/claude-0/s/053510900313/scratchpad/audit/core"
sys.path.insert(0, S)
from common import make_config, run_rule
from liveness import live_complexity, live_nodes_and_edges
import update_rule_graph as urg
torch.set_num_threads(1)
config = make_config(); gc = config.genome_config
seeds = urg.build_seed_genomes(gc)
torch.manual_seed(0)
init = [torch.randn(3, 2), torch.randn(4)]
random.seed(0)
total = different = with_dead = errors = 0
excess = []
for name, seed in seeds.items():
    for _ in range(100):
        child = copy.deepcopy(seed)
        for _ in range(random.randint(1, 4)):
            child.mutate(gc)
        _, live_edges, _ = live_nodes_and_edges(child)
        pruned = copy.deepcopy(child)
        for key, connection in pruned.connections.items():
            if connection.enabled and key not in live_edges:
                connection.enabled = False
        try:
            a = run_rule(child, gc, init, 8)
            b = run_rule(pruned, gc, init, 8)
        except ValueError:
            errors += 1
            continue
        total += 1
        same = all(torch.equal(torch.nan_to_num(x, nan=1e30, posinf=1e31, neginf=-1e31),
                               torch.nan_to_num(y, nan=1e30, posinf=1e31, neginf=-1e31)) for x, y in zip(a, b))
        different += not same
        gap = urg.rule_complexity(child) - live_complexity(child)
        with_dead += gap > 0
        if gap > 0:
            excess.append(gap)
print(f"{total} children after 1 to 4 mutate() calls (cycles skipped: {errors}):")
print(f"  parameter trajectory changed by disabling every non-live edge: {different}")
print(f"  children whose rule_complexity counts machinery that cannot reach parameter_update: {with_dead}"
      f" ({with_dead / total:.0%}); mean excess {sum(excess) / max(1, len(excess)):.1f}, max {max(excess, default=0)}")
