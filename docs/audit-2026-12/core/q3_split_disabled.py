"""mutate_add_node applied twice: the second call can split the edge the first call disabled, which adds a
second enabled path and changes what the rule computes.

Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_split_disabled.py
"""
import sys, copy, random
sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core")
from common import make_config, run_rule
import torch
import update_rule_graph as urg
config = make_config(); gc = config.genome_config
seeds = urg.build_seed_genomes(gc)
torch.manual_seed(0)
init = [torch.randn(3, 2), torch.randn(4)]
random.seed(0)
tot = tot_dis = tot_changed = tot_changed_not_dis = 0
for name, g in seeds.items():
    base = run_rule(g, gc, init, 5)
    n = split_disabled = changed = changed_without = 0
    for _ in range(200):
        c = copy.deepcopy(g)
        c.mutate_add_node(gc)
        disabled_before = {k for k, cg in c.connections.items() if not cg.enabled}
        nodes_before = set(c.nodes)
        c.mutate_add_node(gc)
        new_node = (set(c.nodes) - nodes_before).pop()
        src = [k[0] for k in c.connections if k[1] == new_node][0]
        dst = [k[1] for k in c.connections if k[0] == new_node][0]
        was_disabled = (src, dst) in disabled_before
        out = run_rule(c, gc, init, 5)
        same = all(torch.equal(a, b) for a, b in zip(base, out))
        n += 1; split_disabled += was_disabled; changed += (not same); changed_without += (not same and not was_disabled)
    tot += n; tot_dis += split_disabled; tot_changed += changed; tot_changed_not_dis += changed_without
    print("  %-10s connections=%2d  two add_node mutations: %d children; second split the disabled edge in %d; update changed in %d (of which without a disabled split: %d)" % (name, len(g.connections), n, split_disabled, changed, changed_without))
print("  total: %d children, disabled edge split in %d, update changed in %d, changed without a disabled split %d" % (tot, tot_dis, tot_changed, tot_changed_not_dis))
c = copy.deepcopy(seeds["sgd"]); random.seed(1)
c.mutate_add_node(gc)
key = next(k for k, cg in c.connections.items() if not cg.enabled)
c.connections[key].enabled = True   # what the enabled-flip mutation does to the edge add_node left disabled
print("  sgd after add_node, then the disabled original edge re-enabled:", urg.describe_update_rule(c).replace("\n", " ; "))
