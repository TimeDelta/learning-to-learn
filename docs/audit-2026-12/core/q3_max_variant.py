"""The one structurally new returned rule (full config, 8 generations, seed 1): how much of its gain is the
sum->max change of the second-moment node and how much is its retuned coefficients?

Needs dynamics_full_g8_s1.pkl (q3_evolve_dynamics.py full 8 1).
Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_max_variant.py
"""
import copy, os, pickle, sys
import numpy as np
S = "/tmp/claude-0/s/053510900313/scratchpad/audit/core"
sys.path.insert(0, S)
from common import make_config
import evolve_update_rules as eur
import update_rule_graph as urg
config = make_config(); gc = config.genome_config
urg.build_seed_genomes(gc)
tuned = pickle.load(open(os.path.join(S, "tuned_pipeline8.pkl"), "rb"))
best = pickle.load(open(os.path.join(S, "dynamics_full_g8_s1.pkl"), "rb"))["best"]
max_nodes = [k for k, n in best.nodes.items() if n.aggregation == "max"]
print("nodes with max aggregation in the returned rule:", max_nodes, "| nodes whose activation differs from tuned adam:",
      [(k, n.activation) for k, n in best.nodes.items() if k in tuned["adam"].nodes and n.activation != tuned["adam"].nodes[k].activation])
reverted = copy.deepcopy(best)
for k in max_nodes:
    reverted.nodes[k].aggregation = "sum"
adam_max = copy.deepcopy(tuned["adam"])
for k in max_nodes:
    adam_max.nodes[k].aggregation = "max"
rules = {"tuned adam seed": tuned["adam"], "tuned adam seed with that node set to max": adam_max,
         "returned rule": best, "returned rule with that node set back to sum": reverted,
         "tuned adabelief seed": tuned["adabelief"]}
held_out = eur.make_problems(40, random_seed=2_000_000)
meta = eur.make_problems(8, random_seed=1_000)
for name, g in rules.items():
    m = eur.score_rule(g, gc, meta, 30)
    h = eur.score_rule(g, gc, held_out, 30)
    print(f"  {name:46s} meta-train area {np.exp(m.training_area_log_ratio):.4f} valid={m.valid} | held-out area {np.exp(h.training_area_log_ratio):.4f} validation {np.exp(h.final_validation_log_ratio):.4f}")
