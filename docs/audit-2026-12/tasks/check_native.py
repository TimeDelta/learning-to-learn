"""Why did the native-vs-graph check in q1_characterize.py report a 0.999 relative difference? Per-factor breakdown."""
import sys, warnings, importlib.util, math
sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/tasks")
warnings.simplefilter("ignore")
import numpy as np, torch
import evolve_update_rules as eur
import protolib as pl
from update_rule_graph import SEED_RULES, UpdateRuleOptimizer, scale_learning_rate

src = open("/tmp/claude-0/s/053510900313/scratchpad/audit/tasks/q1_characterize.py").read()
start = src.index("def batched_run"); end = src.index("config = pl.neat_config()")
namespace = {"pl": pl, "np": np, "torch": torch}
exec(src[start:end], namespace)
batched_run = namespace["batched_run"]

config = pl.neat_config(); seeds = pl.seed_genomes(config)
problems = eur.make_problems(3, 2_000_000)
for name in ("sgd", "adam"):
    for pi in (0, 1, 2):
        factors = [0.1, 0.3, 1.0, 3.0, 10.0]
        tr, va, dead = batched_run(problems[pi], name, [SEED_RULES[name][1] * f for f in factors], 30)
        for fi, f in enumerate(factors):
            c = pl.run_curve(UpdateRuleOptimizer(scale_learning_rate(seeds[name], f), config.genome_config), pl.flat_from_repo_problem(problems[pi]), 30)
            ok = ~np.isnan(c.val) & ~np.isnan(va[fi])
            rel = np.abs(c.val[ok] - va[fi][ok]) / c.val[ok]
            first_big = int(np.argmax(rel > 1e-3)) if (rel > 1e-3).any() else -1
            print("%-4s problem %d lr %-7.3g max rel diff of val curve %.2e (at step %d of 30; first step with >1e-3: %d) graph val[30]=%.4f native val[30]=%.4f val[0]=%.4f diverged graph/native: %s/%s"
                  % (name, pi, SEED_RULES[name][1]*f, rel.max(), int(rel.argmax()), first_big, c.val[30] if not np.isnan(c.val[30]) else float('nan'), va[fi][30], c.val[0], c.diverged, dead[fi] < 30))
