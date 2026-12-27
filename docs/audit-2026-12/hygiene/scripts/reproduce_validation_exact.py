"""Exact (unrounded) held-out final-validation ratios of the tuned seeds at 30 steps, random seed 0."""
import random, sys, time, warnings
warnings.simplefilter("ignore")
import numpy as np, torch, neat
torch.set_num_threads(1)
import evolve_update_rules as e
from update_rule_graph import UpdateRuleGenome

seed = int(sys.argv[1])
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
config = neat.Config(UpdateRuleGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation,
                     "neat-config-update-rules")
meta = e.make_problems(8, random_seed=1_000 + seed)
held = e.make_problems(40, random_seed=2_000_000 + seed)
t0 = time.perf_counter()
tuned, table = e.tune_seed_learning_rates(config.genome_config, meta, 30, "training_area")
res = e.compare_on_held_out(config.genome_config, dict(tuned), held, 30)
val = sorted(((v["geometric_mean_final_validation_ratio"], k) for k, v in res.items()))
for value, name in val[:4]:
    print(f"  {name:10s} geometric-mean final validation ratio = {value:.6f}")
print(f"elapsed {time.perf_counter()-t0:.0f}s")
