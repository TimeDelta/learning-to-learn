"""Reviewer: same flow as crash_scan.py for one seed, with evaluate_optimizer wrapped to record the model's training and
validation loss before and after the 25 steps (the repository code itself is unchanged)."""
import logging, random, sys, warnings
REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
import numpy as np, torch, neat
torch.set_num_threads(1)
from genome import OptimizerGenome
from main import GUIDED_POPULATION_FIELDS, load_guided_population_overrides, override_initial_population
from population import GuidedPopulation
from relative_rank_stagnation import RelativeRankStagnation
from reproduction import GuidedReproduction
seed = int(sys.argv[1])
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
config = neat.Config(OptimizerGenome, GuidedReproduction, neat.DefaultSpeciesSet, RelativeRankStagnation, "neat-config")
overrides = load_guided_population_overrides("neat-config")
for key in GUIDED_POPULATION_FIELDS:
    value = overrides.get(key)
    if value is None:
        value = getattr(config.reproduction_config, key, None)
    if value is not None:
        setattr(config, key, value)
setattr(config, "test_mode", True); setattr(config, "trainer_max_batch_size", 256)
pop = GuidedPopulation(config)
override_initial_population(pop, config)
pop.generation = 0
pop.reporters.start_generation(0)
pop._reset_guided_offspring_stats()
pop._seed_decoder_replay_from_population()
pop._seed_latent_structure_from_population()
record = []
orig = pop.evaluate_optimizer
def losses(m):
    return (float(pop.task.evaluate_metrics(m, pop.task.train_data).detach().sum()),
            float(pop.task.evaluate_metrics(m, pop.task.valid_data).detach().sum()))
def wrapped(optimizer, model, steps=10):
    before = losses(model)
    out = orig(optimizer, model, steps=steps)
    record.append((before, losses(model)))
    return out
pop.evaluate_optimizer = wrapped
genomes = list(pop.population.items())
pop.eval_genomes(genomes, config, steps=pop._generation_eval_steps())
names = [g.optimizer_path.split("/")[-1].replace("_backprop.pt", "") for _, g in genomes]
init = record[0][0]
assert all(abs(b[0] - init[0]) < 1e-9 for b, _ in record)
tr_up = [n for n, (b, a) in zip(names, record) if not a[0] <= b[0]]
va_up = [n for n, (b, a) in zip(names, record) if not a[1] <= b[1]]
i = names.index("rmsprop_norm")
others_va = sorted(a[1] for n, (b, a) in zip(names, record) if n != "rmsprop_norm")
print("seed %d width %d: untouched model train %.4f valid %.4f | rmsprop_norm final train %.4g valid %.4g | other 25 final valid %.3f..%.3f" % (
    seed, pop.task.train_data.num_input_features, init[0], init[1], record[i][1][0], record[i][1][1], others_va[0], others_va[-1]))
print("   final training loss above initial: %d %s | final validation loss above initial: %d %s" % (len(tr_up), tr_up, len(va_up), va_up))
