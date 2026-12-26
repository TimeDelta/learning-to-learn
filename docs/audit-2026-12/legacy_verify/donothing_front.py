"""Reviewer: generation-0 evaluation, one real GuidedReproduction.reproduce call, generation-1 evaluation.
The surrogate is not trained: guided children are stubbed as penalised 'inactive_optimizer' children, which is what
every guided child was in my full main.py runs (0 of 63 survived). NEAT/fallback children take the repository's real path.
usage: donothing_front.py SEED   (cwd: scratch dir with neat-config and computation_graphs/)"""
import logging, random, sys, warnings
REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
warnings.filterwarnings("ignore")
import numpy as np, torch
seed = int(sys.argv[1])
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
logging.disable(logging.CRITICAL)
import neat
from genome import OptimizerGenome
from main import GUIDED_POPULATION_FIELDS, load_guided_population_overrides, override_initial_population
from models import ManyLossMinimaModel
from pareto import nondominated_sort
from population import GuidedPopulation
from relative_rank_stagnation import RelativeRankStagnation
from reproduction import GuidedReproduction

config = neat.Config(OptimizerGenome, GuidedReproduction, neat.DefaultSpeciesSet, RelativeRankStagnation, "neat-config")
overrides = load_guided_population_overrides("neat-config")
for key in GUIDED_POPULATION_FIELDS:
    value = overrides.get(key)
    if value is None and hasattr(config, "reproduction_config"):
        value = getattr(config.reproduction_config, key, None)
    if value is not None:
        setattr(config, key, value)
setattr(config, "test_mode", True); setattr(config, "trainer_max_batch_size", 256)
pop = GuidedPopulation(config)
override_initial_population(pop, config)
pop.generation = 0
pop.reporters.start_generation(0)
pop._reset_guided_offspring_stats()
pop.eval_genomes(list(pop.population.items()), config, steps=pop._generation_eval_steps())
seeds_gen0 = {id(g): g.optimizer_path.split("/")[-1].replace("_backprop.pt", "") for g in pop.population.values()}

def stub(members, repro_config, quota):
    kids = []
    for i in range(quota):
        kid = config.genome_type(i)                       # population.py builds guided children with key=i
        pop._assign_penalty(kid, reason="inactive_optimizer", skip_evaluation=True)
        kids.append(kid)
    return kids
pop.reproduction.guide_fn = stub
new_population = pop.reproduction.reproduce(config, pop.species, config.pop_size, 0, pop.task)
pop.population = new_population
pop.species.speciate(config, pop.population, 0)
pop.generation = 1
pop.reporters.start_generation(1)
pop.eval_genomes(list(pop.population.items()), config, steps=pop._generation_eval_steps())

def param_delta(genome):
    """Largest parameter change after one call of the genome's optimizer on a fresh model."""
    model = ManyLossMinimaModel(pop.task.train_data.num_input_features)
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    metrics = pop.task.evaluate_metrics(model, pop.task.train_data)
    named = list(model.named_parameters())
    out = genome.optimizer(metrics, torch.zeros_like(metrics), named)
    keys = sorted(out.keys())
    state = pop._normalize_state_dict(out, named)
    return max(float((state[k] - before[k]).abs().max()) for k in before), keys

mse_key = [m for m in pop.metric_keys if m.name == "MSE"][0]
rows = []
for gid, g in pop.population.items():
    if getattr(g, "skip_evaluation", False) or getattr(g, "invalid_graph", False):
        kind = "invalid"
    elif id(g) in seeds_gen0:
        kind = "seed:" + seeds_gen0[id(g)]
    else:
        kind = "child"
    rows.append((gid, kind, g))
valid = [(gid, kind, g) for gid, kind, g in rows if kind != "invalid"]
fronts = nondominated_sort({gid: {m: g.fitnesses[m] for m in pop.metric_keys} for gid, kind, g in valid})
front_of = {gid: i for i, front in enumerate(fronts, start=1) for gid in front}
children = [(gid, g) for gid, kind, g in valid if kind == "child"]
seed_rows = [(gid, kind, g) for gid, kind, g in valid if kind.startswith("seed:")]
print("seed %d: generation 1 has %d genomes: %d seeds, %d NEAT/fallback children, %d penalised guided stubs; fronts %s" % (
    seed, len(rows), len(seed_rows), len(children), len(rows) - len(valid), [len(f) for f in fronts]))
deltas = [param_delta(g) for gid, g in children]
aucs = sorted({round(float(next(v for m, v in g.fitnesses.items() if m.name.startswith("Area")) ), 6) for gid, g in children})
mses = sorted({round(float(g.fitnesses[mse_key]), 6) for gid, g in children})
print("   children: max parameter change after one optimizer call = %.3g; returned keys %s; distinct AUC values %s; distinct MSE values %s" % (
    max(d for d, _ in deltas) if deltas else float("nan"), sorted({tuple(k) for _, k in deltas}), aucs, mses))
in_first = [gid for gid, g in children if front_of[gid] == 1]
ranked = sorted(valid, key=lambda r: -r[2].fitness)
print("   children in the first front: %d of %d; fitness rank of the best child: %d of %d valid; top 5 by fitness: %s" % (
    len(in_first), len(children), 1 + [r[1] for r in ranked].index("child") if children else -1, len(valid),
    [(r[1], round(r[2].fitness, 3), front_of[r[0]]) for r in ranked[:5]]))
if children:
    child_mse = float(children[0][1].fitnesses[mse_key])
    child_auc = float(next(v for m, v in children[0][1].fitnesses.items() if m.name.startswith("Area")))
    worse_mse = [kind[5:] for gid, kind, g in seed_rows if float(g.fitnesses[mse_key]) > child_mse]
    worse_auc = [kind[5:] for gid, kind, g in seed_rows if float(next(v for m, v in g.fitnesses.items() if m.name.startswith("Area"))) > child_auc]
    print("   surviving seeds with validation MSE above the untouched model's (%.4f): %d of %d %s; with training-loss AUC above it (%.3f): %d of %d %s" % (
        child_mse, len(worse_mse), len(seed_rows), worse_mse, child_auc, len(worse_auc), len(seed_rows), worse_auc))
    below = [(kind[5:], round(g.fitness, 3)) for gid, kind, g in seed_rows if g.fitness < max(c.fitness for _, c in children)]
    print("   seeds ranked below the best do-nothing child: %s" % below)
