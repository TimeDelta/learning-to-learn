"""Reviewer: for RNG seeds 0..N-1 build the legacy population as main.py does and run the generation-0 evaluation.
Records the task's input width and whether the evaluation raised."""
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
A, B = int(sys.argv[1]), int(sys.argv[2])
rows = []
for seed in range(A, B):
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
    width = pop.task.train_data.num_input_features
    err = ""
    try:
        pop.eval_genomes(list(pop.population.items()), config, steps=pop._generation_eval_steps())
    except Exception as exc:  # noqa: BLE001
        err = str(exc).strip().splitlines()[-1][:90]
    mse = {}
    if not err:
        for g in pop.population.values():
            fits = {m.name: v for m, v in g.fitnesses.items()}
            mse[g.optimizer_path.split("/")[-1].replace("_backprop.pt", "")] = (fits["MSE"], fits["Area Under Task Metrics"])
    rows.append((seed, width, err, mse))
    others = sorted(v[0] for k, v in mse.items() if k != "rmsprop_norm")
    print("seed %2d input_width=%2d crashed=%-5s %s" % (seed, width, bool(err), err if err else
          "rmsprop_norm MSE=%.3f AUC=%.1f | other 25: MSE %.3f..%.3f AUC %.1f..%.1f" % (
              mse["rmsprop_norm"][0], mse["rmsprop_norm"][1], others[0], others[-1],
              min(v[1] for k, v in mse.items() if k != "rmsprop_norm"), max(v[1] for k, v in mse.items() if k != "rmsprop_norm"))), flush=True)
