"""E9c: score a generation-0-like population sequentially and with a fork pool of 4 workers (machine is shared,
so the wall-clock ratio is a lower bound on what 4 free cores give). Also checks that results are identical."""
import copy
import multiprocessing
import os
import pickle
import time

from common import *
from update_rule_graph import build_seed_genomes, scale_learning_rate

config = make_config()
seed_all(0)
meta = eur.make_problems(8, random_seed=1000)
saved = pickle.load(open(os.path.join(SCRATCH, "tuned_run0.pkl"), "rb"))
seeds = build_seed_genomes(config.genome_config)
tuned = [scale_learning_rate(seed, saved["table"][name]["best_factor"]) for name, seed in seeds.items()]
population = []
for index in range(30):
    genome = copy.deepcopy(tuned[index % 10])
    genome.key = 100 + index
    if index >= 10:
        genome.mutate(config.genome_config)
    population.append(genome)


def work(genome):
    torch.set_num_threads(1)
    s = eur.score_rule(genome, config.genome_config, meta, 30)
    return genome.key, s.training_area_log_ratio, s.final_validation_log_ratio, s.valid


if __name__ == "__main__":
    print("cpu_count", os.cpu_count(), "load average", os.getloadavg())
    t = time.perf_counter()
    sequential = [work(g) for g in population]
    t_seq = time.perf_counter() - t
    with multiprocessing.get_context("fork").Pool(4) as pool:
        t = time.perf_counter()
        parallel = pool.map(work, population, chunksize=1)
        t_par = time.perf_counter() - t
    print(f"30 genomes: sequential {t_seq:.1f}s, fork pool of 4 {t_par:.1f}s, speed-up {t_seq/t_par:.2f}x; identical results: {sequential == parallel}")
    print("pickled size of one genome: %d bytes" % len(pickle.dumps(population[8])))
