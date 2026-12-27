"""Fork pool: are score_rule results identical to sequential evaluation (order kept by pool.map)?"""
import copy
import multiprocessing
import pickle
import time

from vc import *

seed_like_main(0)
config = new_config()
gc = config.genome_config
meta, _ = problems_like_main(0, 8, 1)
base = pickle.load(open(os.path.join(OUT, "base_run0.pkl"), "rb"))
seeds = urg.build_seed_genomes(gc)
tuned = [urg.scale_learning_rate(seeds[n], base["table"][n]["best_factor"]) for n in seeds]
pop = []
for i in range(16):
    g = copy.deepcopy(tuned[i % 10]); g.key = 500 + i
    if i >= 6:
        g.mutate(gc)
    pop.append(g)


def work(g):
    torch.set_num_threads(1)
    s = eur.score_rule(g, gc, meta, 30)
    return g.key, s.valid, s.per_problem_training_area_log_ratio, s.per_problem_final_validation_log_ratio


if __name__ == "__main__":
    t = time.perf_counter(); seq = [work(g) for g in pop]; ts = time.perf_counter() - t
    with multiprocessing.get_context("fork").Pool(4) as pool:
        t = time.perf_counter(); par = pool.map(work, pop, chunksize=1); tp = time.perf_counter() - t
    print("16 genomes: sequential %.1fs, fork pool(4) %.1fs (%.2fx; load average %s); results identical: %s" % (ts, tp, ts / tp, os.getloadavg(), seq == par))
