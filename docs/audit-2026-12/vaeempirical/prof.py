import cProfile, pstats, sys
from harness import *
from harness import seed_fitness
seed_everything(0)
config = neat_config(); seeds = seed_genomes(config); fitness = seed_fitness(config, seeds)
names = ["sgd", "sign_sgd", "momentum"]
graphs = [bridge.genome_to_graph_data(seeds[n]) for n in names]
model, trainer = elg.build_vae(16, 1e-3)
trainer.add_data(graphs, [fitness[n] for n in names])
RECORDER.enabled = (len(sys.argv) > 1 and sys.argv[1] == "rec")
t = time.perf_counter()
pr = cProfile.Profile(); pr.enable()
trainer.train(epochs=20, batch_size=16, kl_weight=0.01, verbose=False)
pr.disable()
print("seconds per epoch", (time.perf_counter() - t) / 20, "recorder", RECORDER.enabled)
pstats.Stats(pr).sort_stats("cumulative").print_stats(22)
