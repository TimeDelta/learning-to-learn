"""Species formed from a generation-0 population at several compatibility thresholds.

Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_species.py
"""
import sys, copy, random, os, pickle, itertools
S = "/tmp/claude-0/s/053510900313/scratchpad/audit/core"
sys.path.insert(0, S)
from common import make_config
import neat
import update_rule_graph as urg
config = make_config(); gc = config.genome_config
urg.build_seed_genomes(gc)
tuned = pickle.load(open(os.path.join(S, "tuned_pipeline8.pkl"), "rb"))
seed_list = list(tuned.values()); names = list(tuned)
print("pairwise genome.distance between the ten TUNED seeds (threshold in neat-config-update-rules: 3.0):")
d = {(a, b): tuned[a].distance(tuned[b], gc) for a, b in itertools.combinations(names, 2)}
vals = sorted(d.values())
print(f"  min {vals[0]:.2f}  median {vals[len(vals)//2]:.2f}  max {vals[-1]:.2f}; pairs at or above 3.0: {sum(v >= 3.0 for v in vals)} of {len(vals)}:",
      [k for k, v in d.items() if v >= 3.0])
for threshold in (3.0, 2.5, 2.0, 1.5, 1.0):
    counts = []
    for rs in range(5):
        random.seed(rs)
        population = {}
        for index in range(config.pop_size):
            genome = copy.deepcopy(seed_list[index % len(seed_list)])
            genome.key = 1000 + index
            if index >= len(seed_list):
                genome.mutate(gc)
            population[genome.key] = genome
        config.species_set_config.compatibility_threshold = threshold
        species_set = neat.DefaultSpeciesSet(config.species_set_config, neat.reporting.ReporterSet())
        species_set.speciate(config, population, 0)
        counts.append(len(species_set.species))
    print(f"  compatibility_threshold {threshold}: species in 5 generation-0 populations: {counts}")
