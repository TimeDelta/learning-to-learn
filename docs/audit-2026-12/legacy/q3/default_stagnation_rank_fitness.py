"""neat.DefaultStagnation fed with the rank-based fitness of evolve_update_rules.assign_pareto_fitness.

Four species; species 'D' holds the 4th-best rule in every generation. Its absolute meta-training score improves
by 5% per generation, but so do the others, so its Pareto-rank fitness is the same number every generation.
"""
import inspect
import sys
from types import SimpleNamespace

import neat
from neat.stagnation import DefaultStagnation

print(inspect.getsource(DefaultStagnation.update)[:1500])
config = SimpleNamespace(species_fitness_func="max", max_stagnation=20, species_elitism=3)
stagnation = DefaultStagnation(config, neat.reporting.ReporterSet())
names = ["A", "B", "C", "D"]
species = {}
for name in names:
    member = SimpleNamespace(fitness=None)
    species[name] = SimpleNamespace(key=name, members={name: member}, fitness=None, fitness_history=[],
                                    last_improved=0, created=0, get_fitnesses=lambda m=member: [m.fitness])
species_set = SimpleNamespace(species=species)
absolute = {"A": 1.00, "B": 1.10, "C": 1.20, "D": 1.30}  # lower is better, e.g. training area log-ratio
for generation in range(0, 23):
    order = sorted(absolute, key=absolute.get)
    for rank, name in enumerate(order):
        tie_break = 1.0 - rank / len(order)
        species[name].members[name].fitness = -0.0 + 0.99 * tie_break  # every species has a rule in the first front
    result = stagnation.update(species_set, generation)
    flagged = [sid for sid, _, stagnant in result if stagnant]
    if generation in (0, 1, 19, 20, 21, 22) or flagged:
        print("generation %2d absolute score of D %.3f, rank fitness of D %.4f -> stagnant: %s" % (
            generation, absolute["D"], species["D"].members["D"].fitness, flagged))
    absolute = {name: value * 0.95 for name, value in absolute.items()}
