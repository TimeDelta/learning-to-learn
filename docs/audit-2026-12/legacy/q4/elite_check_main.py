"""Seeded main.py run that checks, after every reproduction step, whether the species elites survived.

usage: python elite_check_main.py SEED [main.py arguments...]

Like q6/fast_main.py the surrogate trainer is limited to 1 epoch (and teacher forcing to 1 epoch) so that the run
fits the time cap; reproduction itself is untouched, it is only observed.
"""
import random
import runpy
import sys

import numpy as np
import torch

REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
seed = int(sys.argv[1])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(1)

import population  # noqa: E402
import reproduction  # noqa: E402

GP = population.GuidedPopulation
GR = reproduction.GuidedReproduction
_orig_reduce = GP._apply_test_epoch_reduction
_orig_tf = GP._teacher_force_schedule
_orig_impl = GR._reproduce_impl


def _one_epoch(self, schedule):
    scaled = dict(_orig_reduce(self, schedule))
    scaled.update(epochs=1, warmup_epochs=1, baseline_window=1)
    return scaled


def _tf_one(self):
    epochs, weight = _orig_tf(self)
    return min(1, epochs), weight


def _name(genome):
    path = getattr(genome, "optimizer_path", None)
    if not path:
        return "child(no path)"
    return path.split("/")[-1].replace("_backprop.pt", "")


def _impl(self, config, species, pop_size, generation, task, timing=None):
    before = {sid: dict(s.members) for sid, s in species.species.items()}
    new_population = _orig_impl(self, config, species, pop_size, generation, task, timing)
    elitism = self.reproduction_config.elitism
    expected, lost = 0, []
    best_overall = None
    for sid in species.species:  # species that were not removed as stagnant
        members = sorted(before[sid].items(), key=lambda item: item[1].fitness, reverse=True)
        for rank, (gid, genome) in enumerate(members[:elitism]):
            expected += 1
            if best_overall is None or genome.fitness > best_overall[1].fitness:
                best_overall = (gid, genome)
            if new_population.get(gid) is not genome:
                occupant = new_population.get(gid)
                lost.append((sid, rank + 1, gid, _name(genome), round(genome.fitness, 3),
                             "absent" if occupant is None else _name(occupant)))
    best_gid, best_genome = best_overall
    print(f"[elite-check] generation {generation}: pop_size requested={pop_size} returned={len(new_population)}; "
          f"elites expected={expected} (elitism={elitism} per species) lost={len(lost)}; "
          f"best genome {_name(best_genome)} (key {best_gid}, fitness {best_genome.fitness:.3f}) "
          f"{'SURVIVED' if new_population.get(best_gid) is best_genome else 'LOST'}", flush=True)
    for sid, rank, gid, name, fitness, occupant in lost:
        print(f"[elite-check]    species {sid} rank {rank} key {gid} {name} fitness {fitness} -> key now holds: {occupant}",
              flush=True)
    return new_population


GP._apply_test_epoch_reduction = _one_epoch
GP._teacher_force_schedule = _tf_one
GR._reproduce_impl = _impl

sys.argv = [REPO + "/main.py"] + sys.argv[2:]
runpy.run_path(REPO + "/main.py", run_name="__main__")
