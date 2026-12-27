"""E5/E6: instrumented call of evolve_update_rules.evolve.

    python e5_control.py RUN MODE GENERATIONS [META_TASKS] [STEPS] [TAG]

MODE = full (repository config) or constants (structural mutation probabilities set to 0).
Follows main() up to evolve() so that with MODE=full the run is a prefix of the CLI run with the same seed.
Records, per generation, the species table (members' fitness, invalid counts) and every score_rule call
(genome key and a functional signature), then scores the returned rule on the held-out problems."""
import json
import math
import pickle
import sys
import time

from common import *
from scipy.stats import wilcoxon
from update_rule_graph import (
    build_seed_genomes,
    describe_update_rule,
    required_node_keys,
    rule_complexity,
    scale_learning_rate,
)

run = int(sys.argv[1])
mode = sys.argv[2]
generations = int(sys.argv[3])
meta_tasks = int(sys.argv[4]) if len(sys.argv) > 4 else 8
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 30
tag = sys.argv[6] if len(sys.argv) > 6 else f"{mode}_run{run}_g{generations}"
config_file = {"full": os.path.join(REPO, "neat-config-update-rules"),
               "constants": os.path.join(SCRATCH, "neat-config-constants-only")}.get(mode, mode)
config = make_config(config_file)
seed_all(run)
meta = eur.make_problems(meta_tasks, random_seed=1000 + run)


def functional_signature(genome):
    required = required_node_keys(genome)
    nodes = tuple(sorted((k, genome.nodes[k].activation, genome.nodes[k].aggregation, genome.nodes[k].bias,
                          genome.nodes[k].response) for k in required))
    edges = tuple(sorted((k, c.weight) for k, c in genome.connections.items() if c.enabled and k[1] in required
                         and (k[0] in required or k[0] < 0)))
    return nodes, edges


calls = []  # (phase, genome key, signature hash, seconds)
phase = {"name": "tuning"}
original_score_rule = eur.score_rule


def recording_score_rule(genome, genome_config, problems, n_steps):
    t = time.perf_counter()
    result = original_score_rule(genome, genome_config, problems, n_steps)
    calls.append((phase["name"], genome.key, hash(functional_signature(genome)), time.perf_counter() - t, result.valid,
                  result.training_area_log_ratio))
    return result


eur.score_rule = recording_score_rule

generation_log = []


class SpeciesRecorder(neat.reporting.BaseReporter):
    def __init__(self):
        self.stagnant = []
        self.generation = None
        self.families = []
        self.sizes = []

    def start_generation(self, generation):
        self.generation = generation

    def post_evaluate(self, config, population, species, best_genome):
        families = {}
        for key, genome in population.items():
            overlap = {name: len(hidden & set(genome.nodes)) for name, hidden in SEED_HIDDEN.items() if hidden}
            best_family = max(overlap, key=overlap.get)
            families[key] = best_family if overlap[best_family] > 0 else "no_seed_node"
        self.families.append(families)
        self.sizes.append({key: (len(genome.nodes), len(genome.connections)) for key, genome in population.items()})
        table = {}
        for sid, s in species.species.items():
            table[sid] = dict(
                fitness=[m.fitness for m in s.members.values()],
                keys=list(s.members.keys()),
                last_improved=s.last_improved,
                created=s.created,
                history_max=max(s.fitness_history) if s.fitness_history else None,
            )
        generation_log.append(dict(generation=self.generation, species=table))

    def species_stagnant(self, sid, species):
        self.stagnant.append(dict(generation=self.generation, species=sid, size=len(species.members),
                                  fitness_history=list(species.fitness_history)))


species_recorder = SpeciesRecorder()
original_population = neat.Population


class InstrumentedPopulation(original_population):
    def __init__(self, cfg, initial_state=None):
        super().__init__(cfg, initial_state)
        self.add_reporter(species_recorder)


eur.neat.Population = InstrumentedPopulation

t0 = time.perf_counter()
if meta_tasks == 8 and steps == 30 and os.path.exists(os.path.join(SCRATCH, f"tuned_run{run}.pkl")):
    saved = pickle.load(open(os.path.join(SCRATCH, f"tuned_run{run}.pkl"), "rb"))
    seeds = build_seed_genomes(config.genome_config)
    tuned = {}
    for name, seed in seeds.items():
        g = scale_learning_rate(seed, saved["table"][name]["best_factor"])
        g.seed_name = name
        tuned[name] = g
    tuned_meta = {name: saved["table"][name]["selection_value_by_factor"][str(saved["table"][name]["best_factor"])] for name in seeds}
else:
    tuned, table = eur.tune_seed_learning_rates(config.genome_config, meta, steps, "training_area")
    tuned_meta = {name: table[name]["selection_value_by_factor"][str(table[name]["best_factor"])] for name in tuned}
t_tune = time.perf_counter() - t0
SEED_HIDDEN = {name: {k for k in g.nodes if k > 3} for name, g in tuned.items()}
phase["name"] = "evolve"
t0 = time.perf_counter()
best_genome, best_score, history = eur.evolve(config, tuned, meta, steps, generations, "training_area")
t_evolve = time.perf_counter() - t0
phase["name"] = "after"
seed_signatures = {eur.structure_signature(seed) for seed in tuned.values()}
print(f"[{tag}] tune {t_tune:.1f}s evolve {t_evolve:.1f}s")
print("best tuned seed on meta-training:", min(tuned_meta, key=tuned_meta.get), f"{min(tuned_meta.values()):+.4f}")
for h in history:
    print("  gen %2d valid %2d/%2d new_structures %2d best_area %+.4f best_final %+.4f complexity %s" % (
        h["generation"], h["valid"], h["population"], h["structurally_new"], h["best_selection_value"],
        h["best_final_validation_log_ratio"], h["best_complexity"]))
print("evolved rule (structurally new: %s, complexity %d), meta-training area %+.4f:" % (
    eur.structure_signature(best_genome) not in seed_signatures, rule_complexity(best_genome), best_score.training_area_log_ratio))
print(describe_update_rule(best_genome))

evolve_calls = [c for c in calls if c[0] == "evolve"]
seen_keys, seen_sigs = set(), set()
repeat_key = repeat_sig = 0
time_repeat_sig = 0.0
for _, key, sig, seconds, valid, area in evolve_calls:
    if key in seen_keys:
        repeat_key += 1
    if sig in seen_sigs:
        repeat_sig += 1
        time_repeat_sig += seconds
    seen_keys.add(key)
    seen_sigs.add(sig)
total_time = sum(c[3] for c in evolve_calls)
print(f"score_rule calls in evolve: {len(evolve_calls)}; same genome key as an earlier call (carried-over elites): {repeat_key}"
      f" ({repeat_key/len(evolve_calls):.1%}); same functional signature as an earlier call: {repeat_sig} ({repeat_sig/len(evolve_calls):.1%}),"
      f" time in those {time_repeat_sig:.1f}s of {total_time:.1f}s ({time_repeat_sig/total_time:.1%}); evolve wall {t_evolve:.1f}s")
invalid_time = sum(c[3] for c in evolve_calls if not c[4])
print(f"invalid rules: {sum(1 for c in evolve_calls if not c[4])} calls, {invalid_time:.1f}s")
with open(os.path.join(SCRATCH, f"control_{tag}.pkl"), "wb") as h:
    pickle.dump(dict(best_genome=best_genome, best_score=best_score, history=history, generation_log=generation_log,
                     stagnant=species_recorder.stagnant, calls=calls, tuned_meta=tuned_meta,
                     families=species_recorder.families, sizes=species_recorder.sizes), h)

if meta_tasks == 8 and steps == 30:
    held = eur.make_problems(40, random_seed=2_000_000 + run)
    saved = pickle.load(open(os.path.join(SCRATCH, f"tuned_run{run}.pkl"), "rb"))
    held30 = saved["held30"]
    s = original_score_rule(best_genome, config.genome_config, held, 30)
    ev_area = np.array(s.per_problem_training_area_log_ratio)
    ev_final = np.array(s.per_problem_final_validation_log_ratio)
    print(f"held-out 30 steps: evolved area ratio {math.exp(ev_area.mean()):.4f} validation ratio {math.exp(ev_final.mean()):.4f}"
          f" capped {int((ev_area >= eur.LOG_RATIO_CAP - 1e-9).sum())}")
    for name in sorted(held30, key=lambda n: np.mean(held30[n]["area"])):
        a = np.array(held30[name]["area"]); f = np.array(held30[name]["final"])
        pa = wilcoxon(ev_area, a).pvalue if np.any(ev_area != a) else 1.0
        pf = wilcoxon(ev_final, f).pvalue if np.any(ev_final != f) else 1.0
        print(f"   vs {name:10s} area {math.exp(a.mean()):.4f} validation {math.exp(f.mean()):.4f}: evolved faster on {int((ev_area < a).sum())}/40 (p={pa:.3g}),"
              f" lower validation on {int((ev_final < f).sum())}/40 (p={pf:.3g})")
