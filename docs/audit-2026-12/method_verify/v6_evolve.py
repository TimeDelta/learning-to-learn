"""Instrumented call of the repository's evolve() (wrappers only; no repository code is changed).

    v6_evolve.py RUN MODE GENERATIONS META_TASKS STEPS TAG

MODE full: repository config. MODE constants: structural mutation probabilities set to 0 on config.genome_config
after neat.Config(...). Seeds are tuned by the repository's tune_seed_learning_rates unless META_TASKS=8 and STEPS=30,
where the known best factors of run RUN (base_run{RUN}.pkl, produced by the same function) are applied instead.
"""
import copy
import math
import pickle
import sys
import time
from collections import Counter

from vc import *
from scipy.stats import wilcoxon

run, mode, generations, meta_tasks, steps, tag = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
seed_like_main(run)
config = new_config()
gc = config.genome_config
STRUCTURAL = ["conn_add_prob", "conn_delete_prob", "node_add_prob", "node_delete_prob", "activation_mutate_rate", "aggregation_mutate_rate", "enabled_mutate_rate"]
if mode == "constants":
    for name in STRUCTURAL:
        assert hasattr(gc, name), name
        setattr(gc, name, 0.0)
print("mode", mode, {n: getattr(gc, n) for n in STRUCTURAL})
meta = eur.make_problems(meta_tasks, random_seed=1_000 + run)
t0 = time.perf_counter()
base_path = os.path.join(OUT, f"base_run{run}.pkl")
if meta_tasks == 8 and steps == 30 and os.path.exists(base_path):
    base = pickle.load(open(base_path, "rb"))
    seeds = urg.build_seed_genomes(gc)
    tuned = {}
    for name, seed in seeds.items():
        g = urg.scale_learning_rate(seed, base["table"][name]["best_factor"])
        g.seed_name = name
        tuned[name] = g
    tuned_meta_area = {n: base["meta"][n][0] for n in tuned}
else:
    base = None
    tuned, table = eur.tune_seed_learning_rates(gc, meta, steps, "training_area")
    tuned_meta_area = {n: table[n]["selection_value_by_factor"][str(table[n]["best_factor"])] for n in tuned}
t_tune = time.perf_counter() - t0
SEED_HIDDEN = {name: {k for k in g.nodes if k >= len(urg.OUTPUT_NAMES)} for name, g in tuned.items()}
seed_sigs = {eur.structure_signature(g) for g in tuned.values()}


def family_of(genome):
    hits = [name for name, hidden in SEED_HIDDEN.items() if hidden and hidden & set(genome.nodes)]
    if not hits:
        return "sgd(no seed hidden node)"
    return max(hits, key=lambda n: len(SEED_HIDDEN[n] & set(genome.nodes)))


def functional_signature(genome):
    req = urg.required_node_keys(genome)
    nodes = tuple(sorted((k, genome.nodes[k].activation, genome.nodes[k].aggregation, float(genome.nodes[k].bias), float(genome.nodes[k].response)) for k in req))
    edges = tuple(sorted((k, float(c.weight)) for k, c in genome.connections.items() if c.enabled and k[1] in req and (k[0] in req or k[0] < 0)))
    return nodes, edges


calls = []
orig_score = eur.score_rule


def score_wrapper(genome, genome_config, problems, n_steps):
    t = time.perf_counter()
    r = orig_score(genome, genome_config, problems, n_steps)
    calls.append((genome.key, functional_signature(genome), time.perf_counter() - t, r.valid, r.training_area_log_ratio))
    return r


gens = []
orig_assign = eur.assign_pareto_fitness


def assign_wrapper(genomes, scores, selection_objective="training_area"):
    orig_assign(genomes, scores, selection_objective)
    rows = []
    for g in genomes:
        s = scores[g.key]
        rows.append(dict(key=g.key, fitness=g.fitness, valid=s.valid, area=s.training_area_log_ratio, final=s.final_validation_log_ratio,
                         complexity=urg.rule_complexity(g), family=family_of(g), new=eur.structure_signature(g) not in seed_sigs))
    gens.append(dict(rows=rows))


species_log = []
orig_stag = neat.DefaultStagnation.update


def stag_wrapper(self, species_set, generation):
    result = orig_stag(self, species_set, generation)
    entry = []
    for sid, s, stagnant in result:
        entry.append(dict(sid=sid, size=len(s.members), fitness=s.fitness, last_improved=s.last_improved, created=s.created, stagnant=stagnant,
                          member_fitness=[m.fitness for m in s.members.values()], member_keys=list(s.members)))
    species_log.append(dict(generation=generation, species=entry))
    return result


spawn_log = []
orig_spawn = neat.DefaultReproduction.compute_spawn


def spawn_wrapper(adjusted_fitness, previous_sizes, pop_size, min_species_size):
    out = orig_spawn(adjusted_fitness, previous_sizes, pop_size, min_species_size)
    spawn_log.append(dict(adjusted=list(adjusted_fitness), sizes=list(previous_sizes), spawn=list(out)))
    return out


eur.score_rule = score_wrapper
eur.assign_pareto_fitness = assign_wrapper
neat.DefaultStagnation.update = stag_wrapper
neat.DefaultReproduction.compute_spawn = staticmethod(spawn_wrapper)

t0 = time.perf_counter()
best_genome, best_score, history = eur.evolve(config, tuned, meta, steps, generations, "training_area")
t_evolve = time.perf_counter() - t0
eur.score_rule = orig_score

print(f"[{tag}] tune/prepare {t_tune:.1f}s evolve {t_evolve:.1f}s; score_rule calls {len(calls)}, time in score_rule {sum(c[2] for c in calls):.1f}s")
bs = min(tuned_meta_area, key=tuned_meta_area.get)
print("best tuned seed on meta-training:", bs, f"{tuned_meta_area[bs]:+.4f}")
for h, g, in zip(history, gens):
    rows = g["rows"]
    valid = [r for r in rows if r["valid"]]
    front0 = [r for r in valid if r["fitness"] > 0]
    ranked = sorted(rows, key=lambda r: -r["fitness"])
    fam_all = Counter(r["family"] for r in rows)
    sp = next((e for e in species_log if e["generation"] == h["generation"]), None)
    print("gen %2d valid %2d new %2d best_area %+.4f best_final %+.4f cplx %s | front0 %2d | families alive %2d (valid-only %2d) | species %s | elites %s" % (
        h["generation"], h["valid"], h["structurally_new"], h["best_selection_value"], h["best_final_validation_log_ratio"], h["best_complexity"], len(front0),
        len(fam_all), len({r["family"] for r in valid}), (len(sp["species"]) if sp else "?"), [(r["family"][:9], round(r["fitness"], 3)) for r in ranked[:2]]))
print("families per generation:", [len({r["family"] for r in g["rows"]}) for g in gens])
print("family sets, first 4 generations:", [sorted({r["family"] for r in g["rows"]}) for g in gens[:4]])
print("species count per generation:", [len(e["species"]) for e in species_log])
print("species detail (sid,size,max fitness,last_improved,stagnant) at selected generations:")
for e in species_log:
    if e["generation"] < 3 or e["generation"] % 5 == 0 or e["generation"] == generations - 1 or len(e["species"]) > 1 and e["generation"] % 2 == 0:
        print("   gen", e["generation"], [(s["sid"], s["size"], round(s["fitness"], 3), s["last_improved"], s["stagnant"]) for s in e["species"]])
print("stagnant removals:", [(e["generation"], s["sid"]) for e in species_log for s in e["species"] if s["stagnant"]])
# adjusted fitness vs share of invalid members (multi-species generations)
devs = []
k = 0
for e in species_log:
    remaining = [s for s in e["species"] if not s["stagnant"]]
    if not remaining:
        continue
    sl = spawn_log[k]; k += 1
    if len(remaining) < 2:
        continue
    any_invalid = any(f <= eur.INVALID_FITNESS for s in remaining for f in s["member_fitness"])
    for s, adj, sp_n in zip(remaining, sl["adjusted"], sl["spawn"]):
        inv = sum(1 for f in s["member_fitness"] if f <= eur.INVALID_FITNESS) / len(s["member_fitness"])
        vf = [f for f in s["member_fitness"] if f > eur.INVALID_FITNESS]
        devs.append(dict(generation=e["generation"], sid=s["sid"], size=s["size"], adj=adj, one_minus_invalid=1 - inv, mean_valid_fitness=(float(np.mean(vf)) if vf else float("nan")),
                         spawn=sp_n, any_invalid=any_invalid))
if devs:
    with_inv = [d for d in devs if d["any_invalid"]]
    print("multi-species generations: %d species-rows; rows in generations with >=1 invalid genome: %d; max |adjusted - (1 - invalid share)| there: %.2e" % (
        len(devs), len(with_inv), max((abs(d["adj"] - d["one_minus_invalid"]) for d in with_inv), default=float("nan"))))
    for d in devs[:6] + devs[-4:]:
        print("   gen %2d sid %d size %2d adjusted %.6f 1-invalid %.6f mean valid fitness %+.3f spawn %d" % (d["generation"], d["sid"], d["size"], d["adj"], d["one_minus_invalid"], d["mean_valid_fitness"], d["spawn"]))
# repeated work
seen, rep_n, rep_t, inv_n, inv_t = set(), 0, 0.0, 0, 0.0
for key, sig, sec, valid, area in calls:
    if sig in seen:
        rep_n += 1; rep_t += sec
    seen.add(sig)
    if not valid:
        inv_n += 1; inv_t += sec
tot = sum(c[2] for c in calls)
print(f"calls {len(calls)}: repeated functional signature {rep_n} ({rep_n/len(calls):.1%}), {rep_t:.1f}s of {tot:.1f}s ({rep_t/tot:.1%}); invalid {inv_n} ({inv_n/len(calls):.1%}), {inv_t:.1f}s ({inv_t/tot:.1%}); evolve wall {t_evolve:.1f}s")
print("evolved rule: structurally new %s, complexity %d, meta area %+.4f final %+.4f, family %s" % (
    eur.structure_signature(best_genome) not in seed_sigs, urg.rule_complexity(best_genome), best_score.training_area_log_ratio, best_score.final_validation_log_ratio, family_of(best_genome)))
print(urg.describe_update_rule(best_genome))
if base is not None:
    _, held = problems_like_main(run)
    s = orig_score(best_genome, gc, held, 30)
    ea, ef = np.array(s.per_problem_training_area_log_ratio), np.array(s.per_problem_final_validation_log_ratio)
    print("held-out 30 steps: evolved area %.4f validation %.4f capped %d" % (gm(ea), gm(ef), int((ea >= eur.LOG_RATIO_CAP - 1e-9).sum())))
    ps = {}
    for name in base["res"][30]:
        a = base["res"][30][name]["area"]
        ps[name] = (wilcoxon(ea, a).pvalue if np.any(ea != a) else 1.0, int((ea < a).sum()), gm(a))
    for name, (p, wins, area) in sorted(ps.items(), key=lambda kv: kv[1][2]):
        print("   vs %-9s area %.4f: evolved faster on %d/40 p=%.3g" % (name, area, wins, p))
    print("   max p over seeds: %.3g" % max(v[0] for v in ps.values()))
pickle.dump(dict(best_genome=best_genome, best_score=best_score, history=history, gens=gens, species_log=species_log, spawn_log=spawn_log,
                 calls=[(c[0], hash(c[1]), c[2], c[3], c[4]) for c in calls], t_evolve=t_evolve), open(os.path.join(OUT, f"evolve_{tag}.pkl"), "wb"))
