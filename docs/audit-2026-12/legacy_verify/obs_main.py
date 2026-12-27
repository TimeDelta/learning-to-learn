"""Reviewer's observer around the repository's main.py (nothing in the repository is modified).

usage: python obs_main.py SEED FAST [main.py arguments...]
  SEED  integer seed for random / numpy / torch (main.py has no --seed)
  FAST  0 = leave the trainer schedule alone, 1 = one surrogate epoch and one teacher-forcing epoch

Observers (read-only):
  [OBS-elite]   around GuidedReproduction._reproduce_impl: which keys the indexer handed out, which elites are
                still in the returned population under their own key
  [OBS-latent]  around GuidedPopulation.generate_guided_offspring: number of fitness_predictor forward calls,
                number of torch.optim.Adam.step calls, movement of the latents
  [OBS-eval]    around GuidedPopulation.evaluate_optimizer / eval_genomes: did the model parameters change,
                raw metrics, fitness, Pareto front
"""
import itertools
import random
import runpy
import sys

import numpy as np
import torch

REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
seed = int(sys.argv[1])
fast = int(sys.argv[2])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(1)

import population  # noqa: E402
import reproduction  # noqa: E402
from pareto import nondominated_sort  # noqa: E402

GP = population.GuidedPopulation
GR = reproduction.GuidedReproduction


def label(genome):
    path = getattr(genome, "optimizer_path", None)
    if path:
        return path.split("/")[-1].replace("_backprop.pt", "")
    if getattr(genome, "_minimum_graph_fallback", False):
        return "CHILD-fallback"
    if getattr(genome, "invalid_graph", False) and getattr(genome, "skip_evaluation", False):
        return "CHILD-guided-invalid(%s)" % getattr(genome, "invalid_reason", "?")
    return "CHILD"


# ---------------------------------------------------------------- schedule (FAST only)
if fast:
    _orig_reduce = GP._apply_test_epoch_reduction
    _orig_tf = GP._teacher_force_schedule

    def _one_epoch(self, schedule):
        scaled = dict(_orig_reduce(self, schedule))
        scaled.update(epochs=1, warmup_epochs=1, baseline_window=1)
        return scaled

    def _tf_one(self):
        epochs, weight = _orig_tf(self)
        return min(1, epochs), weight

    GP._apply_test_epoch_reduction = _one_epoch
    GP._teacher_force_schedule = _tf_one


# ---------------------------------------------------------------- reproduction observer
class RecordingIndexer:
    def __init__(self, inner):
        self.inner = inner
        self.handed = []

    def __iter__(self):
        return self

    def __next__(self):
        value = next(self.inner)
        self.handed.append(value)
        return value


_orig_impl = GR._reproduce_impl


def _impl(self, config, species, pop_size, generation, task, timing=None):
    before_members = {sid: dict(s.members) for sid, s in species.species.items()}
    prior_keys = set()
    for members in before_members.values():
        prior_keys.update(members.keys())
    recorder = RecordingIndexer(self.genome_indexer)
    self.genome_indexer = recorder
    try:
        new_population = _orig_impl(self, config, species, pop_size, generation, task, timing)
    finally:
        self.genome_indexer = recorder.inner
    elitism = self.reproduction_config.elitism
    expected = []
    for sid in species.species:  # species that survived the stagnation filter
        members = before_members.get(sid, {})
        if not self._species_has_guided_candidates(list(members.values())):
            continue  # removed on purpose: every member invalid
        ranked = sorted(members.items(), key=lambda item: item[1].fitness, reverse=True)
        for rank, (gid, genome) in enumerate(ranked[:elitism], start=1):
            expected.append((sid, rank, gid, genome))
    lost = [(sid, rank, gid, g) for sid, rank, gid, g in expected if new_population.get(gid) is not g]
    all_prior = [g for members in before_members.values() for g in members.values()]
    best = max(all_prior, key=lambda g: g.fitness)
    handed = recorder.handed
    collisions = [k for k in handed if k in prior_keys]
    elite_keys = {gid for _, _, gid, _ in expected}
    print(
        f"[OBS-elite] generation {generation}: pop_size requested={pop_size} returned={len(new_population)} "
        f"species_before={len(before_members)} elites_expected={len(expected)} elites_lost={len(lost)} "
        f"best={label(best)} key={best.key} fitness={best.fitness:.4f} "
        f"best_survived={new_population.get(best.key) is best}",
        flush=True,
    )
    print(
        f"[OBS-elite] generation {generation}: indexer handed out {len(handed)} keys "
        f"(min={min(handed) if handed else None}, max={max(handed) if handed else None}); "
        f"{len(collisions)} of them were keys of existing genomes, {len([k for k in handed if k in elite_keys])} "
        f"were keys of expected elites; existing keys were {min(prior_keys)}..{max(prior_keys)} ({len(prior_keys)})",
        flush=True,
    )
    for sid, rank, gid, g in lost:
        occupant = new_population.get(gid)
        print(
            f"[OBS-elite]    LOST species {sid} rank {rank} key {gid} {label(g)} fitness {g.fitness:.4f} -> "
            f"key now holds: {'nothing' if occupant is None else label(occupant)}",
            flush=True,
        )
    kinds = {}
    for g in new_population.values():
        name = label(g)
        kind = name if name.startswith("CHILD") else "seed/elite"
        kinds[kind] = kinds.get(kind, 0) + 1
    print(f"[OBS-elite] generation {generation}: composition of returned population: {kinds}", flush=True)
    return new_population


GR._reproduce_impl = _impl

# ---------------------------------------------------------------- latent-loop observer
LAT = {"active": False, "pred_calls": 0, "steps": 0, "dz_max": [], "dz_l2": [], "znorm": []}
_orig_generate = GP.generate_guided_offspring
_orig_adam_step = torch.optim.Adam.step


def _adam_step(self, closure=None):
    if not LAT["active"]:
        return _orig_adam_step(self, closure)
    z = self.param_groups[0]["params"][0]
    before = z.detach().clone()
    out = _orig_adam_step(self, closure)
    delta = z.detach() - before
    LAT["steps"] += 1
    LAT["dz_max"].append(float(delta.abs().max()))
    LAT["dz_l2"].append(float(delta.norm(dim=1).mean()))
    LAT["znorm"].append(float(before.norm(dim=1).mean()))
    return out


def _generate(self, *args, **kwargs):
    LAT.update(active=True, pred_calls=0, steps=0, dz_max=[], dz_l2=[], znorm=[])

    def hook(module, inputs, output):
        if LAT["active"] and inputs and getattr(inputs[0], "requires_grad", False) and getattr(inputs[0], "is_leaf", False):
            LAT["pred_calls"] += 1

    handle = self.guide.fitness_predictor.register_forward_hook(hook)
    try:
        return _orig_generate(self, *args, **kwargs)
    finally:
        handle.remove()
        LAT["active"] = False
        print(
            f"[OBS-latent] generate_guided_offspring: predictor forward calls with grad={LAT['pred_calls']} "
            f"Adam.step calls={LAT['steps']} max|dz|={['%.5f' % v for v in LAT['dz_max']]} "
            f"mean L2 move per latent={['%.4f' % v for v in LAT['dz_l2']]} "
            f"mean latent norm={['%.3f' % v for v in LAT['znorm']]}",
            flush=True,
        )


torch.optim.Adam.step = _adam_step
GP.generate_guided_offspring = _generate

# ---------------------------------------------------------------- evaluation observer
EVAL = {"changed": {}, "current": None}
_orig_eval_opt = GP.evaluate_optimizer
_orig_eval_genomes = GP.eval_genomes


def _eval_opt(self, optimizer, model, steps=10):
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    result = _orig_eval_opt(self, optimizer, model, steps=steps)
    after = model.state_dict()
    max_delta = max(float((after[k] - before[k]).abs().max()) for k in before)
    EVAL["last"] = (max_delta, result is None)
    return result


def _eval_genomes(self, genomes, config, steps=10, epsilon=1e-10):
    gen = getattr(self, "generation", None)
    deltas = {}
    orig = self.evaluate_optimizer

    def tracked(optimizer, model, steps=10):
        result = orig(optimizer, model, steps=steps)
        return result

    # map optimizer object -> genome id to attribute the parameter delta
    by_opt = {id(g.optimizer): gid for gid, g in genomes if getattr(g, "optimizer", None) is not None}

    def spy(optimizer, model, steps=10):
        result = _eval_opt(self, optimizer, model, steps=steps)
        deltas[by_opt.get(id(optimizer))] = EVAL["last"]
        return result

    self.evaluate_optimizer = spy
    try:
        out = _orig_eval_genomes(self, genomes, config, steps=steps, epsilon=epsilon)
    finally:
        del self.evaluate_optimizer
    genome_map = dict(genomes)
    metric_keys = self.metric_keys
    pareto_metrics = {}
    for gid, g in genome_map.items():
        fits = getattr(g, "fitnesses", None)
        if not isinstance(fits, dict) or getattr(g, "invalid_graph", False):
            continue
        if any(v == self.INVALID_METRIC_VALUE for v in fits.values()):
            continue
        if all(m in fits for m in metric_keys):
            pareto_metrics[gid] = {m: fits[m] for m in metric_keys}
    fronts = nondominated_sort(pareto_metrics) if pareto_metrics else []
    front_of = {gid: idx for idx, front in enumerate(fronts, start=1) for gid in front}
    print(
        f"[OBS-eval] generation {gen}: genomes={len(genome_map)} ranked={len(pareto_metrics)} fronts={len(fronts)} "
        f"front_sizes={[len(f) for f in fronts]} steps={steps} metric_keys={[m.name for m in metric_keys]}",
        flush=True,
    )
    for gid, g in sorted(genome_map.items(), key=lambda item: -(item[1].fitness if item[1].fitness is not None else -9)):
        fits = getattr(g, "fitnesses", None) or {}
        named = {getattr(m, "name", str(m)): v for m, v in fits.items()} if isinstance(fits, dict) else {}
        delta, was_none = deltas.get(gid, (None, None))
        print(
            f"[OBS-eval] gen={gen} key={gid} kind={label(g)} fitness={g.fitness} front={front_of.get(gid)} "
            f"param_max_delta={delta} invalid={getattr(g, 'invalid_graph', None)} "
            + " ".join(f"{k}={v!r}" for k, v in sorted(named.items())),
            flush=True,
        )
    return out


GP.eval_genomes = _eval_genomes

sys.argv = [REPO + "/main.py"] + sys.argv[3:]
runpy.run_path(REPO + "/main.py", run_name="__main__")
