"""E9b: one graph evaluation per step for ALL problems (parameters of all problems concatenated; the scalar loss
and previous loss expanded to one value per element). Loss and gradient are still computed per problem.
Checks that the scores equal evolve_update_rules.score_rule and measures the speed-up."""
import math
import time

from common import *
from update_rule_graph import INPUT_KEY_BY_NAME, OUTPUT_KEY_BY_NAME, STATE_SLOT_COUNT, UpdateRuleOptimizer, build_seed_genomes

config = make_config()
seed_all(0)
meta = eur.make_problems(8, random_seed=1000)
held = eur.make_problems(40, random_seed=2_000_000)
seeds = build_seed_genomes(config.genome_config)
CAP = eur.LOG_RATIO_CAP


def score_rule_batched(genome, problems, steps):
    opt = UpdateRuleOptimizer(genome, config.genome_config)
    names = list(problems[0].initial_parameters)
    shapes = [[p.initial_parameters[n].shape for n in names] for p in problems]
    sizes = [sum(int(np.prod(s)) for s in sh) for sh in shapes]
    owner = torch.repeat_interleave(torch.arange(len(problems)), torch.tensor(sizes))
    flat = torch.cat([torch.cat([p.initial_parameters[n].reshape(-1) for n in names]) for p in problems])
    state = [torch.zeros_like(flat) for _ in range(STATE_SLOT_COUNT)]
    alive = [True] * len(problems)
    training = [[] for _ in problems]
    previous = torch.zeros(len(problems))
    with torch.no_grad():
        initial_validation = []
        for p in problems:
            initial_validation.append(float(eur._mean_squared_error(p, p.initial_parameters, p.validation_inputs, p.validation_targets)))
    offsets = np.concatenate([[0], np.cumsum(sizes)])

    def unpack(vector, index):
        out, o = {}, int(offsets[index])
        for n, s in zip(names, shapes[index]):
            k = int(np.prod(s))
            out[n] = vector[o:o + k].reshape(s)
            o += k
        return out

    for step in range(1, steps + 1):
        losses = torch.zeros(len(problems))
        grads = torch.zeros_like(flat)
        for i, p in enumerate(problems):
            if not alive[i]:
                continue
            params = {n: v.detach().clone().requires_grad_(True) for n, v in unpack(flat, i).items()}
            loss = eur._mean_squared_error(p, params, p.train_inputs, p.train_targets)
            value = float(loss.detach())
            if not math.isfinite(value):
                alive[i] = False
                continue
            training[i].append(value)
            g = torch.autograd.grad(loss, [params[n] for n in names], allow_unused=True)
            grads[int(offsets[i]):int(offsets[i + 1])] = torch.cat([(x if x is not None else torch.zeros_like(params[n])).reshape(-1) for x, n in zip(g, names)])
            losses[i] = loss.detach()
        with torch.no_grad():
            inputs = {
                INPUT_KEY_BY_NAME["gradient"]: grads,
                INPUT_KEY_BY_NAME["parameter"]: flat,
                INPUT_KEY_BY_NAME["loss"]: losses[owner],
                INPUT_KEY_BY_NAME["previous_loss"]: previous[owner],
                INPUT_KEY_BY_NAME["step"]: torch.tensor(float(step)),
            }
            for k in range(STATE_SLOT_COUNT):
                inputs[INPUT_KEY_BY_NAME[f"state_{k}"]] = state[k]
            values = opt.evaluate_graph(inputs)
            update = values.get(OUTPUT_KEY_BY_NAME["parameter_update"])
            new_flat = flat if update is None else flat + update.expand_as(flat)
            for k in range(STATE_SLOT_COUNT):
                v = values.get(OUTPUT_KEY_BY_NAME[f"next_state_{k}"])
                if v is not None:
                    state[k] = v.expand_as(flat).clone()
            finite = torch.isfinite(new_flat)
            for i in range(len(problems)):
                if alive[i] and not bool(finite[int(offsets[i]):int(offsets[i + 1])].all()):
                    alive[i] = False
            flat = new_flat
            previous = losses
    finals, areas = [], []
    with torch.no_grad():
        for i, p in enumerate(problems):
            if not alive[i]:
                finals.append(CAP)
                areas.append(CAP)
                continue
            final_validation = float(eur._mean_squared_error(p, unpack(flat, i), p.validation_inputs, p.validation_targets))
            finals.append(eur._capped_log_ratio(final_validation, initial_validation[i]))
            areas.append(eur._capped_log_ratio(float(np.mean(training[i])), training[i][0]))
    return finals, areas


for label, problems, steps in (("8 meta-training problems, 30 steps", meta, 30), ("40 held-out problems, 30 steps", held, 30)):
    print(label)
    for name in ("sgd", "rmsprop", "adabelief"):
        t_ref = t_new = float("inf")
        for _ in range(2):
            t = time.perf_counter(); ref = eur.score_rule(seeds[name], config.genome_config, problems, steps); t_ref = min(t_ref, time.perf_counter() - t)
            t = time.perf_counter(); finals, areas = score_rule_batched(seeds[name], problems, steps); t_new = min(t_new, time.perf_counter() - t)
        diff = max(max(abs(a - b) for a, b in zip(finals, ref.per_problem_final_validation_log_ratio)),
                   max(abs(a - b) for a, b in zip(areas, ref.per_problem_training_area_log_ratio)))
        print(f"   {name:10s} score_rule {t_ref*1000:6.0f} ms, one graph evaluation per step {t_new*1000:6.0f} ms, speed-up {t_ref/t_new:.2f}x, max |difference| {diff:.2e}")
# a rule that diverges on some problems must give the same capped scores
from update_rule_graph import scale_learning_rate
hot = scale_learning_rate(seeds["momentum"], 30)
ref = eur.score_rule(hot, config.genome_config, held, 30)
finals, areas = score_rule_batched(hot, held, 30)
print("momentum at lr 0.3 (diverges on some held-out problems): capped in score_rule %d, in batched %d, max |difference| %.2e" % (
    sum(1 for v in ref.per_problem_training_area_log_ratio if v >= CAP - 1e-9), sum(1 for v in areas if v >= CAP - 1e-9),
    max(abs(a - b) for a, b in zip(areas + finals, ref.per_problem_training_area_log_ratio + ref.per_problem_final_validation_log_ratio))))
