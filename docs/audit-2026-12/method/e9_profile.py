"""E9: where does score_rule spend its time, and what would batching buy?
(1) cProfile of score_rule on the tuned-size Adam seed (8 meta-training problems, 30 steps).
(2) split of a step into loss+gradient and rule interpretation, for SGD (1 node) and AdaBelief (17 nodes).
(3) 'flat' interpretation: every op of a rule is elementwise, so the six parameter tensors of a model can be
    concatenated and the graph evaluated once per step instead of six times; checked for identical results."""
import cProfile
import io
import math
import pstats
import time

from common import *
from update_rule_graph import INPUT_KEY_BY_NAME, OUTPUT_KEY_BY_NAME, STATE_SLOT_COUNT, UpdateRuleOptimizer, build_seed_genomes

config = make_config()
seed_all(0)
problems = eur.make_problems(8, random_seed=1000)
seeds = build_seed_genomes(config.genome_config)

# (1)
eur.score_rule(seeds["adam"], config.genome_config, problems, 30)  # warm-up
profiler = cProfile.Profile()
profiler.enable()
eur.score_rule(seeds["adam"], config.genome_config, problems, 30)
profiler.disable()
stream = io.StringIO()
stats = pstats.Stats(profiler, stream=stream).sort_stats("cumulative")
stats.print_stats(14)
text = stream.getvalue()
print("\n".join(line for line in text.splitlines() if line.strip())[:3300])


# (2)
def timed_split(genome, steps=30, repeats=3):
    best = None
    for _ in range(repeats):
        t_grad = t_rule = t_other = 0.0
        t_total = time.perf_counter()
        opt = UpdateRuleOptimizer(genome, config.genome_config)
        for problem in problems:
            opt.reset()
            params = {n: v.clone().requires_grad_(True) for n, v in problem.initial_parameters.items()}
            prev = torch.zeros(())
            for _ in range(steps):
                t = time.perf_counter()
                loss = eur._mean_squared_error(problem, params, problem.train_inputs, problem.train_targets)
                names = list(params)
                grads = torch.autograd.grad(loss, [params[n] for n in names], allow_unused=True)
                t_grad += time.perf_counter() - t
                t = time.perf_counter()
                new = opt.step(loss.detach(), prev, [(n, params[n].detach()) for n in names], grads)
                t_rule += time.perf_counter() - t
                params = {n: new[n].detach().requires_grad_(True) for n in names}
                prev = loss.detach()
        total = time.perf_counter() - t_total
        if best is None or total < best[0]:
            best = (total, t_grad, t_rule)
    return best


for name in ("sgd", "rmsprop", "adabelief"):
    total, t_grad, t_rule = timed_split(seeds[name])
    print(f"{name:10s} total {total*1000:6.0f} ms for 240 steps: loss+gradient {t_grad/total:5.1%}, rule interpretation {t_rule/total:5.1%}, rest {1-(t_grad+t_rule)/total:5.1%}"
          f"  ({t_grad/240*1e3:.2f} ms + {t_rule/240*1e3:.2f} ms per step)")


# (3) flat interpretation
class FlatOptimizer(UpdateRuleOptimizer):
    @torch.no_grad()
    def step(self, loss, previous_loss, named_parameters, gradients):
        self.step_count += 1
        names = [n for n, _ in named_parameters]
        shapes = [p.shape for _, p in named_parameters]
        sizes = [p.numel() for _, p in named_parameters]
        flat_p = torch.cat([p.reshape(-1) for _, p in named_parameters])
        flat_g = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for (_, p), g in zip(named_parameters, gradients)])
        state = self.state_by_parameter_name.get("flat")
        if state is None:
            state = [torch.zeros_like(flat_p) for _ in range(STATE_SLOT_COUNT)]
        inputs = {
            INPUT_KEY_BY_NAME["gradient"]: flat_g,
            INPUT_KEY_BY_NAME["parameter"]: flat_p,
            INPUT_KEY_BY_NAME["loss"]: loss,
            INPUT_KEY_BY_NAME["previous_loss"]: previous_loss,
            INPUT_KEY_BY_NAME["step"]: torch.tensor(float(self.step_count)),
        }
        for i in range(STATE_SLOT_COUNT):
            inputs[INPUT_KEY_BY_NAME[f"state_{i}"]] = state[i]
        values = self.evaluate_graph(inputs)
        update = values.get(OUTPUT_KEY_BY_NAME["parameter_update"])
        new_flat = flat_p if update is None else flat_p + update.expand_as(flat_p)
        next_state = []
        for i in range(STATE_SLOT_COUNT):
            v = values.get(OUTPUT_KEY_BY_NAME[f"next_state_{i}"])
            next_state.append(state[i] if v is None else v.expand_as(flat_p).clone())
        self.state_by_parameter_name["flat"] = next_state
        out, offset = {}, 0
        for n, shape, size in zip(names, shapes, sizes):
            out[n] = new_flat[offset:offset + size].reshape(shape)
            offset += size
        return out


def run_with(optimizer_class, genome, steps=30):
    opt = optimizer_class(genome, config.genome_config)
    t = time.perf_counter()
    results = [eur.run_rule_on_problem(opt, problem, steps) for problem in problems]
    return time.perf_counter() - t, results


for name in ("sgd", "rmsprop", "adabelief"):
    base = min(run_with(UpdateRuleOptimizer, seeds[name]) for _ in range(3))
    flat = min(run_with(FlatOptimizer, seeds[name]) for _ in range(3))
    max_diff = max(abs(a - b) for ra, rb in zip(base[1], flat[1]) for a, b in zip(ra, rb))
    print(f"{name:10s} per-tensor {base[0]*1000:6.0f} ms, flat {flat[0]*1000:6.0f} ms, speed-up {base[0]/flat[0]:.2f}x, max |difference| in the two scores {max_diff:.2e}")
