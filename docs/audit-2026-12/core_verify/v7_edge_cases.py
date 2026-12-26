"""core-7: interpreter edge cases (a)-(f), verifier's own reproduction."""
import copy
import itertools
import random
import sys
import traceback

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify")
from vcommon import make_config

import torch

import evolve_update_rules as eur
import update_rule_graph as urg

config = make_config()
gc = config.genome_config
seeds = urg.build_seed_genomes(gc)
OUT = urg.OUTPUT_KEY_BY_NAME
IN = urg.INPUT_KEY_BY_NAME


def builder(key=900, start=5000):
    return urg._RuleBuilder(gc, key, itertools.count(start))


print("(a) genome without an output node")
broken = copy.deepcopy(seeds["adam"])
del broken.nodes[OUT["next_state_1"]]
try:
    urg.UpdateRuleOptimizer(broken, gc)
    print("    no error")
except Exception as error:  # noqa: BLE001
    frame = traceback.extract_tb(error.__traceback__)[-1]
    print(f"    UpdateRuleOptimizer raises {type(error).__name__}: {error} at {frame.filename.split('/')[-1]}:{frame.lineno}")
try:
    eur.score_rule(broken, gc, eur.make_problems(1, random_seed=3), 3)
    print("    score_rule returned")
except Exception as error:  # noqa: BLE001
    print(f"    score_rule propagates {type(error).__name__}: {error}")
random.seed(0)
missing = 0
for seed in seeds.values():
    for _ in range(200):
        child = copy.deepcopy(seed)
        for _ in range(6):
            child.mutate(gc)
        missing += any(key not in child.nodes for key in OUT.values())
print(f"    2000 children after 6 mutate() calls: an output node is missing in {missing} (mutation cannot delete one)")

print("(b) gradient list shorter than the parameter list")
optimizer = urg.UpdateRuleOptimizer(seeds["sgd"], gc)
result = optimizer.step(torch.tensor(1.0), torch.tensor(0.0), [("a", torch.ones(2)), ("b", torch.ones(3))], [torch.ones(2)])
print("    returned parameters:", sorted(result), "(no exception)")
try:
    list(zip([1, 2], [1], strict=True))
except ValueError as error:
    print("    zip(strict=True) on this Python would raise:", error)

print("(c) None gradient: the rule substitutes zeros, torch.optim skips the parameter")


def run_pair(seed_name, make_torch, steps_with_gradient, steps_without):
    torch.manual_seed(1)
    start = [torch.randn(4), torch.randn(4)]
    # torch
    parameters = [torch.nn.Parameter(value.clone()) for value in start]
    torch_optimizer = make_torch(parameters)
    for step in range(steps_with_gradient + steps_without):
        torch_optimizer.zero_grad()  # set_to_none=True: an unused parameter keeps grad None
        loss = ((parameters[0] - 0.5) ** 2).sum()
        if step < steps_with_gradient:
            loss = loss + ((parameters[1] - 0.5) ** 2).sum()
        loss.backward()
        torch_optimizer.step()
    # rule
    rule = urg.UpdateRuleOptimizer(seeds[seed_name], gc)
    values = {"p0": start[0].clone(), "p1": start[1].clone()}
    previous = torch.zeros(())
    for step in range(steps_with_gradient + steps_without):
        leaves = {name: value.clone().requires_grad_(True) for name, value in values.items()}
        loss = ((leaves["p0"] - 0.5) ** 2).sum()
        if step < steps_with_gradient:
            loss = loss + ((leaves["p1"] - 0.5) ** 2).sum()
        gradients = torch.autograd.grad(loss, list(leaves.values()), allow_unused=True)
        values = rule.step(loss.detach(), previous, [(name, leaf.detach()) for name, leaf in leaves.items()], gradients)
        previous = loss.detach()
    return (float((values["p0"] - parameters[0].detach()).abs().max()), float((values["p1"] - parameters[1].detach()).abs().max()),
            gradients[1] is None)


references = {
    "sgd": lambda p: torch.optim.SGD(p, lr=0.1),
    "momentum": lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9),
    "nesterov": lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9, nesterov=True),
    "adagrad": lambda p: torch.optim.Adagrad(p, lr=0.01, eps=1e-10),
    "rmsprop": lambda p: torch.optim.RMSprop(p, lr=0.01, alpha=0.99, eps=1e-8),
    "adam": lambda p: torch.optim.Adam(p, lr=0.001, betas=(0.9, 0.999), eps=1e-8),
    "adamw": lambda p: torch.optim.AdamW(p, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01),
}
for name, make_torch in references.items():
    used, unused, was_none = run_pair(name, make_torch, steps_with_gradient=6, steps_without=30)
    never_used = run_pair(name, make_torch, steps_with_gradient=0, steps_without=30)[1]
    print(f"    {name:9s} 6 steps with a gradient then 30 with None (None seen: {was_none}): max|rule - torch| on the always-used parameter"
          f" {used:.1e}, on the dropped parameter {unused:.3g}; never-used parameter {never_used:.3g}")

print("(d) dtype and device of step/constants")
src = open(urg.__file__).read().split("\n")
print("    line 286:", src[285].strip())
print("    line 299:", src[298].strip())
for name in ("sgd", "adam"):
    optimizer = urg.UpdateRuleOptimizer(seeds[name], gc)
    out = optimizer.step(torch.tensor(1.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64),
                         [("w", torch.ones(3, dtype=torch.float64))], [torch.ones(3, dtype=torch.float64)])["w"]
    print(f"    {name}: float64 parameter (3,) -> {out.dtype}")
    out = urg.UpdateRuleOptimizer(seeds[name], gc).step(torch.tensor(1.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64),
                                                        [("w", torch.tensor(1.0))], [torch.tensor(1.0)])["w"]
    print(f"    {name}: 0-dim float32 parameter, float64 loss -> {out.dtype}")
b = builder(901, 5100)
b.output("parameter_update", [("gradient", -0.1), ("loss", -0.01)])
loss_rule = b.finish()
for parameter in (torch.tensor(1.0), torch.ones(3)):
    out = urg.UpdateRuleOptimizer(loss_rule, gc).step(torch.tensor(1.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64),
                                                      [("w", parameter)], [torch.ones_like(parameter)])["w"]
    print(f"    rule that reads loss: float32 parameter of shape {tuple(parameter.shape)}, float64 loss -> {out.dtype}")
b = builder(902, 5200)
constant = b.node([], bias=0.25)
b.output("parameter_update", [(constant, -1.0)])
constant_rule = b.finish()
out = urg.UpdateRuleOptimizer(constant_rule, gc).step(torch.tensor(1.0), torch.tensor(0.0), [("w", torch.ones(3))], [torch.ones(3)])["w"]
print("    constant-only update on cpu:", out.tolist())
print("    cuda available:", torch.cuda.is_available(), "-> the device claim cannot be run here; emulation with the 'meta' device:")
meta = torch.empty(3, device="meta")
scalar_cpu = torch.tensor(0.25)
try:
    value = meta + scalar_cpu
    print("      meta(3,) + 0-dim cpu tensor: allowed ->", value.device)
except Exception as error:  # noqa: BLE001
    print("      meta(3,) + 0-dim cpu tensor raises", type(error).__name__, str(error)[:100])
try:
    value = meta + scalar_cpu.expand_as(meta)
    print("      meta(3,) + (0-dim cpu tensor).expand_as(meta): allowed ->", value.device)
except Exception as error:  # noqa: BLE001
    print("      meta(3,) + (0-dim cpu tensor).expand_as(meta) raises", type(error).__name__, str(error)[:120])
try:
    out = urg.UpdateRuleOptimizer(constant_rule, gc).step(torch.tensor(1.0), torch.tensor(0.0), [("w", meta)], [torch.empty(3, device="meta")])["w"]
    print("      constant-only rule on a meta parameter: no error ->", out.device)
except Exception as error:  # noqa: BLE001
    print("      constant-only rule on a meta parameter raises", type(error).__name__, str(error)[:120])
try:
    out = urg.UpdateRuleOptimizer(seeds["adam"], gc).step(torch.empty((), device="meta"), torch.empty((), device="meta"), [("w", meta)], [torch.empty(3, device="meta")])["w"]
    print("      adam seed (uses the cpu step scalar and constants) on a meta parameter: no error ->", out.device)
except Exception as error:  # noqa: BLE001
    print("      adam seed on a meta parameter raises", type(error).__name__, str(error)[:120])

print("(e) are lines 319-320 / 325-326 reachable?")
b = builder(903, 5300)
b.output("parameter_update", [("gradient", -0.1)])
rule = b.finish()
rule.nodes[OUT["next_state_0"]].bias = 0.7
optimizer = urg.UpdateRuleOptimizer(rule, gc)
optimizer.step(torch.tensor(1.0), torch.tensor(0.0), [("w", torch.ones(2))], [torch.ones(2)])
print("    next_state_0 with bias 0.7 and no input -> slot 0 after one step:", optimizer.state_by_parameter_name["w"][0].tolist(),
      "| untouched slot 1:", optimizer.state_by_parameter_name["w"][1].tolist())
random.seed(3)
missing_output_value = checked = 0
for seed in seeds.values():
    for _ in range(100):
        child = copy.deepcopy(seed)
        for _ in range(random.randint(1, 5)):
            child.mutate(gc)
        try:
            optimizer = urg.UpdateRuleOptimizer(child, gc)
        except ValueError:
            continue
        values = optimizer.evaluate_graph({key: torch.ones(2) for key in IN.values()})
        checked += 1
        missing_output_value += any(key not in values for key in OUT.values())
print(f"    {checked} mutated children: evaluate_graph returned no value for some output pin in {missing_output_value}")

print("(f) a second build_seed_genomes on the same config")
config2 = make_config()
gc2 = config2.genome_config
first = urg.build_seed_genomes(gc2)
hidden = sorted(key for seed in first.values() for key in seed.nodes if key >= len(urg.OUTPUT_NAMES))
print(f"    hidden keys of the seeds: {len(hidden)} keys, {len(set(hidden))} distinct, {hidden[0]}..{hidden[-1]}")
child_a = copy.deepcopy(first["sgd"])
child_a.mutate_add_node(gc2)
key_a = max(child_a.nodes)
second = urg.build_seed_genomes(gc2)
child_b = copy.deepcopy(second["lion"])
child_b.mutate_add_node(gc2)
key_b = max(child_b.nodes)
print(f"    new node key in a child after the first call: {key_a}; in another child after the second call: {key_b}")
try:
    child_a.mutate_add_node(gc2)
    print("    mutating the first child again: no error, new key", max(child_a.nodes))
except AssertionError:
    frame = traceback.extract_tb(sys.exc_info()[2])[-1]
    print(f"    mutating the first child again raises AssertionError in {frame.name} ({frame.filename.split('/')[-1]}:{frame.lineno})")
