"""Q2: interpreter edge cases, each on a hand-built genome.

Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
          /tmp/claude-0/s/053510900313/scratchpad/audit/core/q2_interpreter.py
"""
import copy
import itertools
import random
import sys

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core")
from common import make_config, run_rule

import torch

import update_rule_graph as urg
from evolve_update_rules import make_problems, score_rule, structure_signature

config = make_config()
genome_config = config.genome_config
seeds = urg.build_seed_genomes(genome_config)
G, P, L, PL, STEP = (urg.INPUT_KEY_BY_NAME[name] for name in ("gradient", "parameter", "loss", "previous_loss", "step"))
S0, S1, S2 = (urg.INPUT_KEY_BY_NAME[f"state_{index}"] for index in range(3))
UPDATE, N0, N1, N2 = (urg.OUTPUT_KEY_BY_NAME[name] for name in urg.OUTPUT_NAMES)


def new_builder(key=1):
    return urg._RuleBuilder(genome_config, key, itertools.count(1000 * key))


def step_once(genome, parameter, gradient, loss=1.0, previous_loss=2.0, steps=1):
    optimizer = urg.UpdateRuleOptimizer(genome, genome_config)
    current = {"w": parameter.clone()}
    for _ in range(steps):
        current = optimizer.step(torch.tensor(loss), torch.tensor(previous_loss), list(current.items()), [gradient])
    return current["w"], optimizer


parameter = torch.tensor([[1.0, -2.0, 3.0], [0.5, 0.0, -0.5]])
gradient = torch.tensor([[0.1, -0.2, 0.3], [0.0, 1.0, -1.0]])

print("=== 1. the condition at update_rule_graph.py:234 ===")
# `A or B and C` parses as `A or (B and C)`. Compare it with `(A or B) and C` on many mutated genomes.
random.seed(0)
differences = checked = 0
for seed in seeds.values():
    for _ in range(100):
        child = copy.deepcopy(seed)
        for _ in range(random.randint(1, 6)):
            child.mutate(genome_config)
        required = urg.required_node_keys(child)
        for (source, target), connection in child.connections.items():
            if connection.enabled and target in required:
                checked += 1
                as_written = source in required or source in urg.PIN_NAME_BY_KEY and source < 0
                other_grouping = (source in required or source in urg.PIN_NAME_BY_KEY) and source < 0
                intended = source in required or source < 0
                differences += as_written != intended
                if not as_written:
                    print("   an enabled edge into a required node was dropped:", source, target)
print(f"  {checked} enabled edges into required nodes of 1000 mutated genomes: as-written differs from"
      f" 'source is required or an input pin' on {differences}; no edge was dropped")

print("\n=== 2. scalar-only outputs (loss, previous_loss, step, constants) are broadcast by expand_as ===")
builder = new_builder(2)
builder.output("parameter_update", [("loss", -0.5)])
builder.output("next_state_0", [("step", 1.0)])
new_value, optimizer = step_once(builder.finish(), parameter, gradient, steps=3)
print("  update = -0.5*loss, three steps:", new_value.tolist())
print("  state_0 = step stored with shape", tuple(optimizer.state_by_parameter_name["w"][0].shape),
      "values", optimizer.state_by_parameter_name["w"][0].flatten().tolist()[:2])
zero_dim, _ = step_once(builder.genome, torch.tensor(2.0), torch.tensor(0.3))
print("  the same rule on a 0-dim parameter:", zero_dim.shape, float(zero_dim))
try:
    urg.UpdateRuleOptimizer(builder.genome, genome_config).step(
        torch.ones(1), torch.zeros(1), [("w", torch.tensor(2.0))], [torch.tensor(0.3)]
    )
    print("  loss of shape (1,) with a 0-dim parameter: no error")
except RuntimeError as error:
    print("  loss of shape (1,) with a 0-dim parameter raises RuntimeError:", str(error)[:90])

print("\n=== 3. nodes without an enabled input ===")
builder = new_builder(3)
constant = builder.node([], activation="exp", bias=0.0)  # exp(0) = 1
builder.output("parameter_update", [(constant, -0.25)])
value, _ = step_once(builder.finish(), parameter, gradient)
print("  hidden exp node with no input, bias 0 -> update -0.25*exp(0):", (value - parameter).flatten().tolist()[:3])
builder = new_builder(4)
dead = builder.node([("gradient", 1.0)], activation="reciprocal", bias=0.0)
builder.output("parameter_update", [(dead, -1e-3)])
genome = builder.finish()
genome.connections[(G, dead)].enabled = False
value, _ = step_once(genome, parameter, gradient)
print("  reciprocal node whose only input is disabled -> constant 1/RECIPROCAL_FLOOR; update:",
      (value - parameter).flatten().tolist()[:2])
# Output nodes are always in `required`, so the two `is None` branches of step() cannot run:
builder = new_builder(5)
builder.output("parameter_update", [("gradient", -0.1)])
genome = builder.finish()
genome.nodes[N0].bias = 0.7  # next_state_0 has no input: it is the constant activation(bias)
_, optimizer = step_once(genome, parameter, gradient)
print("  next_state_0 with no input and bias 0.7 -> state_0 after one step:",
      optimizer.state_by_parameter_name["w"][0].flatten().tolist()[:2],
      "(so 'slot_value is None' at line 325 never happens: the slot is overwritten, not kept)")
print("  values computed for sgd:", sorted(urg.UpdateRuleOptimizer(seeds['sgd'], genome_config).evaluate_graph(
    {key: torch.zeros(2) for key in urg.INPUT_KEY_BY_NAME.values()})))

print("\n=== 4. disabled connections ===")
genome = copy.deepcopy(seeds["momentum"])
key = next(key for key in genome.connections if key[0] == S0)
genome.connections[key].enabled = False
a, _ = step_once(genome, parameter, gradient, steps=3)
b, _ = step_once(urg.scale_learning_rate(seeds["sgd"], 0.1), parameter, gradient, steps=3)
print("  momentum with the state_0 edge disabled equals sgd at the same step size:", torch.allclose(a, b))

print("\n=== 5. cycles ===")
builder = new_builder(6)
first = builder.node([("gradient", 1.0)])
second = builder.node([(first, 1.0)])
builder.output("parameter_update", [(second, -0.1)])
genome = builder.finish()
builder._connect(second, first, 1.0, False)
try:
    urg.UpdateRuleOptimizer(genome, genome_config)
    print("  cycle among required nodes: no error")
except ValueError as error:
    print("  cycle among required nodes -> ValueError:", error)
problems = make_problems(1, random_seed=1)
print("  score_rule on the cyclic genome: valid =", score_rule(genome, genome_config, problems, 3).valid)
missing = copy.deepcopy(seeds["sgd"])
del missing.nodes[N1]
try:
    urg.UpdateRuleOptimizer(missing, genome_config)
    print("  genome without the next_state_1 node: no error")
except Exception as error:  # noqa: BLE001
    print(f"  genome without the next_state_1 node -> {type(error).__name__}: {error} (score_rule catches only ValueError)")

print("\n=== 6. an output pin that feeds a hidden node ===")
builder = new_builder(7)
builder.output("parameter_update", [("gradient", -0.1)])
squared_update = builder.node([(UPDATE, 1.0)], activation="square")
builder.output("next_state_0", [(squared_update, 1.0)])
genome = builder.finish()
_, optimizer = step_once(genome, parameter, gradient)
print("  next_state_0 = square(parameter_update):",
      torch.allclose(optimizer.state_by_parameter_name["w"][0], (0.1 * gradient) ** 2),
      "| required:", sorted(urg.required_node_keys(genome)), "| complexity:", urg.rule_complexity(genome))

print("\n=== 7. `required` counts machinery that cannot influence the parameter update ===")
genome = copy.deepcopy(seeds["sgd"])
builder = urg._RuleBuilder(genome_config, 8, itertools.count(8000))
builder.genome = genome
squared = builder.node([("gradient", 1.0)], activation="square")
builder.output("next_state_2", [(squared, 1.0), ("state_2", 0.9)])  # written, never read
a, _ = step_once(genome, parameter, gradient, steps=5)
b, _ = step_once(seeds["sgd"], parameter, gradient, steps=5)
print("  sgd + an accumulator written to next_state_2 that nothing reads: same parameters as sgd:", torch.equal(a, b))
print("  rule_complexity: sgd", urg.rule_complexity(seeds["sgd"]), "-> with dead state", urg.rule_complexity(genome),
      "| structure_signature differs from sgd:", structure_signature(genome) != structure_signature(seeds["sgd"]))

print("\n=== 8. dtype ===")
for dtype in (torch.float64, torch.float16):
    try:
        value, _ = step_once(seeds["adam"], parameter.to(dtype), gradient.to(dtype), steps=2)
        print(f"  adam on {dtype}: result dtype {value.dtype}, finite {bool(torch.isfinite(value).all())}")
    except Exception as error:  # noqa: BLE001
        print(f"  adam on {dtype}: {type(error).__name__}: {str(error)[:100]}")
builder = new_builder(9)
builder.output("parameter_update", [("loss", -0.5)])
value, _ = step_once(builder.finish(), torch.tensor(2.0, dtype=torch.float64), torch.tensor(0.3, dtype=torch.float64))
print("  0-dim float64 parameter with a float32 loss: result dtype", value.dtype)
optimizer = urg.UpdateRuleOptimizer(builder.genome, genome_config)
out = optimizer.step(torch.tensor(1.0, dtype=torch.float64), torch.tensor(0.0), [("w", torch.tensor(2.0))], [torch.tensor(0.3)])
print("  0-dim float32 parameter with a float64 loss: result dtype", out["w"].dtype, "(parameter dtype changed)"
      if out["w"].dtype != torch.float32 else "")

print("\n=== 9. gradients list shorter than the parameter list ===")
optimizer = urg.UpdateRuleOptimizer(seeds["sgd"], genome_config)
out = optimizer.step(torch.tensor(1.0), torch.tensor(0.0), [("a", parameter), ("b", parameter)], [gradient])
print("  two parameters, one gradient -> parameters returned:", sorted(out), "(zip truncates silently)")
