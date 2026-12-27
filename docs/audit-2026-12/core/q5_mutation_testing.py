"""Q5: which single-line faults in update_rule_graph.py do the tests in scope let through?

For every fault below, a copy of update_rule_graph.py with that one change is written to a scratch directory
and the first part of tests/test_update_rule_graph.py (everything above the update_rule_vae_bridge section,
15 tests) is run against it. Nothing in the repository is modified.

Run:  PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
          /tmp/claude-0/s/053510900313/scratchpad/audit/core/q5_mutation_testing.py [first] [last]
"""
import os
import shutil
import subprocess
import sys

REPO = "/home/user/learning-to-learn"
SCRATCH = "/tmp/claude-0/s/053510900313/scratchpad/audit/core"
WORK = os.path.join(SCRATCH, "mutants")
PYTHON = "/home/user/.venvs/ltl/bin/python"

FAULTS = [
    # --- seed rules -------------------------------------------------------------------------------
    ("seed sign_sgd: sign removed (becomes sgd)",
     'gradient_sign = builder.node([("gradient", 1.0)], activation="sign")',
     'gradient_sign = builder.node([("gradient", 1.0)], activation="identity")'),
    ("seed lion: sign removed",
     'interpolation = builder.node([("state_0", beta1), ("gradient", 1.0 - beta1)], activation="sign")',
     'interpolation = builder.node([("state_0", beta1), ("gradient", 1.0 - beta1)])'),
    ("seed lion: momentum ignored (becomes sign_sgd)",
     'interpolation = builder.node([("state_0", beta1), ("gradient", 1.0 - beta1)], activation="sign")',
     'interpolation = builder.node([("gradient", 1.0 - beta1)], activation="sign")'),
    ("seed lion: stored momentum uses beta1 instead of beta2",
     'momentum = builder.node([("state_0", beta2), ("gradient", 1.0 - beta2)])',
     'momentum = builder.node([("state_0", beta1), ("gradient", 1.0 - beta1)])'),
    ("seed adabelief: not centered (becomes adam)",
     "direction = _adam_direction(builder, 0.9, 0.999, 1e-8, centered=True)",
     "direction = _adam_direction(builder, 0.9, 0.999, 1e-8, centered=False)"),
    ("seed adabelief: (gradient + first moment) instead of (gradient - first moment)",
     '[("gradient", 1.0), (first_moment, -1.0)], activation="square"',
     '[("gradient", 1.0), (first_moment, 1.0)], activation="square"'),
    ("seed adamw: weight decay 0.005 instead of 0.01",
     "def _adamw(builder: _RuleBuilder, learning_rate: float, weight_decay: float = 0.01)",
     "def _adamw(builder: _RuleBuilder, learning_rate: float, weight_decay: float = 0.005)"),
    ("seed adam: epsilon 1e-5 instead of 1e-8",
     "    direction = _adam_direction(builder, 0.9, 0.999, 1e-8, centered=False)\n    builder.output(\"parameter_update\", [], learning_rate_inputs=[(direction, -learning_rate)])\n\n\ndef _adamw",
     "    direction = _adam_direction(builder, 0.9, 0.999, 1e-5, centered=False)\n    builder.output(\"parameter_update\", [], learning_rate_inputs=[(direction, -learning_rate)])\n\n\ndef _adamw"),
    ("seed rmsprop: epsilon inside the square root's input instead of added to the root",
     '    root = builder.node([(second_moment, 1.0)], activation="sqrt")\n    inverse_root = builder.node([(root, 1.0)], activation="reciprocal", bias=epsilon)\n    scaled_gradient = builder.node([("gradient", 1.0), (inverse_root, 1.0)], aggregation="product")\n    builder.output("next_state_1", [(second_moment, 1.0)])',
     '    root = builder.node([(second_moment, 1.0)], activation="sqrt", bias=epsilon)\n    inverse_root = builder.node([(root, 1.0)], activation="reciprocal")\n    scaled_gradient = builder.node([("gradient", 1.0), (inverse_root, 1.0)], aggregation="product")\n    builder.output("next_state_1", [(second_moment, 1.0)])'),
    ("EXPONENT_CLAMP 2 instead of 30 (Adam bias correction wrong from step 19)",
     "EXPONENT_CLAMP = 30.0", "EXPONENT_CLAMP = 2.0"),
    ("seed adam: second-moment bias correction uses beta1",
     "second_moment_corrected = _bias_corrected(builder, second_moment, beta2)",
     "second_moment_corrected = _bias_corrected(builder, second_moment, beta1)"),
    # --- interpreter ------------------------------------------------------------------------------
    ("interpreter: node response ignored",
     "values[node_key] = activation(bias + response * aggregated)",
     "values[node_key] = activation(bias + aggregated)"),
    ("interpreter: constant node skips its activation",
     "values[node_key] = activation(torch.as_tensor(bias, dtype=torch.float32))",
     "values[node_key] = torch.as_tensor(bias, dtype=torch.float32)"),
    ("interpreter: disabled connections are evaluated",
     "            if connection.enabled and target in self.required:\n                if source in self.required",
     "            if target in self.required:\n                if source in self.required"),
    ("interpreter: a None gradient is not replaced by zeros",
     "            if gradient is None:\n                gradient = torch.zeros_like(parameter)\n",
     ""),
    ("interpreter: reset() keeps the state and the step count",
     "    def reset(self) -> None:\n        self.state_by_parameter_name = {}\n        self.step_count = 0",
     "    def reset(self) -> None:\n        pass"),
    ("interpreter: loss and previous_loss swapped",
     '                INPUT_KEY_BY_NAME["loss"]: loss,\n                INPUT_KEY_BY_NAME["previous_loss"]: previous_loss,',
     '                INPUT_KEY_BY_NAME["loss"]: previous_loss,\n                INPUT_KEY_BY_NAME["previous_loss"]: loss,'),
    ("interpreter: step input is always 1 for a second parameter-independent reason (step not advanced)",
     "        self.step_count += 1\n        step_value", "        self.step_count = 1\n        step_value"),
    ("interpreter: state slots 1 and 2 swapped when stored",
     "            self.state_by_parameter_name[parameter_name] = next_state",
     "            self.state_by_parameter_name[parameter_name] = [next_state[0], next_state[2], next_state[1]]"),
    ("aggregation max computes min",
     "        total = torch.maximum(total, value)", "        total = torch.minimum(total, value)"),
    ("aggregation product computes sum for more than two inputs... (product of first two only)",
     "    total = values[0]\n    for value in values[1:]:\n        total = total * value\n    return total",
     "    total = values[0]\n    for value in values[1:2]:\n        total = total * value\n    return total"),
    ("activation abs is the identity",
     "def abs_activation(value):\n    return torch.abs(value)", "def abs_activation(value):\n    return value"),
    ("activation tanh is the identity",
     "def tanh_activation(value):\n    return torch.tanh(value)", "def tanh_activation(value):\n    return value"),
    ("activation clamp clamps to [0, 1]",
     "return torch.clamp(value, min=-1.0, max=1.0)", "return torch.clamp(value, min=0.0, max=1.0)"),
    ("activation log without the floor (log(0) = -inf)",
     "return torch.log(torch.abs(value) + RECIPROCAL_FLOOR)", "return torch.log(torch.abs(value))"),
    ("activation sqrt without abs (NaN for negative input)",
     "return torch.sqrt(torch.abs(value))", "return torch.sqrt(value)"),
    ("activation reciprocal loses the sign of negative input",
     "sign = torch.where(value < 0, -torch.ones_like(value), torch.ones_like(value))",
     "sign = torch.ones_like(value)"),
    ("activation reciprocal without the floor (1/0 = inf)",
     "magnitude = torch.clamp(torch.abs(value), min=RECIPROCAL_FLOOR)", "magnitude = torch.abs(value)"),
    ("activation exp without the clamp",
     "return torch.exp(torch.clamp(value, min=-EXPONENT_CLAMP, max=EXPONENT_CLAMP))", "return torch.exp(value)"),
    # --- utilities --------------------------------------------------------------------------------
    ("scale_learning_rate scales every connection",
     '    for connection_key in getattr(genome, "learning_rate_connection_keys", []):',
     "    for connection_key in genome.connections:"),
    ("scale_learning_rate: adamw weight-decay edge is not a learning-rate edge",
     'learning_rate_inputs=[(direction, -learning_rate), ("parameter", -learning_rate * weight_decay)],',
     'learning_rate_inputs=[(direction, -learning_rate)],\n    )\n    builder.output(\n        "parameter_update",\n        [("parameter", -learning_rate * weight_decay)],'),
    ("rule_complexity counts disabled edges",
     "    edge_count = sum(1 for source, target in enabled_connections(genome) if target in required)",
     "    edge_count = sum(1 for source, target in genome.connections if target in required)"),
    ("rule_complexity ignores hidden nodes",
     "    return hidden_count + edge_count", "    return edge_count"),
    ("required_node_keys follows disabled connections",
     "list(INPUT_KEY_BY_NAME.values()), list(OUTPUT_KEY_BY_NAME.values()), enabled_connections(genome)",
     "list(INPUT_KEY_BY_NAME.values()), list(OUTPUT_KEY_BY_NAME.values()), list(genome.connections)"),
    ("build_seed_genomes does not move the node counter past the seed keys",
     "    genome_config.node_indexer = itertools.count(next(hidden_key_counter))\n", ""),
    ("seeds share hidden node keys (each seed restarts its counter)",
     "        builder = _RuleBuilder(genome_config, first_genome_key + offset, hidden_key_counter)",
     "        hidden_key_counter = itertools.count(len(OUTPUT_NAMES))\n        builder = _RuleBuilder(genome_config, first_genome_key + offset, hidden_key_counter)"),
    ("describe_update_rule drops the node bias",
     '            body = f"{_format_number(node.bias)} + {body}" if terms else _format_number(node.bias)',
     '            body = body if terms else _format_number(node.bias)'),
    # --- weight mutation --------------------------------------------------------------------------
    ("weight mutation ignores weight_min_value / weight_max_value",
     "            self.weight = max(config.weight_min_value, min(config.weight_max_value, weight))",
     "            self.weight = weight"),
    ("weight mutation flips the sign half of the time",
     "    SIGN_FLIP_PROBABILITY = 0.02", "    SIGN_FLIP_PROBABILITY = 0.5"),
    ("weight mutation is additive N(0, 0.35) (the problem the class exists to avoid)",
     "                weight = weight * math.exp(gauss(0.0, self.LOG_SCALE_STDEV))\n            if random()",
     "                weight = weight + gauss(0.0, self.LOG_SCALE_STDEV)\n            if random()"),
    ("weight mutation never changes a weight",
     "        if random() < config.weight_mutate_rate:", "        if False:"),
]


def main():
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    last = int(sys.argv[2]) if len(sys.argv) > 2 else len(FAULTS)
    os.makedirs(WORK, exist_ok=True)
    with open(os.path.join(REPO, "update_rule_graph.py")) as handle:
        source = handle.read()
    with open(os.path.join(REPO, "tests", "test_update_rule_graph.py")) as handle:
        test_lines = handle.read().split("\n")
    cut = next(index for index, line in enumerate(test_lines) if "update_rule_vae_bridge: genome <-> graph VAE format" in line)
    label = "the 15 tests in scope"
    if len(sys.argv) > 3:  # a different test file, e.g. proposed_test_update_rule_graph_extra.py
        with open(sys.argv[3]) as handle:
            test_text = handle.read()
        label = os.path.basename(sys.argv[3])
    else:
        test_text = "\n".join(test_lines[: cut - 1]) + "\n"
    with open(os.path.join(WORK, "test_first_part.py"), "w") as handle:
        handle.write(test_text)
    shutil.copy(os.path.join(REPO, "neat-config-update-rules"), os.path.join(WORK, "neat-config-update-rules"))
    environment = dict(os.environ, PYTHONPATH=f"{WORK}:{REPO}", PYTHONDONTWRITEBYTECODE="1")

    def run_tests():
        completed = subprocess.run(
            [PYTHON, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-x", "test_first_part.py"],
            cwd=WORK, env=environment, capture_output=True, text=True,
        )
        tail = [line for line in completed.stdout.strip().split("\n") if line.strip()]
        failed = [line for line in tail if line.startswith("FAILED") or line.startswith("ERROR")]
        return completed.returncode, tail[-1] if tail else "", failed

    if first == 0:
        with open(os.path.join(WORK, "update_rule_graph.py"), "w") as handle:
            handle.write(source)
        code, summary, _ = run_tests()
        print(f"unmodified module: return code {code}: {summary}")
    survived = []
    for index, (name, old, new) in enumerate(FAULTS[first:last], start=first):
        if source.count(old) != 1:
            print(f"[{index:2d}] SKIPPED (pattern occurs {source.count(old)} times): {name}")
            continue
        with open(os.path.join(WORK, "update_rule_graph.py"), "w") as handle:
            handle.write(source.replace(old, new))
        code, summary, failed = run_tests()
        if code == 0:
            survived.append(name)
            print(f"[{index:2d}] NOT DETECTED  {name}")
        else:
            first_failure = failed[0].split(" - ")[0] if failed else summary
            print(f"[{index:2d}] detected      {name}   <- {first_failure}")
    print(f"\n{len(survived)} of {last - first} faults not detected by {label}")


if __name__ == "__main__":
    main()
