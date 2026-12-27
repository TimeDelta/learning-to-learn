"""core-5: verifier's own fault-injection harness.

    v5_faults.py FIRST LAST [TEST_FILE]

Each fault is one edit of a scratch copy of update_rule_graph.py (the repository file is only read). The
tests are lines 1..169 of tests/test_update_rule_graph.py (everything above the VAE-bridge section) unless
TEST_FILE is given. Every fault gets its own directory so that two ranges can run at the same time.
"""
import os
import shutil
import subprocess
import sys

REPO = "/home/user/learning-to-learn"
VERIFY = "/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify"
PYTHON = "/home/user/.venvs/ltl/bin/python"

# (label, text that must occur exactly once, replacement). Written from the fault descriptions in the finding.
F = []


def fault(label, old, new):
    F.append((label, old, new))


# ---- canaries (mine, must be detected; they prove that the patched module is the one under test) ----
fault("CANARY sgd ascends", 'learning_rate_inputs=[("gradient", -learning_rate)]', 'learning_rate_inputs=[("gradient", learning_rate)]')
fault("CANARY momentum coefficient 0.8", "def _momentum(builder: _RuleBuilder, learning_rate: float, momentum: float = 0.9)",
      "def _momentum(builder: _RuleBuilder, learning_rate: float, momentum: float = 0.8)")
# ---- the three the auditor reports as detected ----
fault("adam: second-moment correction uses beta1", "_bias_corrected(builder, second_moment, beta2)", "_bias_corrected(builder, second_moment, beta1)")
fault("step counter not advanced", "self.step_count += 1", "self.step_count = 1")
fault("state slots 1 and 2 swapped", "self.state_by_parameter_name[parameter_name] = next_state",
      "self.state_by_parameter_name[parameter_name] = [next_state[0], next_state[2], next_state[1]]")
# ---- seeds ----
fault("sign_sgd without sign", 'gradient_sign = builder.node([("gradient", 1.0)], activation="sign")', 'gradient_sign = builder.node([("gradient", 1.0)])')
fault("lion without sign", '("gradient", 1.0 - beta1)], activation="sign")', '("gradient", 1.0 - beta1)])')
fault("lion ignoring momentum", 'interpolation = builder.node([("state_0", beta1), ("gradient", 1.0 - beta1)], activation="sign")',
      'interpolation = builder.node([("gradient", 1.0 - beta1)], activation="sign")')
fault("lion betas swapped", 'momentum = builder.node([("state_0", beta2), ("gradient", 1.0 - beta2)])',
      'momentum = builder.node([("state_0", beta1), ("gradient", 1.0 - beta1)])')
fault("adabelief not centered", "_adam_direction(builder, 0.9, 0.999, 1e-8, centered=True)", "_adam_direction(builder, 0.9, 0.999, 1e-8, centered=False)")
fault("adabelief (g + m)", '(first_moment, -1.0)], activation="square")', '(first_moment, 1.0)], activation="square")')
fault("adamw weight decay 0.005", "weight_decay: float = 0.01", "weight_decay: float = 0.005")
fault("adam epsilon 1e-5",
      "def _adam(builder: _RuleBuilder, learning_rate: float) -> None:\n    direction = _adam_direction(builder, 0.9, 0.999, 1e-8, centered=False)",
      "def _adam(builder: _RuleBuilder, learning_rate: float) -> None:\n    direction = _adam_direction(builder, 0.9, 0.999, 1e-5, centered=False)")
fault("rmsprop epsilon inside the root",
      'second_moment = builder.node([("state_1", decay), (gradient_squared, 1.0 - decay)])\n    root = builder.node([(second_moment, 1.0)], activation="sqrt")\n    inverse_root = builder.node([(root, 1.0)], activation="reciprocal", bias=epsilon)',
      'second_moment = builder.node([("state_1", decay), (gradient_squared, 1.0 - decay)])\n    root = builder.node([(second_moment, 1.0)], activation="sqrt", bias=epsilon)\n    inverse_root = builder.node([(root, 1.0)], activation="reciprocal")')
fault("EXPONENT_CLAMP = 2", "EXPONENT_CLAMP = 30.0", "EXPONENT_CLAMP = 2.0")
# ---- interpreter ----
fault("response ignored", "activation(bias + response * aggregated)", "activation(bias + aggregated)")
fault("constant node skips its activation", "values[node_key] = activation(torch.as_tensor(bias, dtype=torch.float32))",
      "values[node_key] = torch.as_tensor(bias, dtype=torch.float32)")
fault("disabled connections evaluated", "if connection.enabled and target in self.required:", "if target in self.required:")
fault("None gradient not handled", "            if gradient is None:\n                gradient = torch.zeros_like(parameter)\n", "")
fault("reset() does nothing", "    def reset(self) -> None:\n        self.state_by_parameter_name = {}\n        self.step_count = 0", "    def reset(self) -> None:\n        return None")
fault("loss and previous_loss swapped",
      'INPUT_KEY_BY_NAME["loss"]: loss,\n                INPUT_KEY_BY_NAME["previous_loss"]: previous_loss,',
      'INPUT_KEY_BY_NAME["loss"]: previous_loss,\n                INPUT_KEY_BY_NAME["previous_loss"]: loss,')
# ---- function sets ----
fault("max computes min", "total = torch.maximum(total, value)", "total = torch.minimum(total, value)")
fault("product truncated to two inputs", "    for value in values[1:]:\n        total = total * value", "    for value in values[1:2]:\n        total = total * value")
fault("abs is identity", "def abs_activation(value):\n    return torch.abs(value)", "def abs_activation(value):\n    return value")
fault("tanh is identity", "return torch.tanh(value)", "return value")
fault("clamp to [0, 1]", "torch.clamp(value, min=-1.0, max=1.0)", "torch.clamp(value, min=0.0, max=1.0)")
fault("log without floor", "torch.log(torch.abs(value) + RECIPROCAL_FLOOR)", "torch.log(torch.abs(value))")
fault("sqrt without abs", "torch.sqrt(torch.abs(value))", "torch.sqrt(value)")
fault("reciprocal loses sign", "sign = torch.where(value < 0, -torch.ones_like(value), torch.ones_like(value))", "sign = torch.ones_like(value)")
fault("reciprocal without floor", "magnitude = torch.clamp(torch.abs(value), min=RECIPROCAL_FLOOR)", "magnitude = torch.abs(value)")
fault("exp without clamp", "torch.exp(torch.clamp(value, min=-EXPONENT_CLAMP, max=EXPONENT_CLAMP))", "torch.exp(value)")
# ---- utilities ----
fault("scale_learning_rate scales every connection", 'for connection_key in getattr(genome, "learning_rate_connection_keys", []):', "for connection_key in genome.connections:")
fault("adamw decay edge not scaled",
      '        [],\n        learning_rate_inputs=[(direction, -learning_rate), ("parameter", -learning_rate * weight_decay)],',
      '        [("parameter", -learning_rate * weight_decay)],\n        learning_rate_inputs=[(direction, -learning_rate)],')
fault("rule_complexity counts disabled edges", "edge_count = sum(1 for source, target in enabled_connections(genome) if target in required)",
      "edge_count = sum(1 for source, target in genome.connections if target in required)")
fault("rule_complexity ignores hidden nodes", "return hidden_count + edge_count", "return edge_count")
fault("required_node_keys follows disabled edges", "list(OUTPUT_KEY_BY_NAME.values()), enabled_connections(genome)\n", "list(OUTPUT_KEY_BY_NAME.values()), list(genome.connections)\n")
fault("build_seed_genomes does not advance the node counter", "    genome_config.node_indexer = itertools.count(next(hidden_key_counter))\n", "")
fault("seeds share hidden keys", "        builder = _RuleBuilder(genome_config, first_genome_key + offset, hidden_key_counter)",
      "        builder = _RuleBuilder(genome_config, first_genome_key + offset, itertools.count(len(OUTPUT_NAMES)))")
fault("describe_update_rule drops the bias", 'body = f"{_format_number(node.bias)} + {body}" if terms else _format_number(node.bias)',
      "body = body if terms else _format_number(node.bias)")
# ---- weight mutation ----
fault("weight bounds ignored", "self.weight = max(config.weight_min_value, min(config.weight_max_value, weight))", "self.weight = weight")
fault("sign-flip probability 0.5", "SIGN_FLIP_PROBABILITY = 0.02", "SIGN_FLIP_PROBABILITY = 0.5")
fault("additive weight mutation", "                weight = weight * math.exp(gauss(0.0, self.LOG_SCALE_STDEV))\n            if random()",
      "                weight = weight + gauss(0.0, self.LOG_SCALE_STDEV)\n            if random()")
fault("weight never mutates", "if random() < config.weight_mutate_rate:", "if False:")


def run(directory, test_name):
    environment = dict(os.environ, PYTHONPATH=f"{directory}:{REPO}", PYTHONDONTWRITEBYTECODE="1")
    completed = subprocess.run(
        [PYTHON, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE", test_name],
        cwd=directory, env=environment, capture_output=True, text=True,
    )
    lines = [line for line in completed.stdout.strip().split("\n") if line.strip()]
    failed = sorted({line.split(" - ")[0].replace("FAILED ", "").replace("ERROR ", "").split("::", 1)[-1]
                     for line in lines if line.startswith(("FAILED", "ERROR"))})
    return completed.returncode, (lines[-1] if lines else completed.stderr[-300:]), failed


def main():
    first, last = int(sys.argv[1]), int(sys.argv[2])
    source = open(os.path.join(REPO, "update_rule_graph.py")).read()
    if len(sys.argv) > 3:
        test_text = open(sys.argv[3]).read()
        label = os.path.basename(sys.argv[3])
    else:
        test_text = "".join(open(os.path.join(REPO, "tests", "test_update_rule_graph.py")).readlines()[:169])
        label = "lines 1-169 of tests/test_update_rule_graph.py"
    undetected = []
    for index in range(first, last):
        directory = os.path.join(VERIFY, "mut", f"{label[:8].replace(' ', '_')}_{index}")
        shutil.rmtree(directory, ignore_errors=True)
        os.makedirs(directory)
        shutil.copy(os.path.join(REPO, "neat-config-update-rules"), directory)
        with open(os.path.join(directory, "test_scope.py"), "w") as handle:
            handle.write(test_text)
        if index < 0:
            name, patched = "UNMODIFIED", source
        else:
            name, old, new = F[index]
            if source.count(old) != 1:
                print(f"[{index:2d}] PATTERN OCCURS {source.count(old)} TIMES: {name}", flush=True)
                continue
            patched = source.replace(old, new)
        with open(os.path.join(directory, "update_rule_graph.py"), "w") as handle:
            handle.write(patched)
        code, summary, failed = run(directory, "test_scope.py")
        if code == 0:
            if index >= 0:
                undetected.append(name)
            print(f"[{index:2d}] passes        {name}   ({summary})", flush=True)
        else:
            print(f"[{index:2d}] DETECTED      {name}   <- {len(failed)} failing: {failed[:3]}   ({summary})", flush=True)
        shutil.rmtree(directory, ignore_errors=True)
    print(f"{len(undetected)} undetected in [{first}, {last}) with {label}: {undetected}")


if __name__ == "__main__":
    print(len(F), "faults defined") if len(sys.argv) < 2 else main()
