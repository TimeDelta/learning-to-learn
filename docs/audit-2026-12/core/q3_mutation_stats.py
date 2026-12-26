"""Q3 (measurement): what one mutation does to a tuned seed rule.

Two benchmarks:
  quadratic  the test suite's quadratic (tests/test_update_rule_graph._quadratic_loss), 30 steps,
             seeds tuned over evolve_update_rules.LEARNING_RATE_FACTORS on that quadratic;
  pipeline   evolve_update_rules.score_rule on RegressionTask problems (make_problems(n, 1000)), 30 steps,
             seeds tuned with evolve_update_rules.tune_seed_learning_rates (what evolve() starts from).

Two kinds of child:
  full       copy.deepcopy(seed).mutate(genome_config)  -- exactly how evolve() fills generation 0;
  <operator> exactly one forced application of one operator.

Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_mutation_stats.py \
        --benchmark quadratic --kind full --children 60 --output OUT.json
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core")
from common import make_config, quadratic_loss

import numpy as np
import torch

import update_rule_graph as urg
from evolve_update_rules import (
    LEARNING_RATE_FACTORS,
    make_problems,
    score_rule,
    structure_signature,
    tune_seed_learning_rates,
)

OPERATORS = [
    "add_node",
    "delete_node",
    "add_connection",
    "delete_connection",
    "weight",
    "enabled_flip",
    "bias",
    "activation",
    "aggregation",
]
SCALAR_INPUT_KEYS = {urg.INPUT_KEY_BY_NAME[name] for name in ("loss", "previous_loss", "step")}


# ---------------------------------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------------------------------
class QuadraticBenchmark:
    steps = 30

    def __init__(self):
        torch.manual_seed(0)
        self.initial_values = [torch.randn(3, 2), torch.randn(4)]

    def evaluate(self, genome, genome_config):
        optimizer = urg.UpdateRuleOptimizer(genome, genome_config)
        values = {f"p{index}": value.clone() for index, value in enumerate(self.initial_values)}
        previous_loss = torch.zeros(())
        losses = []
        finite = True
        for _ in range(self.steps):
            leaves = {name: value.clone().requires_grad_(True) for name, value in values.items()}
            loss = quadratic_loss(list(leaves.values()))
            if not math.isfinite(float(loss)):
                finite = False
                break
            losses.append(float(loss))
            gradients = torch.autograd.grad(loss, list(leaves.values()))
            values = optimizer.step(
                loss.detach(), previous_loss, [(name, leaf.detach()) for name, leaf in leaves.items()], gradients
            )
            previous_loss = loss.detach()
            if not all(bool(torch.isfinite(value).all()) for value in values.values()):
                finite = False
                break
        if not finite:
            return {"finite": False, "learns": False, "area": math.inf, "final": math.inf, "fingerprint": None}
        final_loss = float(quadratic_loss(list(values.values())))
        fingerprint = tuple(losses) + tuple(float(x) for value in values.values() for x in value.flatten())
        return {
            "finite": True,
            "learns": final_loss < losses[0],
            "area": float(np.mean(losses)) / losses[0],
            "final": final_loss / losses[0],
            "fingerprint": fingerprint,
        }

    def tune(self, genome_config):
        seeds = urg.build_seed_genomes(genome_config)
        tuned = {}
        for name, seed in seeds.items():
            results = {}
            for factor in LEARNING_RATE_FACTORS:
                outcome = self.evaluate(urg.scale_learning_rate(seed, factor), genome_config)
                results[factor] = outcome["area"] if outcome["learns"] else math.inf
            best = min(results, key=results.get)
            tuned[name] = urg.scale_learning_rate(seed, best)
        return tuned


class PipelineBenchmark:
    steps = 30

    def __init__(self, problem_count):
        self.problems = make_problems(problem_count, random_seed=1_000)

    def evaluate(self, genome, genome_config):
        score = score_rule(genome, genome_config, self.problems, self.steps)
        cap = math.log(1.0e3)
        finite = all(value < cap for value in score.per_problem_training_area_log_ratio) and bool(
            score.per_problem_training_area_log_ratio
        )
        return {
            "finite": finite,
            "learns": bool(score.valid),  # evolve_update_rules' own definition of a valid rule
            "area": score.training_area_log_ratio,
            "final": score.final_validation_log_ratio,
            "fingerprint": tuple(score.per_problem_training_area_log_ratio)
            + tuple(score.per_problem_final_validation_log_ratio),
        }

    def tune(self, genome_config):
        tuned, _ = tune_seed_learning_rates(genome_config, self.problems, self.steps, "training_area")
        return tuned


# ---------------------------------------------------------------------------------------------------
# Forced single operators
# ---------------------------------------------------------------------------------------------------
def genome_state(genome):
    nodes = {key: (node.bias, node.response, node.activation, node.aggregation) for key, node in genome.nodes.items()}
    connections = {key: (gene.weight, gene.enabled) for key, gene in genome.connections.items()}
    return nodes, connections


def diff_events(parent, child):
    """Name what changed between a parent and its child."""
    parent_nodes, parent_connections = genome_state(parent)
    child_nodes, child_connections = genome_state(child)
    events = set()
    added_nodes = set(child_nodes) - set(parent_nodes)
    removed_nodes = set(parent_nodes) - set(child_nodes)
    if added_nodes:
        events.add("add_node")
    if removed_nodes:
        events.add("delete_node")
    for key in set(child_connections) - set(parent_connections):
        if key[0] in added_nodes or key[1] in added_nodes:
            continue
        events.add("add_connection")
    for key in set(parent_connections) - set(child_connections):
        if key[0] in removed_nodes or key[1] in removed_nodes:
            continue
        events.add("delete_connection")
    split_edges = set()
    for node_key in added_nodes:
        sources = [key[0] for key in child_connections if key[1] == node_key]
        targets = [key[1] for key in child_connections if key[0] == node_key]
        for source in sources:
            for target in targets:
                split_edges.add((source, target))
    for key in set(parent_connections) & set(child_connections):
        if parent_connections[key][0] != child_connections[key][0]:
            events.add("weight")
        if parent_connections[key][1] != child_connections[key][1] and key not in split_edges:
            events.add("enabled_flip")
    for key in set(parent_nodes) & set(child_nodes):
        if parent_nodes[key][0] != child_nodes[key][0]:
            events.add("bias")
        if parent_nodes[key][2] != child_nodes[key][2]:
            events.add("activation")
        if parent_nodes[key][3] != child_nodes[key][3]:
            events.add("aggregation")
    return events


def apply_operator(child, operator, genome_config):
    """Apply one operator once. Returns a detail string (may be empty)."""
    detail = ""
    if operator == "add_node":
        before = {key: gene.enabled for key, gene in child.connections.items()}
        child.mutate_add_node(genome_config)
        split = [key for key, enabled in before.items() if enabled != child.connections[key].enabled]
        new_nodes = [key for key in child.nodes if all(key != k for k in before) and key >= len(urg.OUTPUT_NAMES)]
        if child.connections and not split:
            detail = "split a disabled edge"
        else:
            detail = "split an enabled edge"
    elif operator == "delete_node":
        child.mutate_delete_node(genome_config)
    elif operator == "add_connection":
        before = set(child.connections)
        child.mutate_add_connection(genome_config)
        added = set(child.connections) - before
        if added:
            (source, target), = added
            if source in SCALAR_INPUT_KEYS:
                source_kind = "scalar input (loss, previous_loss, step)"
            elif source < 0:
                source_kind = "tensor input (gradient, parameter, state)"
            elif source in urg.OUTPUT_KEY_BY_NAME.values():
                source_kind = "output node"
            else:
                source_kind = "hidden node"
            detail = f"{source_kind} -> {child.nodes[target].aggregation} node"
        else:
            detail = "no connection added"
    elif operator == "delete_connection":
        child.mutate_delete_connection()
    elif operator == "weight":
        if child.connections:
            gene = child.connections[random.choice(list(child.connections))]
            saved = (genome_config.weight_mutate_rate, genome_config.enabled_mutate_rate)
            genome_config.weight_mutate_rate, genome_config.enabled_mutate_rate = 1.0, 0.0
            try:
                gene.mutate(genome_config)
            finally:
                genome_config.weight_mutate_rate, genome_config.enabled_mutate_rate = saved
            detail = "learning-rate edge" if gene.key in getattr(child, "learning_rate_connection_keys", []) else "other edge"
    elif operator == "enabled_flip":
        if child.connections:
            gene = child.connections[random.choice(list(child.connections))]
            gene.enabled = not gene.enabled
    elif operator == "bias":
        node = child.nodes[random.choice(list(child.nodes))]
        node.bias = max(
            genome_config.bias_min_value,
            min(genome_config.bias_max_value, node.bias + random.gauss(0.0, genome_config.bias_mutate_power)),
        )
    elif operator == "activation":
        node = child.nodes[random.choice(list(child.nodes))]
        node.activation = random.choice([name for name in genome_config.activation_options if name != node.activation])
    elif operator == "aggregation":
        node = child.nodes[random.choice(list(child.nodes))]
        node.aggregation = random.choice(
            [name for name in genome_config.aggregation_options if name != node.aggregation]
        )
    else:
        raise ValueError(operator)
    return detail


def classify(parent_outcome, child_outcome):
    if not child_outcome["finite"]:
        return "non-finite"
    if child_outcome["fingerprint"] == parent_outcome["fingerprint"]:
        return "identical to parent"
    if not child_outcome["learns"]:
        return "does not learn"
    if child_outcome["area"] < parent_outcome["area"]:
        return "learns, better area than parent"
    return "learns, worse area than parent"


CLASSES = [
    "identical to parent",
    "learns, better area than parent",
    "learns, worse area than parent",
    "does not learn",
    "non-finite",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=("quadratic", "pipeline"), required=True)
    parser.add_argument("--kind", default="full", help="'full' or 'operators'")
    parser.add_argument("--children", type=int, default=60, help="children per seed (per operator)")
    parser.add_argument("--problems", type=int, default=8)
    parser.add_argument("--seeds", default=",".join(urg.SEED_RULES))
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tuned-cache", default="", help="pickle file for the tuned seeds (created when missing)")
    args = parser.parse_args()

    config = make_config()
    genome_config = config.genome_config
    benchmark = QuadraticBenchmark() if args.benchmark == "quadratic" else PipelineBenchmark(args.problems)
    start = time.perf_counter()
    import os
    import pickle

    if args.tuned_cache and os.path.exists(args.tuned_cache):
        urg.build_seed_genomes(genome_config)  # points genome_config.node_indexer past the seed keys
        with open(args.tuned_cache, "rb") as handle:
            tuned = pickle.load(handle)
    else:
        tuned = benchmark.tune(genome_config)
        if args.tuned_cache:
            with open(args.tuned_cache, "wb") as handle:
                pickle.dump(tuned, handle)
    parent_outcomes = {name: benchmark.evaluate(genome, genome_config) for name, genome in tuned.items()}
    print(f"tuned seeds on {args.benchmark} in {time.perf_counter() - start:.1f}s")
    for name, outcome in parent_outcomes.items():
        lr_keys = tuned[name].learning_rate_connection_keys
        print(
            f"  {name:10s} area={outcome['area']:.4f} final={outcome['final']:.4f} learns={outcome['learns']}"
            f" nodes={len(tuned[name].nodes)} connections={len(tuned[name].connections)}"
            f" lr-edge weights={[round(tuned[name].connections[key].weight, 6) for key in lr_keys]}"
        )

    random.seed(args.random_seed)
    records = []
    seed_names = [name for name in args.seeds.split(",") if name]
    operators = ["full"] if args.kind == "full" else OPERATORS
    start = time.perf_counter()
    for operator in operators:
        for name in seed_names:
            parent = tuned[name]
            parent_signature = structure_signature(parent)
            for _ in range(args.children):
                child = copy.deepcopy(parent)
                detail = ""
                if operator == "full":
                    child.mutate(genome_config)
                else:
                    detail = apply_operator(child, operator, genome_config)
                events = sorted(diff_events(parent, child))
                changed_genes = genome_state(parent) != genome_state(child)
                outcome = benchmark.evaluate(child, genome_config)
                records.append(
                    {
                        "operator": operator,
                        "seed": name,
                        "events": events,
                        "detail": detail,
                        "genes_changed": changed_genes,
                        "structure_changed": structure_signature(child) != parent_signature,
                        "class": classify(parent_outcomes[name], outcome),
                        "area": outcome["area"] if math.isfinite(outcome["area"]) else None,
                        "final": outcome["final"] if math.isfinite(outcome["final"]) else None,
                        "parent_area": parent_outcomes[name]["area"],
                        "parent_final": parent_outcomes[name]["final"],
                    }
                )
    print(f"evaluated {len(records)} children in {time.perf_counter() - start:.1f}s")
    with open(args.output, "w") as handle:
        json.dump({"arguments": vars(args), "records": records}, handle)


if __name__ == "__main__":
    main()
