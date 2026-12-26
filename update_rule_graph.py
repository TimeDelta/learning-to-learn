"""Optimizer update rules as NEAT graphs in which every graph is executable.

Why this module exists (measured on commit 15d6546, 24 December 2026, with
``scripts/diagnose_offspring_validity.py``): the TorchScript genomes of ``genome.py`` only run when they
carry a stored copy of a seed module. A child compiled from its genes goes through
``graph_builder.DynamicOptimizerModule``, which ignores node operations, so 0 of 26 seeds still update
parameters after an unmutated round trip through their genes and 0 of 520 mutated children do. That
script and those modules were removed with the TorchScript pipeline after commit 2066118 (tag
``legacy-torchscript-pipeline``).

Here the outer loop of an optimizer (take the gradient of the loss, visit every parameter tensor, keep
state between steps) is fixed, and only the per-parameter update rule is a graph. A node computes

    activation(bias + response * aggregation(weight_i * input_i))

which is the node of ``neat.DefaultGenome``, with tensors in place of floats. All aggregations are
commutative and all activations are unary, so an unordered set of weighted edges fully specifies the
computation: no argument order is lost, and every acyclic graph evaluates. Subtraction is a negative
weight, division is ``product`` with a ``reciprocal`` node, and a decay rate is an edge weight.

Input pins (``INPUT_NAMES``): the gradient and the parameter tensor, the scalar loss, previous loss and
step count, and ``STATE_SLOT_COUNT`` state tensors that persist between steps (zero at step 1).
Output pins (``OUTPUT_NAMES``): the update added to the parameter, and the next value of each state slot.
"""

from __future__ import annotations

import copy
import inspect
import itertools
import math
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import neat
import torch
from neat.genes import DefaultConnectionGene, DefaultNodeGene

STATE_SLOT_COUNT = 3
INPUT_NAMES: List[str] = ["gradient", "parameter", "loss", "previous_loss", "step"] + [
    f"state_{slot_index}" for slot_index in range(STATE_SLOT_COUNT)
]
OUTPUT_NAMES: List[str] = ["parameter_update"] + [f"next_state_{slot_index}" for slot_index in range(STATE_SLOT_COUNT)]
# neat-python's convention: input pins have keys -1, -2, ...; output pins have keys 0, 1, ...
INPUT_KEY_BY_NAME: Dict[str, int] = {name: -(index + 1) for index, name in enumerate(INPUT_NAMES)}
OUTPUT_KEY_BY_NAME: Dict[str, int] = {name: index for index, name in enumerate(OUTPUT_NAMES)}
INPUT_NAME_BY_KEY: Dict[int, str] = {key: name for name, key in INPUT_KEY_BY_NAME.items()}
PIN_NAME_BY_KEY: Dict[int, str] = {**INPUT_NAME_BY_KEY, **{key: name for name, key in OUTPUT_KEY_BY_NAME.items()}}
STATE_SLOT_BY_INPUT_KEY: Dict[int, int] = {
    INPUT_KEY_BY_NAME[f"state_{slot_index}"]: slot_index for slot_index in range(STATE_SLOT_COUNT)
}

# Name of the genome attribute that holds the factor set by scale_update.
UPDATE_SCALE_ATTRIBUTE = "update_scale"
RECIPROCAL_FLOOR = 1e-12
EXPONENT_CLAMP = 30.0


# --------------------------------------------------------------------------------------------------
# Tensor activation and aggregation functions
# --------------------------------------------------------------------------------------------------
def identity_activation(value):
    return value


def square_activation(value):
    return value * value


def sqrt_activation(value):
    return torch.sqrt(torch.abs(value))


def reciprocal_activation(value):
    """1 / value, with |value| floored at RECIPROCAL_FLOOR and zero treated as positive."""
    magnitude = torch.clamp(torch.abs(value), min=RECIPROCAL_FLOOR)
    sign = torch.where(value < 0, -torch.ones_like(value), torch.ones_like(value))
    return sign / magnitude


def sign_activation(value):
    return torch.sign(value)


def abs_activation(value):
    return torch.abs(value)


def exp_activation(value):
    return torch.exp(torch.clamp(value, min=-EXPONENT_CLAMP, max=EXPONENT_CLAMP))


def log_activation(value):
    return torch.log(torch.abs(value) + RECIPROCAL_FLOOR)


def tanh_activation(value):
    return torch.tanh(value)


def clamp_activation(value):
    return torch.clamp(value, min=-1.0, max=1.0)


ACTIVATION_FUNCTIONS: Dict[str, Callable] = {
    "identity": identity_activation,
    "square": square_activation,
    "sqrt": sqrt_activation,
    "reciprocal": reciprocal_activation,
    "sign": sign_activation,
    "abs": abs_activation,
    "exp": exp_activation,
    "log": log_activation,
    "tanh": tanh_activation,
    "clamp": clamp_activation,
}


def sum_aggregation(values):
    total = values[0]
    for value in values[1:]:
        total = total + value
    return total


def product_aggregation(values):
    total = values[0]
    for value in values[1:]:
        total = total * value
    return total


def max_aggregation(values):
    total = values[0]
    for value in values[1:]:
        total = torch.maximum(total, value)
    return total


def min_aggregation(values):
    total = values[0]
    for value in values[1:]:
        total = torch.minimum(total, value)
    return total


AGGREGATION_FUNCTIONS: Dict[str, Callable] = {
    "sum": sum_aggregation,
    "product": product_aggregation,
    "max": max_aggregation,
    "min": min_aggregation,
}


# --------------------------------------------------------------------------------------------------
# Genome
# --------------------------------------------------------------------------------------------------
class LogScaleConnectionGene(DefaultConnectionGene):
    """Connection whose weight mutates multiplicatively.

    Edge weights here span learning rates near 1e-3 and decay rates near 0.999. neat-python's additive
    Gaussian step cannot serve both: a step sized for one erases the other. A mutation multiplies the
    weight by exp(N(0, LOG_SCALE_STDEV)); a decay-like weight in (0.5, 1) is instead moved in the
    log-odds of (1 - weight), so 0.9 and 0.999 are both reachable; with probability
    SIGN_FLIP_PROBABILITY the sign flips.

    Mutation changes the weight only. Whether a connection is enabled changes when a node is added on it
    (it is disabled), when a new connection with the same ends is made (it is enabled again) and in crossover,
    which takes the flag, like the weight, from either parent when both have the connection
    (``neat.genes.BaseGene.crossover``).
    """

    LOG_SCALE_STDEV = 0.35
    SIGN_FLIP_PROBABILITY = 0.02

    def mutate(self, config):
        if random.random() < config.weight_mutate_rate:
            weight = float(self.weight)
            if 0.5 < weight < 1.0:
                complement = (1.0 - weight) * math.exp(random.gauss(0.0, self.LOG_SCALE_STDEV))
                weight = 1.0 - min(0.5, max(1e-6, complement))
            else:
                weight = weight * math.exp(random.gauss(0.0, self.LOG_SCALE_STDEV))
            if random.random() < self.SIGN_FLIP_PROBABILITY:
                weight = -weight
            self.weight = max(config.weight_min_value, min(config.weight_max_value, weight))


# Attributes that describe how a seed rule was built (build_seed_genomes and the tuning in
# evolve_update_rules.py set them). A genome that a mutation changed is no longer that seed, so the
# mutation removes them.
SEED_RECORD_ATTRIBUTES: Tuple[str, ...] = ("seed_name", "hyperparameters", "learning_rate_factor")


class UpdateRuleGenome(neat.DefaultGenome):
    """``neat.DefaultGenome`` with the tensor function sets and with at most one change per mutation besides
    weight changes.

    ``neat.DefaultGenome.mutate`` draws every structural operator, and every attribute of every gene,
    separately, so the number of changes grows with the size of a genome: 80 to 82% of the one-mutation
    children of the tuned Adam, AdamW and AdaBelief seeds carried a change other than a weight change. Here
    a mutation has two parts:

    1. every connection mutates its weight with probability ``weight_mutate_rate`` (LogScaleConnectionGene);
    2. then, with a probability equal to the sum of the settings named in ``SINGLE_CHANGE_SETTINGS``,
       exactly one other change is made. Its kind is drawn with probabilities proportional to those settings
       among the kinds that the genome allows (for example, a new aggregation needs a node with two or more
       inputs and a deletion of a node needs a hidden node).

    Every such change is made in the live part of the rule (``live_node_keys``), where it can change what
    the rule computes. A new connection gets a small weight, a random sign times 10 ** u with u uniform on
    ``NEW_CONNECTION_LOG10_MAGNITUDE_RANGE``, so that the child stays close to its parent. A node is added
    on an enabled connection only and passes on what the connection carried, so the rule computes what it
    computed before until a later change alters the node. With every setting but ``bias_mutate_rate`` at
    zero only weights and biases change: a search over constants.

    Crossover is the one of ``neat.DefaultGenome.configure_crossover``, which this class keeps: the child has
    the genes of the fitter parent, and a gene that both parents have takes each attribute from either parent
    with probability 1/2. At most one change besides weight changes is therefore a property of ``mutate``, not
    of a child of the reproduction (``neat.DefaultReproduction`` crosses two parents and then mutates the
    child). Crossover can change the enabled flag of a connection and the activation and aggregation of a node,
    so it can disable a connection that has no node on it or enable a split connection again next to the path
    that replaced it. That needs structural mutations: in a search over constants every genome keeps the graph
    of its seed rule with every connection enabled, two seed rules share no connection and no hidden node
    (``build_seed_genomes``) and the output nodes that they share are all the identity of a sum with response 1,
    so crossover there mixes only weights and biases.
    """

    # (setting that holds the probability, per mutation, of a change of this kind; name of the change)
    SINGLE_CHANGE_SETTINGS: Tuple[Tuple[str, str], ...] = (
        ("conn_add_prob", "add_connection"),
        ("node_add_prob", "add_node"),
        ("activation_mutate_rate", "change_activation"),
        ("aggregation_mutate_rate", "change_aggregation"),
        ("bias_mutate_rate", "change_bias"),
        ("conn_delete_prob", "delete_connection"),
        ("node_delete_prob", "delete_node"),
    )
    NEW_CONNECTION_LOG10_MAGNITUDE_RANGE: Tuple[float, float] = (-4.0, -2.0)

    @classmethod
    def parse_config(cls, param_dict):
        param_dict["node_gene_type"] = DefaultNodeGene
        param_dict["connection_gene_type"] = LogScaleConnectionGene
        genome_config = neat.genome.DefaultGenomeConfig(param_dict)
        register_tensor_functions(genome_config)
        probability_of_a_change = sum(
            float(getattr(genome_config, setting_name)) for setting_name, _ in cls.SINGLE_CHANGE_SETTINGS
        )
        if probability_of_a_change > 1.0:
            setting_names = ", ".join(setting_name for setting_name, _ in cls.SINGLE_CHANGE_SETTINGS)
            raise ValueError(
                f"{setting_names} are probabilities per mutation of changes that exclude each other; their sum"
                f" is {probability_of_a_change:g}, above 1"
            )
        return genome_config

    def mutate(self, config) -> Optional[str]:
        """Mutate the weights, then make at most one other change; return the name of that change or None."""
        weights_before = [connection.weight for connection in self.connections.values()]
        for connection in self.connections.values():
            connection.mutate(config)
        change_name = self._make_one_change(config)
        weights_changed = change_name is None and any(
            connection.weight != weight for connection, weight in zip(self.connections.values(), weights_before)
        )
        if change_name is not None or weights_changed:
            for attribute_name in SEED_RECORD_ATTRIBUTES:
                if hasattr(self, attribute_name):
                    delattr(self, attribute_name)
        return change_name

    def _make_one_change(self, config) -> Optional[str]:
        """With probability equal to the sum of the settings, make one change; return its name or None."""
        probability_by_change = {
            change_name: float(getattr(config, setting_name))
            for setting_name, change_name in self.SINGLE_CHANGE_SETTINGS
        }
        if random.random() >= sum(probability_by_change.values()):
            return None
        possible_changes = {name: probability for name, probability in probability_by_change.items() if probability > 0}
        while possible_changes:
            change_names = list(possible_changes)
            change_name = random.choices(change_names, weights=[possible_changes[name] for name in change_names])[0]
            if self._make_change(change_name, config):
                return change_name
            del possible_changes[change_name]  # the genome does not allow this kind of change
        return None

    def _make_change(self, change_name: str, config) -> bool:
        change_functions = {
            "add_connection": self.mutate_add_connection,
            "add_node": self.mutate_add_node,
            "change_activation": self.mutate_activation,
            "change_aggregation": self.mutate_aggregation,
            "change_bias": self.mutate_bias,
            "delete_connection": self.mutate_delete_connection,
            "delete_node": self.mutate_delete_node,
        }
        return change_functions[change_name](config)

    def _live_connection_keys(self) -> List[Tuple[int, int]]:
        """Enabled connections into live nodes, sorted."""
        incoming = live_incoming_connections(self)
        return sorted((source_key, target_key) for target_key in incoming for source_key, _ in incoming[target_key])

    def _descendant_keys(self, node_key: int) -> set:
        """Nodes that a path of connections, enabled or not, leads to from ``node_key``."""
        target_keys_by_source: Dict[int, List[int]] = {}
        for source_key, target_key in self.connections:
            target_keys_by_source.setdefault(source_key, []).append(target_key)
        descendants: set = set()
        frontier = [node_key]
        while frontier:
            for target_key in target_keys_by_source.get(frontier.pop(), []):
                if target_key not in descendants:
                    descendants.add(target_key)
                    frontier.append(target_key)
        return descendants

    def mutate_add_connection(self, config) -> bool:
        """Connect an input pin or a node to a live node with a small weight; False when no pair allows it.

        A pair qualifies when it has no enabled connection, when its two ends are not both outputs and when
        the connection closes no cycle among all connections, enabled or not. A disabled connection of the
        pair is enabled again with the new weight.
        """
        target_keys = sorted(live_node_keys(self))
        random.shuffle(target_keys)
        output_keys = set(config.output_keys)
        for target_key in target_keys:
            excluded_keys = self._descendant_keys(target_key) | {target_key}
            source_keys = [
                source_key
                for source_key in sorted(config.input_keys) + sorted(self.nodes)
                if source_key not in excluded_keys
                and not (source_key in output_keys and target_key in output_keys)
                and not (
                    (source_key, target_key) in self.connections and self.connections[(source_key, target_key)].enabled
                )
            ]
            if not source_keys:
                continue
            source_key = random.choice(source_keys)
            low, high = self.NEW_CONNECTION_LOG10_MAGNITUDE_RANGE
            weight = random.choice((-1.0, 1.0)) * 10.0 ** random.uniform(low, high)
            if (source_key, target_key) in self.connections:
                connection = self.connections[(source_key, target_key)]
                connection.weight, connection.enabled = weight, True
            else:
                connection = _new_connection_gene(config, (source_key, target_key))
                connection.weight, connection.enabled = weight, True
                self.connections[(source_key, target_key)] = connection
            return True
        return False

    def mutate_add_node(self, config) -> bool:
        """Put a new node on an enabled connection into a live node; False when there is no such connection.

        The connection is disabled and replaced by a connection of weight 1 into the new node and one with
        the old weight out of it. The new node is the identity of a sum with bias 0 and response 1, so the
        rule computes what it computed before. A disabled connection is never split. When a mutation disables
        a connection it puts a node on it, and splitting the connection again would add a second path next to
        the one that replaced it. A later deletion of that node, or a crossover, can leave a disabled connection
        with no node on it. A new connection with the same ends (``mutate_add_connection``) or a crossover (see
        the class docstring) can enable a split connection again, which can then be split a second time.
        """
        live_connection_keys = self._live_connection_keys()
        if not live_connection_keys:
            return False
        source_key, target_key = random.choice(live_connection_keys)
        split_connection = self.connections[(source_key, target_key)]
        new_node_key = unused_node_key(self, config)
        new_node = DefaultNodeGene(new_node_key)
        new_node.bias, new_node.response, new_node.activation, new_node.aggregation = 0.0, 1.0, "identity", "sum"
        self.nodes[new_node_key] = new_node
        split_connection.enabled = False
        for connection_key, weight in (
            ((source_key, new_node_key), 1.0),
            ((new_node_key, target_key), split_connection.weight),
        ):
            connection = _new_connection_gene(config, connection_key)
            connection.weight, connection.enabled = float(weight), True
            self.connections[connection_key] = connection
        return True

    def mutate_activation(self, config) -> bool:
        """Give one live node another activation function."""
        live_keys = sorted(live_node_keys(self))
        if not live_keys:
            return False
        node = self.nodes[random.choice(live_keys)]
        other_activations = [name for name in config.activation_options if name != node.activation]
        if not other_activations:
            return False
        node.activation = random.choice(other_activations)
        return True

    def mutate_aggregation(self, config) -> bool:
        """Give one live node with two or more inputs another aggregation; False when there is no such node."""
        incoming = live_incoming_connections(self)
        node_keys = sorted(node_key for node_key, node_inputs in incoming.items() if len(node_inputs) >= 2)
        if not node_keys:
            return False
        node = self.nodes[random.choice(node_keys)]
        other_aggregations = [name for name in config.aggregation_options if name != node.aggregation]
        if not other_aggregations:
            return False
        node.aggregation = random.choice(other_aggregations)
        return True

    def mutate_bias(self, config) -> bool:
        """Add a normal step of standard deviation ``bias_mutate_power`` to the bias of one live node, within
        the bias bounds of the config; False when the bias does not change."""
        live_keys = sorted(live_node_keys(self))
        if not live_keys:
            return False
        node = self.nodes[random.choice(live_keys)]
        new_bias = float(node.bias) + random.gauss(0.0, config.bias_mutate_power)
        new_bias = max(config.bias_min_value, min(config.bias_max_value, new_bias))
        bias_changed = new_bias != node.bias
        node.bias = new_bias
        return bias_changed

    def mutate_delete_connection(self, config=None) -> bool:
        """Remove one enabled connection into a live node; False when there is none."""
        live_connection_keys = self._live_connection_keys()
        if not live_connection_keys:
            return False
        del self.connections[random.choice(live_connection_keys)]
        return True

    def mutate_delete_node(self, config) -> bool:
        """Remove one live hidden node and all its connections; False when there is none."""
        hidden_keys = sorted(node_key for node_key in live_node_keys(self) if node_key not in PIN_NAME_BY_KEY)
        if not hidden_keys:
            return False
        deleted_key = random.choice(hidden_keys)
        for connection_key in [key for key in self.connections if deleted_key in key]:
            del self.connections[connection_key]
        del self.nodes[deleted_key]
        return True


def register_tensor_functions(genome_config) -> None:
    """Replace neat-python's float function sets with the tensor ones, in place."""
    genome_config.activation_defs.functions.clear()
    for name, function in ACTIVATION_FUNCTIONS.items():
        genome_config.activation_defs.add(name, function)
    genome_config.aggregation_function_defs.functions.clear()
    for name, function in AGGREGATION_FUNCTIONS.items():
        genome_config.aggregation_function_defs.add(name, function)


def enabled_connections(genome) -> List[Tuple[int, int]]:
    return [key for key, connection in genome.connections.items() if connection.enabled]


# --------------------------------------------------------------------------------------------------
# The live part of a rule
# --------------------------------------------------------------------------------------------------
def live_node_keys(genome) -> set:
    """Hidden and output nodes that can influence the parameter update at some step.

    A node is live when enabled connections lead from it to ``parameter_update``, directly or through a
    state slot: a live node that reads ``state_k`` makes ``next_state_k`` live. Nothing else can change a
    parameter: not a value written to a state slot that no live node reads, and not a node whose way to the
    update was deleted or disabled. Complexity, the interpreter, the printed formula, the content key of the
    score cache, the structure signature and the VAE graph format all describe the live part and nothing
    else.
    """
    source_keys_by_target: Dict[int, List[int]] = {}
    for source_key, target_key in enabled_connections(genome):
        source_keys_by_target.setdefault(target_key, []).append(source_key)
    live: set = set()
    frontier = [OUTPUT_KEY_BY_NAME["parameter_update"]]
    while frontier:
        node_key = frontier.pop()
        if node_key in live or node_key not in genome.nodes:
            continue
        live.add(node_key)
        for source_key in source_keys_by_target.get(node_key, []):
            if source_key in STATE_SLOT_BY_INPUT_KEY:
                frontier.append(OUTPUT_KEY_BY_NAME[f"next_state_{STATE_SLOT_BY_INPUT_KEY[source_key]}"])
            elif source_key >= 0:
                frontier.append(source_key)
    return live


# The name under which scripts/evaluate_latent_guidance.py still imports the node set of a rule.
required_node_keys = live_node_keys


def live_incoming_connections(genome) -> Dict[int, List[Tuple[int, float]]]:
    """For every live node, its enabled connections as (source key, weight), sorted by source key.

    The interpreter combines the inputs of a node in this order. Floating-point addition and multiplication
    depend on the order of their operands, so without a fixed order two genomes with the same nodes,
    connections and weights could compute different updates, depending on the order in which their
    connections were added.
    """
    live = live_node_keys(genome)
    incoming: Dict[int, List[Tuple[int, float]]] = {node_key: [] for node_key in live}
    for (source_key, target_key), connection in genome.connections.items():
        # A source is an input pin or, being connected to a live node, a live node itself; a connection
        # from a node that the genome does not hold is ignored.
        if connection.enabled and target_key in live and (source_key in live or source_key in INPUT_NAME_BY_KEY):
            incoming[target_key].append((source_key, float(connection.weight)))
    for node_inputs in incoming.values():
        node_inputs.sort()
    return incoming


def rule_complexity(genome) -> int:
    """Number of live hidden nodes plus number of enabled connections into live nodes."""
    incoming = live_incoming_connections(genome)
    hidden_count = sum(1 for node_key in incoming if node_key not in PIN_NAME_BY_KEY)
    return hidden_count + sum(len(node_inputs) for node_inputs in incoming.values())


def _zero_at_every_step(genome, incoming: Dict[int, List[Tuple[int, float]]]) -> Tuple[set, set]:
    """Live nodes whose value is zero at every step, and the state slots that hold zero at every step.

    A node is zero when its activation of its bias is zero and what it aggregates is zero: a sum, maximum or
    minimum of inputs that are all zero, a product with a zero input or no input at all. An input is zero
    when its weight is zero or its source is a zero node or a zero slot. A slot starts at zero; it stays zero
    when the output that writes it is zero as long as the zero slots are, or when that output is not live.
    The zero slots are the largest set with this property: start from all slots and remove the slots whose
    output is not zero until none is left to remove.
    """

    def activation_of_bias_is_zero(node) -> bool:
        activation = ACTIVATION_FUNCTIONS.get(node.activation)
        if activation is None:
            return False
        with torch.no_grad():
            return bool(activation(torch.tensor(float(node.bias), dtype=torch.float64)) == 0)

    def zero_nodes_if_these_slots_are_zero(zero_slots: set) -> set:
        node_is_zero: Dict[int, bool] = {}
        being_checked: set = set()

        def is_zero(node_key: int) -> bool:
            if node_key not in node_is_zero:
                if node_key in being_checked:
                    raise ValueError("update-rule graph contains a cycle")
                being_checked.add(node_key)
                node = genome.nodes[node_key]
                input_is_zero = [
                    weight == 0.0
                    or (source_key in STATE_SLOT_BY_INPUT_KEY and STATE_SLOT_BY_INPUT_KEY[source_key] in zero_slots)
                    or (source_key >= 0 and is_zero(source_key))
                    for source_key, weight in incoming[node_key]
                ]
                if not input_is_zero:
                    aggregate_is_zero = True
                elif node.aggregation == "product":
                    aggregate_is_zero = any(input_is_zero)
                elif node.aggregation in ("sum", "max", "min"):
                    aggregate_is_zero = all(input_is_zero)
                else:
                    aggregate_is_zero = False
                node_is_zero[node_key] = aggregate_is_zero and activation_of_bias_is_zero(node)
            return node_is_zero[node_key]

        return {node_key for node_key in incoming if is_zero(node_key)}

    zero_slots = set(range(STATE_SLOT_COUNT))
    while True:
        zero_nodes = zero_nodes_if_these_slots_are_zero(zero_slots)
        slots_still_zero = {
            slot
            for slot in zero_slots
            if OUTPUT_KEY_BY_NAME[f"next_state_{slot}"] not in incoming
            or OUTPUT_KEY_BY_NAME[f"next_state_{slot}"] in zero_nodes
        }
        if slots_still_zero == zero_slots:
            return zero_nodes, zero_slots
        zero_slots = slots_still_zero


def structure_signature(genome) -> Tuple:
    """What the live part of a rule computes, without node keys and without constants.

    Two rules have the same signature when they differ at most in weights, biases, responses, the keys of
    their hidden nodes, in nodes that only pass one value on and in inputs that are zero at every step. For
    each output in ``OUTPUT_NAMES`` order the signature holds a nested tuple of activations, aggregations and
    inputs, or None when no part of the update reads the output. These edits leave it unchanged because they
    cannot change the kind of function a rule computes:

    - an identity node with a single input is replaced by that input (splitting a connection adds such a
      node);
    - the aggregation of a node with fewer than two inputs is ignored;
    - a node without input is a constant whatever its activation;
    - an input that is zero at every step (a connection of weight zero, a node that is zero, a state slot
      that is never written or only ever written with zero; see ``_zero_at_every_step``) is left out of a
      sum and makes a product the constant activation(bias); among the inputs of a maximum or minimum it is
      a constant.

    A rule counts as a new structure when its signature differs from that of every seed rule. The signature
    is syntactic: it compares graphs, so rules with different signatures can still compute the same updates,
    for example a clamp of a value that never leaves [-1, 1].
    """
    incoming = live_incoming_connections(genome)
    update_key = OUTPUT_KEY_BY_NAME["parameter_update"]
    if update_key not in incoming:
        return tuple(None for _ in OUTPUT_NAMES)
    zero_nodes, zero_slots = _zero_at_every_step(genome, incoming)
    zero_input = ("constant",)

    def effective_sources(node_key: int) -> List[Optional[int]]:
        """The inputs of a node that the signature shows; None stands for an input that is always zero."""
        if node_key in zero_nodes:
            return []
        node = genome.nodes[node_key]
        sources: List[Optional[int]] = []
        for source_key, weight in incoming[node_key]:
            input_is_zero = (
                weight == 0.0
                or (source_key in STATE_SLOT_BY_INPUT_KEY and STATE_SLOT_BY_INPUT_KEY[source_key] in zero_slots)
                or source_key in zero_nodes
            )
            if not input_is_zero:
                sources.append(source_key)
            elif node.aggregation == "product":
                return []  # the product is zero, so the node is the constant activation(bias)
            elif node.aggregation != "sum":
                sources.append(None)
        return [] if all(source is None for source in sources) else sources

    description_by_node_key: Dict[int, Tuple] = {}
    being_described: set = set()
    read_slots: set = set()

    def describe_input(source_key: Optional[int]) -> Tuple:
        if source_key is None:
            return zero_input
        if source_key < 0:
            if source_key in STATE_SLOT_BY_INPUT_KEY:
                read_slots.add(STATE_SLOT_BY_INPUT_KEY[source_key])
            return ("input", PIN_NAME_BY_KEY[source_key])
        return describe(source_key)

    def describe(node_key: int) -> Tuple:
        if node_key not in description_by_node_key:
            if node_key in being_described:
                raise ValueError("update-rule graph contains a cycle")
            being_described.add(node_key)
            node = genome.nodes[node_key]
            source_keys = effective_sources(node_key)
            if not source_keys:
                description: Tuple = ("constant",)
            elif len(source_keys) == 1 and node.activation == "identity":
                description = describe_input(source_keys[0])
            else:
                aggregation = node.aggregation if len(source_keys) > 1 else ""
                source_descriptions = tuple(sorted(describe_input(source_key) for source_key in source_keys))
                description = (node.activation, aggregation, source_descriptions)
            description_by_node_key[node_key] = description
        return description_by_node_key[node_key]

    description_by_output = {"parameter_update": describe(update_key)}
    described_slots: set = set()
    while read_slots - described_slots:
        slot = min(read_slots - described_slots)
        described_slots.add(slot)
        description_by_output[f"next_state_{slot}"] = describe(OUTPUT_KEY_BY_NAME[f"next_state_{slot}"])
    return tuple(description_by_output.get(output_name) for output_name in OUTPUT_NAMES)


# --------------------------------------------------------------------------------------------------
# Interpreter
# --------------------------------------------------------------------------------------------------
class UpdateRuleOptimizer:
    """Runs one genome as an optimizer over a list of named parameter tensors.

    Only the live part of the genome is evaluated (``live_node_keys``). A state slot whose ``next_state``
    output is not live keeps its value, which is the zero it starts with. A live node without an enabled
    input is the constant ``activation(bias)``.

    The step count, the two losses and every constant are used with the data type and on the device of the
    parameter they update, so the new value of a parameter has the parameter's data type and device.

    As in ``torch.optim``, a parameter whose gradient is None is left alone: it is returned unchanged, its
    state slots keep their values and its step count does not advance. The ``step`` input of a parameter is
    the number of updates that parameter has received, this one included.
    """

    def __init__(self, genome, genome_config):
        if OUTPUT_KEY_BY_NAME["parameter_update"] not in genome.nodes:
            raise ValueError("the genome has no parameter_update node")
        incoming = live_incoming_connections(genome)
        self.evaluation_order = self._topological_order(incoming)
        self.node_specifications = []
        for node_key in self.evaluation_order:
            node = genome.nodes[node_key]
            self.node_specifications.append(
                (
                    node_key,
                    genome_config.activation_defs.get(node.activation),
                    genome_config.aggregation_function_defs.get(node.aggregation),
                    float(node.bias),
                    float(node.response),
                    incoming[node_key],
                )
            )
        self.update_scale = update_scale_of(genome)
        self.state_by_parameter_name: Dict[str, List[torch.Tensor]] = {}
        self.update_count_by_parameter_name: Dict[str, int] = {}

    @staticmethod
    def _topological_order(incoming: Dict[int, List[Tuple[int, float]]]) -> List[int]:
        order: List[int] = []
        visit_state: Dict[int, int] = {}

        def visit(node_key: int) -> None:
            if node_key < 0 or visit_state.get(node_key) == 2:
                return
            if visit_state.get(node_key) == 1:
                raise ValueError("update-rule graph contains a cycle")
            visit_state[node_key] = 1
            for source, _ in incoming.get(node_key, []):
                visit(source)
            visit_state[node_key] = 2
            order.append(node_key)

        for node_key in sorted(incoming):
            visit(node_key)
        return order

    def reset(self) -> None:
        self.state_by_parameter_name = {}
        self.update_count_by_parameter_name = {}

    def evaluate_graph(self, input_values: Dict[int, torch.Tensor]) -> Dict[int, torch.Tensor]:
        """Return the value of every live node, given the value of every input pin.

        A constant gets the data type and the device of the ``parameter`` input.
        """
        values = dict(input_values)
        parameter = input_values[INPUT_KEY_BY_NAME["parameter"]]
        for node_key, activation, aggregation, bias, response, node_inputs in self.node_specifications:
            if node_inputs:
                aggregated = aggregation([values[source] * weight for source, weight in node_inputs])
                values[node_key] = activation(bias + response * aggregated)
            else:
                values[node_key] = activation(torch.as_tensor(bias, dtype=parameter.dtype, device=parameter.device))
        return values

    @torch.no_grad()
    def step(
        self,
        loss: torch.Tensor,
        previous_loss: torch.Tensor,
        named_parameters: Sequence[Tuple[str, torch.Tensor]],
        gradients: Sequence[torch.Tensor | None],
    ) -> Dict[str, torch.Tensor]:
        """Return the new value of every parameter and advance the state slots of those with a gradient."""
        if len(named_parameters) != len(gradients):
            raise ValueError(f"{len(named_parameters)} parameters were given with {len(gradients)} gradients")
        new_parameters: Dict[str, torch.Tensor] = {}
        for (parameter_name, parameter), gradient in zip(named_parameters, gradients):
            if gradient is None:
                new_parameters[parameter_name] = parameter
                continue
            update_count = self.update_count_by_parameter_name.get(parameter_name, 0) + 1
            self.update_count_by_parameter_name[parameter_name] = update_count
            state = self.state_by_parameter_name.get(parameter_name)
            if state is None:
                state = [torch.zeros_like(parameter) for _ in range(STATE_SLOT_COUNT)]
            scalar_inputs = {"loss": loss, "previous_loss": previous_loss, "step": float(update_count)}
            input_values = {
                INPUT_KEY_BY_NAME[input_name]: torch.as_tensor(value, dtype=parameter.dtype, device=parameter.device)
                for input_name, value in scalar_inputs.items()
            }
            input_values[INPUT_KEY_BY_NAME["gradient"]] = gradient
            input_values[INPUT_KEY_BY_NAME["parameter"]] = parameter
            for slot_index in range(STATE_SLOT_COUNT):
                input_values[INPUT_KEY_BY_NAME[f"state_{slot_index}"]] = state[slot_index]
            values = self.evaluate_graph(input_values)

            update = values[OUTPUT_KEY_BY_NAME["parameter_update"]]
            if self.update_scale != 1.0:
                update = update * self.update_scale
            new_parameters[parameter_name] = parameter + update.expand_as(parameter)
            next_state = []
            for slot_index in range(STATE_SLOT_COUNT):
                slot_value = values.get(OUTPUT_KEY_BY_NAME[f"next_state_{slot_index}"])
                if slot_value is None:  # nothing live reads the slot, so nothing is written to it
                    slot_value = state[slot_index]
                next_state.append(slot_value.expand_as(parameter).clone())
            self.state_by_parameter_name[parameter_name] = next_state
        return new_parameters


# --------------------------------------------------------------------------------------------------
# Readable formulas
# --------------------------------------------------------------------------------------------------
# How tightly the outermost operation of a printed expression binds: a sum must be put in parentheses
# before it is multiplied, a product or a name must not.
_SUM_LEVEL, _PRODUCT_LEVEL, _ATOM_LEVEL = 1, 2, 3


def _format_number(value: float) -> str:
    """The shortest decimal that reads back as exactly this number; a whole number without a fraction."""
    value = float(value)
    if math.isfinite(value) and value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return repr(value)


def _in_parentheses_below(expression_text: str, level: int, required_level: int) -> str:
    return f"({expression_text})" if level < required_level else expression_text


def describe_update_rule(genome) -> str:
    """Return the live part of the rule as formulas that determine it, one line per live output.

    Reading the text. A line ``name = expression`` gives the value of a node at one step for one
    parameter tensor; all operations are elementwise. ``state_k`` is the value of state slot k before the
    step (zero at the first step) and ``next_state_k`` the value written to it; a slot without a line keeps
    its value. ``n<key>`` is a hidden node that is used more than once; its line stands before its first
    use. Numbers are printed with all digits needed to read them back exactly. ``a * b`` is the product
    aggregation and ``max(a, b)`` and ``min(a, b)`` are the elementwise maximum and minimum. The functions
    are those of ``ACTIVATION_FUNCTIONS``, which differ from the mathematical functions of the same name
    where those are undefined: ``sqrt(x)`` is the root of ``|x|``, ``log(x)`` is ``log(|x| + 1e-12)``,
    ``reciprocal(x)`` is ``1 / x`` with ``|x|`` raised to at least 1e-12 and zero taken as positive,
    ``exp(x)`` limits ``x`` to [-30, 30], ``clamp(x)`` limits ``x`` to [-1, 1] and ``square(x)`` is
    ``x * x``.

    An output without input is the constant ``activation(bias)`` and is printed as such, for example
    ``next_state_2 = exp(0.5)``. Outputs that are not live (``live_node_keys``) have no line.
    """
    incoming = live_incoming_connections(genome)
    use_count: Dict[int, int] = {}
    for node_inputs in incoming.values():
        for source_key, _ in node_inputs:
            use_count[source_key] = use_count.get(source_key, 0) + 1
    named_expressions: List[str] = []
    expression_by_node_key: Dict[int, Tuple[str, int]] = {}

    def expression(node_key: int) -> Tuple[str, int]:
        """The text of a node's value and the level of its outermost operation."""
        if node_key < 0:
            return PIN_NAME_BY_KEY[node_key], _ATOM_LEVEL
        if node_key in expression_by_node_key:
            return expression_by_node_key[node_key]
        node = genome.nodes[node_key]
        terms: List[Tuple[str, int]] = []
        for source_key, weight in incoming[node_key]:
            source_text, source_level = expression(source_key)
            if weight == 1.0:
                terms.append((source_text, source_level))
            else:
                factor_text = _in_parentheses_below(source_text, source_level, _PRODUCT_LEVEL)
                terms.append((f"{_format_number(weight)}*{factor_text}", _PRODUCT_LEVEL))
        if not terms:
            body_text, body_level = _format_number(node.bias), _ATOM_LEVEL
        else:
            if len(terms) == 1:  # one value is its own sum, product, maximum and minimum
                body_text, body_level = terms[0]
            elif node.aggregation == "sum":
                body_text, body_level = " + ".join(term_text for term_text, _ in terms), _SUM_LEVEL
            elif node.aggregation == "product":
                factors = [_in_parentheses_below(term_text, level, _PRODUCT_LEVEL) for term_text, level in terms]
                body_text, body_level = " * ".join(factors), _PRODUCT_LEVEL
            else:
                arguments = ", ".join(term_text for term_text, _ in terms)
                body_text, body_level = f"{node.aggregation}({arguments})", _ATOM_LEVEL
            if node.response != 1.0:
                scaled_text = _in_parentheses_below(body_text, body_level, _ATOM_LEVEL)
                body_text, body_level = f"{_format_number(node.response)}*{scaled_text}", _PRODUCT_LEVEL
            if node.bias != 0.0:
                body_text, body_level = f"{_format_number(node.bias)} + {body_text}", _SUM_LEVEL
        if node.activation != "identity":
            body_text, body_level = f"{node.activation}({body_text})", _ATOM_LEVEL
        if node_key not in PIN_NAME_BY_KEY and use_count.get(node_key, 0) > 1:
            node_name = f"n{node_key}"
            named_expressions.append(f"{node_name} = {body_text}")
            body_text, body_level = node_name, _ATOM_LEVEL
        expression_by_node_key[node_key] = (body_text, body_level)
        return body_text, body_level

    update_scale = update_scale_of(genome)
    output_lines = []
    for output_name, output_key in OUTPUT_KEY_BY_NAME.items():
        if output_key not in incoming:
            continue
        output_text, output_level = expression(output_key)
        if output_name == "parameter_update" and update_scale != 1.0:
            scaled_text = _in_parentheses_below(output_text, output_level, _ATOM_LEVEL)
            output_text = f"{_format_number(update_scale)}*{scaled_text}"
        output_lines.append(f"{output_name} = {output_text}")
    return "\n".join(named_expressions + output_lines)


# --------------------------------------------------------------------------------------------------
# Seed rules
# --------------------------------------------------------------------------------------------------
class _RuleBuilder:
    """Assembles one genome. Hidden node keys come from a counter shared by all seeds, so two seeds never
    share a hidden key and NEAT crossover never treats unrelated nodes as homologous.

    Every seed puts its learning rate into the weights of the connections into ``parameter_update``, which
    is the identity of a sum, so that ``scale_learning_rate`` changes the learning rate of a seed."""

    def __init__(self, genome_config, genome_key: int, hidden_key_counter):
        self.genome_config = genome_config
        self.hidden_key_counter = hidden_key_counter
        self.genome = UpdateRuleGenome(genome_key)
        for output_key in OUTPUT_KEY_BY_NAME.values():
            self._create_node(output_key, "identity", "sum", 0.0)

    def _create_node(self, node_key: int, activation: str, aggregation: str, bias: float) -> None:
        node = DefaultNodeGene(node_key)
        node.bias = float(bias)
        node.response = 1.0
        node.activation = activation
        node.aggregation = aggregation
        self.genome.nodes[node_key] = node

    def _connect(self, source, target_key: int, weight: float) -> None:
        source_key = INPUT_KEY_BY_NAME[source] if isinstance(source, str) else int(source)
        connection = _new_connection_gene(self.genome_config, (source_key, target_key))
        connection.weight = float(weight)
        connection.enabled = True
        self.genome.connections[(source_key, target_key)] = connection

    def node(self, inputs, activation: str = "identity", aggregation: str = "sum", bias: float = 0.0) -> int:
        node_key = next(self.hidden_key_counter)
        self._create_node(node_key, activation, aggregation, bias)
        for source, weight in inputs:
            self._connect(source, node_key, weight)
        return node_key

    def output(self, output_name: str, inputs) -> None:
        output_key = OUTPUT_KEY_BY_NAME[output_name]
        for source, weight in inputs:
            self._connect(source, output_key, weight)

    def finish(self):
        self.genome.fitness = None
        return self.genome


def _new_connection_gene(genome_config, key: Tuple[int, int]):
    """Create a connection gene on either neat-python API (with or without innovation numbers)."""
    try:
        return LogScaleConnectionGene(key)
    except TypeError:
        tracker = getattr(genome_config, "innovation_tracker", None)
        innovation = tracker.get_innovation_number(key[0], key[1]) if tracker is not None else 0
        return LogScaleConnectionGene(key, innovation=innovation)


def _bias_corrected(builder: _RuleBuilder, moment_key: int, decay: float) -> int:
    """moment / (1 - decay ** step), written as exp(step * ln(decay))."""
    decay_power = builder.node([("step", math.log(decay))], activation="exp")
    correction = builder.node([(decay_power, -1.0)], activation="reciprocal", bias=1.0)
    return builder.node([(moment_key, 1.0), (correction, 1.0)], aggregation="product")


def _sgd(builder: _RuleBuilder, learning_rate: float) -> None:
    builder.output("parameter_update", [("gradient", -learning_rate)])


def _sign_sgd(builder: _RuleBuilder, learning_rate: float) -> None:
    gradient_sign = builder.node([("gradient", 1.0)], activation="sign")
    builder.output("parameter_update", [(gradient_sign, -learning_rate)])


def _momentum(builder: _RuleBuilder, learning_rate: float, momentum: float = 0.9) -> None:
    velocity = builder.node([("state_0", momentum), ("gradient", 1.0)])
    builder.output("next_state_0", [(velocity, 1.0)])
    builder.output("parameter_update", [(velocity, -learning_rate)])


def _nesterov(builder: _RuleBuilder, learning_rate: float, momentum: float = 0.9) -> None:
    velocity = builder.node([("state_0", momentum), ("gradient", 1.0)])
    lookahead = builder.node([("gradient", 1.0), (velocity, momentum)])
    builder.output("next_state_0", [(velocity, 1.0)])
    builder.output("parameter_update", [(lookahead, -learning_rate)])


def _adagrad(builder: _RuleBuilder, learning_rate: float, epsilon: float = 1e-10) -> None:
    gradient_squared = builder.node([("gradient", 1.0)], activation="square")
    accumulator = builder.node([("state_1", 1.0), (gradient_squared, 1.0)])
    root = builder.node([(accumulator, 1.0)], activation="sqrt")
    inverse_root = builder.node([(root, 1.0)], activation="reciprocal", bias=epsilon)
    scaled_gradient = builder.node([("gradient", 1.0), (inverse_root, 1.0)], aggregation="product")
    builder.output("next_state_1", [(accumulator, 1.0)])
    builder.output("parameter_update", [(scaled_gradient, -learning_rate)])


def _rmsprop(builder: _RuleBuilder, learning_rate: float, decay: float = 0.99, epsilon: float = 1e-8) -> None:
    gradient_squared = builder.node([("gradient", 1.0)], activation="square")
    second_moment = builder.node([("state_1", decay), (gradient_squared, 1.0 - decay)])
    root = builder.node([(second_moment, 1.0)], activation="sqrt")
    inverse_root = builder.node([(root, 1.0)], activation="reciprocal", bias=epsilon)
    scaled_gradient = builder.node([("gradient", 1.0), (inverse_root, 1.0)], aggregation="product")
    builder.output("next_state_1", [(second_moment, 1.0)])
    builder.output("parameter_update", [(scaled_gradient, -learning_rate)])


def _adam_direction(builder: _RuleBuilder, beta1: float, beta2: float, epsilon: float, centered: bool) -> int:
    first_moment = builder.node([("state_0", beta1), ("gradient", 1.0 - beta1)])
    if centered:  # AdaBelief: second moment of (gradient - first moment), with epsilon added at every step
        deviation_squared = builder.node([("gradient", 1.0), (first_moment, -1.0)], activation="square")
        second_moment = builder.node([("state_1", beta2), (deviation_squared, 1.0 - beta2)], bias=epsilon)
    else:
        deviation_squared = builder.node([("gradient", 1.0)], activation="square")
        second_moment = builder.node([("state_1", beta2), (deviation_squared, 1.0 - beta2)])
    builder.output("next_state_0", [(first_moment, 1.0)])
    builder.output("next_state_1", [(second_moment, 1.0)])
    first_moment_corrected = _bias_corrected(builder, first_moment, beta1)
    second_moment_corrected = _bias_corrected(builder, second_moment, beta2)
    root = builder.node([(second_moment_corrected, 1.0)], activation="sqrt")
    inverse_root = builder.node([(root, 1.0)], activation="reciprocal", bias=epsilon)
    return builder.node([(first_moment_corrected, 1.0), (inverse_root, 1.0)], aggregation="product")


def _adam(
    builder: _RuleBuilder, learning_rate: float, beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8
) -> None:
    direction = _adam_direction(builder, beta1, beta2, epsilon, centered=False)
    builder.output("parameter_update", [(direction, -learning_rate)])


def _adamw(
    builder: _RuleBuilder,
    learning_rate: float,
    weight_decay: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.999,
    epsilon: float = 1e-8,
) -> None:
    direction = _adam_direction(builder, beta1, beta2, epsilon, centered=False)
    builder.output("parameter_update", [(direction, -learning_rate), ("parameter", -learning_rate * weight_decay)])


def _adabelief(
    builder: _RuleBuilder, learning_rate: float, beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-16
) -> None:
    """Algorithm 2 of Zhuang, Tang, Ding, Tatikonda, Dvornek, Papademetris and Duncan (2020), "AdaBelief
    Optimizer: Adapting Stepsizes by the Belief in Observed Gradients", Advances in Neural Information
    Processing Systems 33 (NeurIPS 2020), 18795-18806, arXiv:2010.07468:

        m_t = beta1 * m_(t-1) + (1 - beta1) * g_t
        s_t = beta2 * s_(t-1) + (1 - beta2) * (g_t - m_t) ** 2 + epsilon
        update = -learning_rate * (m_t / (1 - beta1 ** t)) / (sqrt(s_t / (1 - beta2 ** t)) + epsilon)

    Unlike in Adam, epsilon is also added to the second moment at every step, which keeps the root of the
    bias-corrected second moment at or above sqrt(epsilon / (1 - beta2)). As this epsilon is added to a
    squared quantity, the default is 1e-16 and not Adam's 1e-8: with beta2 = 0.999, 1e-8 would keep that root
    above 3.2e-3 and so shorten the steps wherever the gradient deviates from its mean by less than that.
    """
    direction = _adam_direction(builder, beta1, beta2, epsilon, centered=True)
    builder.output("parameter_update", [(direction, -learning_rate)])


def _lion(builder: _RuleBuilder, learning_rate: float, beta1: float = 0.9, beta2: float = 0.99) -> None:
    interpolation = builder.node([("state_0", beta1), ("gradient", 1.0 - beta1)], activation="sign")
    momentum = builder.node([("state_0", beta2), ("gradient", 1.0 - beta2)])
    builder.output("next_state_0", [(momentum, 1.0)])
    builder.output("parameter_update", [(interpolation, -learning_rate)])


# name -> (builder function, default learning rate)
#
# The seeds are these forms of the published rules (tests/test_update_rule_seeds.py compares each with
# torch.optim or with its update equations at every step):
#   sgd, momentum, nesterov  torch.optim.SGD; momentum and nesterov without dampening
#   sign_sgd                 parameter - learning_rate * sign(gradient)
#   adagrad                  torch.optim.Adagrad without learning-rate decay; epsilon is added to the root
#   rmsprop                  torch.optim.RMSprop: no momentum, not centered, epsilon added to the root
#   adam, adamw              torch.optim.Adam and torch.optim.AdamW; AdamW's decay is multiplied by the
#                            learning rate
#   adabelief                Algorithm 2 of the AdaBelief paper (see _adabelief)
#   lion                     Lion without weight decay
SEED_RULES: Dict[str, Tuple[Callable, float]] = {
    "sgd": (_sgd, 0.1),
    "sign_sgd": (_sign_sgd, 0.01),
    "momentum": (_momentum, 0.01),
    "nesterov": (_nesterov, 0.01),
    "adagrad": (_adagrad, 0.01),
    "rmsprop": (_rmsprop, 0.01),
    "adam": (_adam, 0.001),
    "adamw": (_adamw, 0.001),
    "adabelief": (_adabelief, 0.001),
    "lion": (_lion, 0.0001),
}


# Ranges over which a hyperparameter search may vary each seed's own hyperparameters (the learning rate is
# drawn separately, around its tuned value). ("log", low, high): the value is drawn log-uniformly from
# [low, high]. ("one_minus_log", low, high): 1 - value is drawn log-uniformly from [low, high], which suits
# decay rates close to 1 such as 0.9 and 0.999.
SEED_HYPERPARAMETER_RANGES: Dict[str, Dict[str, Tuple[str, float, float]]] = {
    "sgd": {},
    "sign_sgd": {},
    "momentum": {"momentum": ("one_minus_log", 1e-3, 0.5)},
    "nesterov": {"momentum": ("one_minus_log", 1e-3, 0.5)},
    "adagrad": {"epsilon": ("log", 1e-10, 1e-1)},
    "rmsprop": {"decay": ("one_minus_log", 1e-4, 0.5), "epsilon": ("log", 1e-10, 1e-1)},
    "adam": {
        "beta1": ("one_minus_log", 1e-2, 0.9),
        "beta2": ("one_minus_log", 5e-4, 0.5),
        "epsilon": ("log", 1e-10, 1e-1),
    },
    "adamw": {
        "beta1": ("one_minus_log", 1e-2, 0.9),
        "beta2": ("one_minus_log", 5e-4, 0.5),
        "epsilon": ("log", 1e-10, 1e-1),
        "weight_decay": ("log", 1e-4, 1.0),
    },
    "adabelief": {
        "beta1": ("one_minus_log", 1e-2, 0.9),
        "beta2": ("one_minus_log", 5e-4, 0.5),
        # AdaBelief adds epsilon to the second moment, a squared quantity, so its range is the square of
        # Adam's range.
        "epsilon": ("log", 1e-20, 1e-2),
    },
    "lion": {"beta1": ("one_minus_log", 1e-2, 0.9), "beta2": ("one_minus_log", 1e-3, 0.5)},
}
HYPERPARAMETER_SCALES = ("log", "one_minus_log")


def sample_seed_hyperparameters(seed_name: str, random_generator) -> Dict[str, float]:
    """Draw one value for every hyperparameter of ``seed_name`` from ``SEED_HYPERPARAMETER_RANGES``.

    ``random_generator`` is a ``random.Random``.
    """
    if seed_name not in SEED_HYPERPARAMETER_RANGES:
        raise ValueError(f"unknown seed rule {seed_name!r}; the seed rules are {', '.join(SEED_RULES)}")
    hyperparameters: Dict[str, float] = {}
    for hyperparameter_name, (scale, low, high) in SEED_HYPERPARAMETER_RANGES[seed_name].items():
        if scale not in HYPERPARAMETER_SCALES:
            raise ValueError(
                f"the range of {hyperparameter_name!r} of {seed_name!r} has the unknown scale {scale!r}"
                f" (known: {', '.join(HYPERPARAMETER_SCALES)})"
            )
        drawn_value = math.exp(random_generator.uniform(math.log(low), math.log(high)))
        hyperparameters[hyperparameter_name] = 1.0 - drawn_value if scale == "one_minus_log" else drawn_value
    return hyperparameters


def _default_hyperparameters(build_rule: Callable) -> Dict[str, float]:
    """The keyword arguments of a seed's builder that have a default, with their defaults."""
    return {
        name: parameter.default
        for name, parameter in inspect.signature(build_rule).parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }


def build_seed_genomes(
    genome_config,
    first_genome_key: int = 0,
    learning_rates: Optional[Dict[str, float]] = None,
    hyperparameters: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, UpdateRuleGenome]:
    """Return one genome per entry of SEED_RULES and move the config's node counter past their keys.

    ``learning_rates[name]`` replaces the default learning rate of a seed and ``hyperparameters[name]``
    its other hyperparameters (keyword arguments of the seed's builder). The node keys of a seed do not
    depend on these values, so a seed keeps its keys however its constants are set. A name that is not a
    seed rule is an error. Every genome records all its hyperparameters, defaults included, in
    ``genome.hyperparameters``.
    """
    for argument_name, values_by_seed_name in (
        ("learning_rates", learning_rates),
        ("hyperparameters", hyperparameters),
    ):
        unknown_names = sorted(set(values_by_seed_name or {}) - set(SEED_RULES))
        if unknown_names:
            raise ValueError(
                f"{argument_name} names {', '.join(map(repr, unknown_names))}, which are not seed rules"
                f" (the seed rules are {', '.join(SEED_RULES)})"
            )
    hidden_key_counter = itertools.count(len(OUTPUT_NAMES))
    genomes: Dict[str, UpdateRuleGenome] = {}
    for offset, (name, (build_rule, default_learning_rate)) in enumerate(SEED_RULES.items()):
        builder = _RuleBuilder(genome_config, first_genome_key + offset, hidden_key_counter)
        learning_rate = (learning_rates or {}).get(name, default_learning_rate)
        seed_hyperparameters = dict((hyperparameters or {}).get(name, {}))
        build_rule(builder, learning_rate, **seed_hyperparameters)
        genome = builder.finish()
        genome.seed_name = name
        genome.hyperparameters = {
            "learning_rate": float(learning_rate),
            **_default_hyperparameters(build_rule),
            **seed_hyperparameters,
        }
        genomes[name] = genome
    # The counter never moves backwards: nodes that were added to other genomes since an earlier call keep
    # keys that no later node gets.
    next_free_node_key = next(hidden_key_counter)
    earlier_node_indexer = getattr(genome_config, "node_indexer", None)
    if earlier_node_indexer is not None:
        next_free_node_key = max(next_free_node_key, next(earlier_node_indexer))
    genome_config.node_indexer = itertools.count(next_free_node_key)
    return genomes


def unused_node_key(genome, genome_config) -> int:
    """The next key of the config's node counter that ``genome`` does not use yet."""
    if genome_config.node_indexer is None:
        genome_config.node_indexer = itertools.count(max(list(genome.nodes) + [len(OUTPUT_NAMES) - 1]) + 1)
    node_key = next(genome_config.node_indexer)
    while node_key in genome.nodes:
        node_key = next(genome_config.node_indexer)
    return node_key


def scale_learning_rate(genome, factor: float, genome_config=None):
    """Return a copy of any genome whose parameter update is ``factor`` times larger, through its genes.

    When ``parameter_update`` is the identity of a sum and no connection leaves it, its bias and the weights
    of all its incoming connections are multiplied by ``factor``. A seed is built that way, with its learning
    rate in those weights, so a scaled seed is the seed with ``factor`` times its learning rate. Otherwise
    the node's activation, aggregation, bias, response and incoming connections move to a new hidden node.
    The connections that left ``parameter_update`` leave that node instead, and ``parameter_update`` becomes
    the identity of the new node times ``factor``. This needs ``genome_config``, whose node counter gives
    the key of the new node. Either way every update is ``factor`` times the update of the original rule at
    every step, and every state slot is written as before.

    Unlike with ``scale_update`` the factor is part of the graph, so mutation can change it and crossover
    passes it on. A recorded learning rate (``genome.hyperparameters["learning_rate"]``) is multiplied too.
    """
    scaled = copy.deepcopy(genome)
    update_key = OUTPUT_KEY_BY_NAME["parameter_update"]
    if update_key not in scaled.nodes:
        raise ValueError("the genome has no parameter_update node")
    update_node = scaled.nodes[update_key]
    incoming_keys = [connection_key for connection_key in scaled.connections if connection_key[1] == update_key]
    outgoing_keys = [connection_key for connection_key in scaled.connections if connection_key[0] == update_key]
    if update_node.activation == "identity" and update_node.aggregation == "sum" and not outgoing_keys:
        update_node.bias = float(update_node.bias) * factor
        for connection_key in incoming_keys:
            scaled.connections[connection_key].weight = float(scaled.connections[connection_key].weight) * factor
    else:
        if genome_config is None:
            raise ValueError(
                "parameter_update is not the identity of a sum, or a connection leaves it: scaling it needs a new"
                " node, whose key comes from the genome config"
            )
        function_node_key = unused_node_key(scaled, genome_config)
        function_node = copy.deepcopy(update_node)
        function_node.key = function_node_key
        scaled.nodes[function_node_key] = function_node
        for source_key, _ in incoming_keys:
            _move_connection(scaled, (source_key, update_key), (source_key, function_node_key))
        for _, target_key in outgoing_keys:
            _move_connection(scaled, (update_key, target_key), (function_node_key, target_key))
        update_node.activation, update_node.aggregation = "identity", "sum"
        update_node.bias, update_node.response = 0.0, 1.0
        factor_connection = _new_connection_gene(genome_config, (function_node_key, update_key))
        factor_connection.weight, factor_connection.enabled = float(factor), True
        scaled.connections[(function_node_key, update_key)] = factor_connection
    if "learning_rate" in getattr(scaled, "hyperparameters", {}):
        scaled.hyperparameters = {**scaled.hyperparameters}
        scaled.hyperparameters["learning_rate"] = scaled.hyperparameters["learning_rate"] * factor
    return scaled


def _move_connection(genome, old_key: Tuple[int, int], new_key: Tuple[int, int]) -> None:
    connection = genome.connections.pop(old_key)
    connection.key = new_key
    genome.connections[new_key] = connection


def update_scale_of(genome) -> float:
    """The factor the interpreter multiplies a genome's parameter update by (1 unless ``scale_update`` set it)."""
    return float(getattr(genome, UPDATE_SCALE_ATTRIBUTE, 1.0))


def scale_update(genome, factor: float):
    """Return a copy of any genome whose parameter update is multiplied by ``factor``, outside its genes.

    The factor is stored on the genome, outside the graph: mutation does not change it, crossover does not
    pass it on and the graph format of the VAE bridge does not hold it. It changes no gene, so it suits a
    rule that is retuned after the search. For a seed it gives the same steps as ``scale_learning_rate``, up
    to rounding.
    """
    scaled = copy.deepcopy(genome)
    setattr(scaled, UPDATE_SCALE_ATTRIBUTE, update_scale_of(genome) * float(factor))
    return scaled
