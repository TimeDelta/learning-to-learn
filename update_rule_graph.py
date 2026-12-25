"""Optimizer update rules as NEAT graphs in which every graph is executable.

Why this module exists (measured on commit 15d6546, 24 December 2026, with
``scripts/diagnose_offspring_validity.py``): the TorchScript genomes of ``genome.py`` only run when they
carry a stored copy of a seed module. A child compiled from its genes goes through
``graph_builder.DynamicOptimizerModule``, which ignores node operations, so 0 of 26 seeds still update
parameters after an unmutated round trip through their genes and 0 of 520 mutated children do.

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
import itertools
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import neat
import torch
from neat.genes import DefaultConnectionGene, DefaultNodeGene
from neat.graphs import required_for_output

STATE_SLOT_COUNT = 3
INPUT_NAMES: List[str] = ["gradient", "parameter", "loss", "previous_loss", "step"] + [
    f"state_{slot_index}" for slot_index in range(STATE_SLOT_COUNT)
]
OUTPUT_NAMES: List[str] = ["parameter_update"] + [f"next_state_{slot_index}" for slot_index in range(STATE_SLOT_COUNT)]
# neat-python's convention: input pins have keys -1, -2, ...; output pins have keys 0, 1, ...
INPUT_KEY_BY_NAME: Dict[str, int] = {name: -(index + 1) for index, name in enumerate(INPUT_NAMES)}
OUTPUT_KEY_BY_NAME: Dict[str, int] = {name: index for index, name in enumerate(OUTPUT_NAMES)}
PIN_NAME_BY_KEY: Dict[int, str] = {
    **{key: name for name, key in INPUT_KEY_BY_NAME.items()},
    **{key: name for name, key in OUTPUT_KEY_BY_NAME.items()},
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
    """

    LOG_SCALE_STDEV = 0.35
    SIGN_FLIP_PROBABILITY = 0.02

    def mutate(self, config):
        from random import gauss, random

        if random() < config.weight_mutate_rate:
            weight = float(self.weight)
            if 0.5 < weight < 1.0:
                complement = (1.0 - weight) * math.exp(gauss(0.0, self.LOG_SCALE_STDEV))
                weight = 1.0 - min(0.5, max(1e-6, complement))
            else:
                weight = weight * math.exp(gauss(0.0, self.LOG_SCALE_STDEV))
            if random() < self.SIGN_FLIP_PROBABILITY:
                weight = -weight
            self.weight = max(config.weight_min_value, min(config.weight_max_value, weight))
        if random() < config.enabled_mutate_rate:
            self.enabled = random() < 0.5


class UpdateRuleGenome(neat.DefaultGenome):
    """``neat.DefaultGenome`` with log-scale weight mutation and the tensor function sets."""

    @classmethod
    def parse_config(cls, param_dict):
        param_dict["node_gene_type"] = DefaultNodeGene
        param_dict["connection_gene_type"] = LogScaleConnectionGene
        genome_config = neat.genome.DefaultGenomeConfig(param_dict)
        register_tensor_functions(genome_config)
        return genome_config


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


def required_node_keys(genome) -> set:
    """Hidden and output nodes that can influence an output pin."""
    return required_for_output(
        list(INPUT_KEY_BY_NAME.values()), list(OUTPUT_KEY_BY_NAME.values()), enabled_connections(genome)
    )


def rule_complexity(genome) -> int:
    """Nodes that influence an output, plus the enabled edges among those nodes and the input pins."""
    required = required_node_keys(genome)
    edge_count = sum(1 for source, target in enabled_connections(genome) if target in required)
    hidden_count = sum(1 for key in required if key not in PIN_NAME_BY_KEY)
    return hidden_count + edge_count


# --------------------------------------------------------------------------------------------------
# Interpreter
# --------------------------------------------------------------------------------------------------
class UpdateRuleOptimizer:
    """Runs one genome as an optimizer over a list of named parameter tensors."""

    def __init__(self, genome, genome_config):
        self.required = required_node_keys(genome)
        incoming: Dict[int, List[Tuple[int, float]]] = {key: [] for key in self.required}
        for (source, target), connection in genome.connections.items():
            if connection.enabled and target in self.required:
                if source in self.required or source in PIN_NAME_BY_KEY and source < 0:
                    incoming[target].append((source, float(connection.weight)))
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
        self.update_scale = float(getattr(genome, UPDATE_SCALE_ATTRIBUTE, 1.0))
        self.state_by_parameter_name: Dict[str, List[torch.Tensor]] = {}
        self.step_count = 0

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
        self.step_count = 0

    def evaluate_graph(self, input_values: Dict[int, torch.Tensor]) -> Dict[int, torch.Tensor]:
        """Return the value of every required node, given the value of every input pin."""
        values = dict(input_values)
        for node_key, activation, aggregation, bias, response, node_inputs in self.node_specifications:
            if node_inputs:
                aggregated = aggregation([values[source] * weight for source, weight in node_inputs])
                values[node_key] = activation(bias + response * aggregated)
            else:
                # A node with no enabled input is the constant activation(bias).
                values[node_key] = activation(torch.as_tensor(bias, dtype=torch.float32))
        return values

    @torch.no_grad()
    def step(
        self,
        loss: torch.Tensor,
        previous_loss: torch.Tensor,
        named_parameters: Sequence[Tuple[str, torch.Tensor]],
        gradients: Sequence[torch.Tensor | None],
    ) -> Dict[str, torch.Tensor]:
        """Return the new value of every parameter and advance the state slots by one step."""
        self.step_count += 1
        step_value = torch.tensor(float(self.step_count))
        new_parameters: Dict[str, torch.Tensor] = {}
        for (parameter_name, parameter), gradient in zip(named_parameters, gradients):
            if gradient is None:
                gradient = torch.zeros_like(parameter)
            state = self.state_by_parameter_name.get(parameter_name)
            if state is None:
                state = [torch.zeros_like(parameter) for _ in range(STATE_SLOT_COUNT)]
            input_values = {
                INPUT_KEY_BY_NAME["gradient"]: gradient,
                INPUT_KEY_BY_NAME["parameter"]: parameter,
                INPUT_KEY_BY_NAME["loss"]: loss,
                INPUT_KEY_BY_NAME["previous_loss"]: previous_loss,
                INPUT_KEY_BY_NAME["step"]: step_value,
            }
            for slot_index in range(STATE_SLOT_COUNT):
                input_values[INPUT_KEY_BY_NAME[f"state_{slot_index}"]] = state[slot_index]
            values = self.evaluate_graph(input_values)

            update = values.get(OUTPUT_KEY_BY_NAME["parameter_update"])
            if update is None:
                update = torch.zeros_like(parameter)
            if self.update_scale != 1.0:
                update = update * self.update_scale
            new_parameters[parameter_name] = parameter + update.expand_as(parameter)
            next_state = []
            for slot_index in range(STATE_SLOT_COUNT):
                slot_value = values.get(OUTPUT_KEY_BY_NAME[f"next_state_{slot_index}"])
                if slot_value is None:
                    slot_value = state[slot_index]
                next_state.append(slot_value.expand_as(parameter).clone())
            self.state_by_parameter_name[parameter_name] = next_state
        return new_parameters


# --------------------------------------------------------------------------------------------------
# Readable formulas
# --------------------------------------------------------------------------------------------------
def _format_number(value: float) -> str:
    return f"{value:.4g}"


def describe_update_rule(genome) -> str:
    """Return the rule as one line per output pin that has an enabled input, in infix notation."""
    required = required_node_keys(genome)
    incoming: Dict[int, List[Tuple[int, float]]] = {key: [] for key in required}
    for (source, target), connection in genome.connections.items():
        if connection.enabled and target in required:
            incoming[target].append((source, float(connection.weight)))
    use_count: Dict[int, int] = {}
    for node_inputs in incoming.values():
        for source, _ in node_inputs:
            use_count[source] = use_count.get(source, 0) + 1
    named_expressions: List[str] = []
    expression_cache: Dict[int, str] = {}

    def expression(node_key: int) -> str:
        if node_key < 0:
            return PIN_NAME_BY_KEY[node_key]
        if node_key in expression_cache:
            return expression_cache[node_key]
        node = genome.nodes[node_key]
        terms = []
        for source, weight in sorted(incoming.get(node_key, [])):
            source_text = expression(source)
            if weight == 1.0:
                terms.append(source_text)
            else:
                terms.append(f"{_format_number(weight)}*{source_text}")
        joiner = {"sum": " + ", "product": " * "}.get(node.aggregation)
        if not terms:
            body = ""
        elif joiner is not None:
            body = joiner.join(terms)
        else:
            body = f"{node.aggregation}({', '.join(terms)})"
        if terms and node.response != 1.0:
            body = f"{_format_number(node.response)}*({body})"
        if node.bias != 0.0 or not terms:
            body = f"{_format_number(node.bias)} + {body}" if terms else _format_number(node.bias)
        text = body if node.activation == "identity" else f"{node.activation}({body})"
        is_shared_hidden_node = node_key not in PIN_NAME_BY_KEY and use_count.get(node_key, 0) > 1
        if is_shared_hidden_node:
            name = f"n{node_key}"
            named_expressions.append(f"{name} = {text}")
            text = name
        elif node.activation == "identity" and len(terms) > 1:
            text = f"({text})"
        expression_cache[node_key] = text
        return text

    update_scale = float(getattr(genome, UPDATE_SCALE_ATTRIBUTE, 1.0))
    output_lines = []
    for output_name, output_key in OUTPUT_KEY_BY_NAME.items():
        if incoming.get(output_key):
            output_text = expression(output_key)
            if output_name == "parameter_update" and update_scale != 1.0:
                output_text = f"{_format_number(update_scale)}*({output_text})"
            output_lines.append(f"{output_name} = {output_text}")
    return "\n".join(named_expressions + output_lines)


# --------------------------------------------------------------------------------------------------
# Seed rules
# --------------------------------------------------------------------------------------------------
class _RuleBuilder:
    """Assembles one genome. Hidden node keys come from a counter shared by all seeds, so two seeds never
    share a hidden key and NEAT crossover never treats unrelated nodes as homologous."""

    def __init__(self, genome_config, genome_key: int, hidden_key_counter):
        self.genome_config = genome_config
        self.hidden_key_counter = hidden_key_counter
        self.genome = UpdateRuleGenome(genome_key)
        self.learning_rate_connection_keys: List[Tuple[int, int]] = []
        for output_key in OUTPUT_KEY_BY_NAME.values():
            self._create_node(output_key, "identity", "sum", 0.0)

    def _create_node(self, node_key: int, activation: str, aggregation: str, bias: float) -> None:
        node = DefaultNodeGene(node_key)
        node.bias = float(bias)
        node.response = 1.0
        node.activation = activation
        node.aggregation = aggregation
        self.genome.nodes[node_key] = node

    def _connect(self, source, target_key: int, weight: float, is_learning_rate: bool) -> None:
        source_key = INPUT_KEY_BY_NAME[source] if isinstance(source, str) else int(source)
        connection = _new_connection_gene(self.genome_config, (source_key, target_key))
        connection.weight = float(weight)
        connection.enabled = True
        self.genome.connections[(source_key, target_key)] = connection
        if is_learning_rate:
            self.learning_rate_connection_keys.append((source_key, target_key))

    def node(self, inputs, activation: str = "identity", aggregation: str = "sum", bias: float = 0.0) -> int:
        node_key = next(self.hidden_key_counter)
        self._create_node(node_key, activation, aggregation, bias)
        for source, weight in inputs:
            self._connect(source, node_key, weight, is_learning_rate=False)
        return node_key

    def output(self, output_name: str, inputs, learning_rate_inputs=()) -> None:
        output_key = OUTPUT_KEY_BY_NAME[output_name]
        for source, weight in inputs:
            self._connect(source, output_key, weight, is_learning_rate=False)
        for source, weight in learning_rate_inputs:
            self._connect(source, output_key, weight, is_learning_rate=True)

    def finish(self):
        self.genome.learning_rate_connection_keys = list(self.learning_rate_connection_keys)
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
    builder.output("parameter_update", [], learning_rate_inputs=[("gradient", -learning_rate)])


def _sign_sgd(builder: _RuleBuilder, learning_rate: float) -> None:
    gradient_sign = builder.node([("gradient", 1.0)], activation="sign")
    builder.output("parameter_update", [], learning_rate_inputs=[(gradient_sign, -learning_rate)])


def _momentum(builder: _RuleBuilder, learning_rate: float, momentum: float = 0.9) -> None:
    velocity = builder.node([("state_0", momentum), ("gradient", 1.0)])
    builder.output("next_state_0", [(velocity, 1.0)])
    builder.output("parameter_update", [], learning_rate_inputs=[(velocity, -learning_rate)])


def _nesterov(builder: _RuleBuilder, learning_rate: float, momentum: float = 0.9) -> None:
    velocity = builder.node([("state_0", momentum), ("gradient", 1.0)])
    lookahead = builder.node([("gradient", 1.0), (velocity, momentum)])
    builder.output("next_state_0", [(velocity, 1.0)])
    builder.output("parameter_update", [], learning_rate_inputs=[(lookahead, -learning_rate)])


def _adagrad(builder: _RuleBuilder, learning_rate: float, epsilon: float = 1e-10) -> None:
    gradient_squared = builder.node([("gradient", 1.0)], activation="square")
    accumulator = builder.node([("state_1", 1.0), (gradient_squared, 1.0)])
    root = builder.node([(accumulator, 1.0)], activation="sqrt")
    inverse_root = builder.node([(root, 1.0)], activation="reciprocal", bias=epsilon)
    scaled_gradient = builder.node([("gradient", 1.0), (inverse_root, 1.0)], aggregation="product")
    builder.output("next_state_1", [(accumulator, 1.0)])
    builder.output("parameter_update", [], learning_rate_inputs=[(scaled_gradient, -learning_rate)])


def _rmsprop(builder: _RuleBuilder, learning_rate: float, decay: float = 0.99, epsilon: float = 1e-8) -> None:
    gradient_squared = builder.node([("gradient", 1.0)], activation="square")
    second_moment = builder.node([("state_1", decay), (gradient_squared, 1.0 - decay)])
    root = builder.node([(second_moment, 1.0)], activation="sqrt")
    inverse_root = builder.node([(root, 1.0)], activation="reciprocal", bias=epsilon)
    scaled_gradient = builder.node([("gradient", 1.0), (inverse_root, 1.0)], aggregation="product")
    builder.output("next_state_1", [(second_moment, 1.0)])
    builder.output("parameter_update", [], learning_rate_inputs=[(scaled_gradient, -learning_rate)])


def _adam_direction(builder: _RuleBuilder, beta1: float, beta2: float, epsilon: float, centered: bool) -> int:
    first_moment = builder.node([("state_0", beta1), ("gradient", 1.0 - beta1)])
    if centered:  # AdaBelief: second moment of (gradient - first moment)
        deviation_squared = builder.node([("gradient", 1.0), (first_moment, -1.0)], activation="square")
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
    builder.output("parameter_update", [], learning_rate_inputs=[(direction, -learning_rate)])


def _adamw(
    builder: _RuleBuilder,
    learning_rate: float,
    weight_decay: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.999,
    epsilon: float = 1e-8,
) -> None:
    direction = _adam_direction(builder, beta1, beta2, epsilon, centered=False)
    builder.output(
        "parameter_update",
        [],
        learning_rate_inputs=[(direction, -learning_rate), ("parameter", -learning_rate * weight_decay)],
    )


def _adabelief(
    builder: _RuleBuilder, learning_rate: float, beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8
) -> None:
    direction = _adam_direction(builder, beta1, beta2, epsilon, centered=True)
    builder.output("parameter_update", [], learning_rate_inputs=[(direction, -learning_rate)])


def _lion(builder: _RuleBuilder, learning_rate: float, beta1: float = 0.9, beta2: float = 0.99) -> None:
    interpolation = builder.node([("state_0", beta1), ("gradient", 1.0 - beta1)], activation="sign")
    momentum = builder.node([("state_0", beta2), ("gradient", 1.0 - beta2)])
    builder.output("next_state_0", [(momentum, 1.0)])
    builder.output("parameter_update", [], learning_rate_inputs=[(interpolation, -learning_rate)])


# name -> (builder function, default learning rate)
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
# handled separately). ("log", low, high): the value is drawn log-uniformly from [low, high].
# ("one_minus_log", low, high): 1 - value is drawn log-uniformly from [low, high], which suits decay rates
# close to 1 such as 0.9 and 0.999.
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
        "epsilon": ("log", 1e-10, 1e-1),
    },
    "lion": {"beta1": ("one_minus_log", 1e-2, 0.9), "beta2": ("one_minus_log", 1e-3, 0.5)},
}


def sample_seed_hyperparameters(seed_name: str, random_generator) -> Dict[str, float]:
    """Draw one value for every hyperparameter of ``seed_name`` from ``SEED_HYPERPARAMETER_RANGES``.

    ``random_generator`` is a ``random.Random``.
    """
    hyperparameters: Dict[str, float] = {}
    for hyperparameter_name, (scale, low, high) in SEED_HYPERPARAMETER_RANGES[seed_name].items():
        drawn_value = math.exp(random_generator.uniform(math.log(low), math.log(high)))
        hyperparameters[hyperparameter_name] = 1.0 - drawn_value if scale == "one_minus_log" else drawn_value
    return hyperparameters


def build_seed_genomes(
    genome_config,
    first_genome_key: int = 0,
    learning_rates: Optional[Dict[str, float]] = None,
    hyperparameters: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, UpdateRuleGenome]:
    """Return one genome per entry of SEED_RULES and point the config's node counter past their keys.

    ``learning_rates[name]`` replaces the default learning rate of a seed and ``hyperparameters[name]``
    its other hyperparameters (keyword arguments of the seed's builder). The node keys of a seed do not
    depend on these values, so a seed keeps its keys however its constants are set.
    """
    hidden_key_counter = itertools.count(len(OUTPUT_NAMES))
    genomes: Dict[str, UpdateRuleGenome] = {}
    for offset, (name, (build_rule, default_learning_rate)) in enumerate(SEED_RULES.items()):
        builder = _RuleBuilder(genome_config, first_genome_key + offset, hidden_key_counter)
        learning_rate = (learning_rates or {}).get(name, default_learning_rate)
        seed_hyperparameters = dict((hyperparameters or {}).get(name, {}))
        build_rule(builder, learning_rate, **seed_hyperparameters)
        genome = builder.finish()
        genome.seed_name = name
        genome.hyperparameters = {"learning_rate": float(learning_rate), **seed_hyperparameters}
        genomes[name] = genome
    genome_config.node_indexer = itertools.count(next(hidden_key_counter))
    return genomes


def scale_learning_rate(genome, factor: float):
    """Return a copy of a seed genome whose learning-rate edges are multiplied by ``factor``."""
    scaled = copy.deepcopy(genome)
    for connection_key in getattr(genome, "learning_rate_connection_keys", []):
        scaled.connections[connection_key].weight *= factor
    if hasattr(scaled, "hyperparameters") and "learning_rate" in scaled.hyperparameters:
        scaled.hyperparameters = {**scaled.hyperparameters}
        scaled.hyperparameters["learning_rate"] = scaled.hyperparameters["learning_rate"] * factor
    return scaled


def update_scale_of(genome) -> float:
    """The factor the interpreter multiplies a genome's parameter update by (1 unless ``scale_update`` set it)."""
    return float(getattr(genome, UPDATE_SCALE_ATTRIBUTE, 1.0))


def scale_update(genome, factor: float):
    """Return a copy of any genome whose parameter update is multiplied by ``factor``.

    For a seed this is the same change as ``scale_learning_rate``, up to rounding. Unlike it, this works for
    every rule, evolved ones included, because the factor is applied to the graph's output and not to
    particular edges. The factor is stored on the genome, outside the graph: mutation does not change it
    and crossover does not pass it on.
    """
    scaled = copy.deepcopy(genome)
    setattr(scaled, UPDATE_SCALE_ATTRIBUTE, update_scale_of(genome) * float(factor))
    return scaled
