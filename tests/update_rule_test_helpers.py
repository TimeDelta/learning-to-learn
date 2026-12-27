"""Helpers shared by the tests of the update-rule modules."""

from __future__ import annotations

import copy
import warnings
from typing import Callable, Dict, List, Sequence, Union

import neat
import torch
from neat.genes import DefaultNodeGene

from update_rule_graph import (
    INPUT_KEY_BY_NAME,
    OUTPUT_KEY_BY_NAME,
    LogScaleConnectionGene,
    UpdateRuleGenome,
    UpdateRuleOptimizer,
)
from utility import repository_file

# The module variables of update_rule_evaluation.py that _initialize_worker sets in a worker process.
WORKER_STATE_NAMES = (
    "_worker_problems",
    "_worker_steps",
    "_worker_scoring_path",
    "_worker_expected_code",
    "_worker_file_change_times",
    "_worker_compared_module_names",
    "_worker_compared_files",
    "_worker_code_differences",
)


def load_update_rule_config():
    """The shipped NEAT configuration of the update-rule search."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return neat.Config(
            UpdateRuleGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            repository_file("neat-config-update-rules"),
        )


def node_key_of(pin_name_or_node_key: Union[str, int]) -> int:
    """The key of an input or output pin given by name, or the key itself."""
    if isinstance(pin_name_or_node_key, str):
        if pin_name_or_node_key in INPUT_KEY_BY_NAME:
            return INPUT_KEY_BY_NAME[pin_name_or_node_key]
        return OUTPUT_KEY_BY_NAME[pin_name_or_node_key]
    return int(pin_name_or_node_key)


def empty_rule(genome_key: int = 0) -> UpdateRuleGenome:
    """A genome with the four output nodes (identity of a sum, bias 0) and no connection."""
    genome = UpdateRuleGenome(genome_key)
    for output_key in OUTPUT_KEY_BY_NAME.values():
        set_node(genome, output_key)
    genome.fitness = None
    return genome


def set_node(
    genome,
    node: Union[str, int],
    activation: str = "identity",
    aggregation: str = "sum",
    bias: float = 0.0,
    response: float = 1.0,
) -> int:
    """Create or replace a node of ``genome`` and return its key."""
    node_key = node_key_of(node)
    node_gene = DefaultNodeGene(node_key)
    node_gene.bias = float(bias)
    node_gene.response = float(response)
    node_gene.activation = activation
    node_gene.aggregation = aggregation
    genome.nodes[node_key] = node_gene
    return node_key


def connect(genome, source: Union[str, int], target: Union[str, int], weight: float, enabled: bool = True) -> None:
    """Create or replace the connection from ``source`` to ``target``."""
    connection_key = (node_key_of(source), node_key_of(target))
    connection = LogScaleConnectionGene(connection_key)
    connection.weight = float(weight)
    connection.enabled = enabled
    genome.connections[connection_key] = connection


def quadratic_loss(parameters: Sequence[torch.Tensor]) -> torch.Tensor:
    """Sum over the tensors of (index + 1) * (parameter - 0.5) ** 2; its lowest value is 0."""
    return sum(((parameter - 0.5) ** 2 * (index + 1)).sum() for index, parameter in enumerate(parameters))


def run_rule(
    genome,
    genome_config,
    initial_values: Sequence[torch.Tensor],
    step_count: int,
    loss_function: Callable = quadratic_loss,
) -> List[List[torch.Tensor]]:
    """Train ``initial_values`` on ``loss_function`` with the rule; return the parameters after every step."""
    optimizer = UpdateRuleOptimizer(genome, genome_config)
    values: Dict[str, torch.Tensor] = {f"p{index}": value.clone() for index, value in enumerate(initial_values)}
    previous_loss = torch.zeros((), dtype=initial_values[0].dtype)
    parameters_after_each_step = []
    for _ in range(step_count):
        leaves = {name: value.clone().requires_grad_(True) for name, value in values.items()}
        loss = loss_function(list(leaves.values()))
        gradients = torch.autograd.grad(loss, list(leaves.values()))
        values = optimizer.step(
            loss.detach(), previous_loss, [(name, leaf.detach()) for name, leaf in leaves.items()], gradients
        )
        previous_loss = loss.detach()
        parameters_after_each_step.append([value.clone() for value in values.values()])
    return parameters_after_each_step


def run_torch_optimizer(
    make_optimizer: Callable,
    initial_values: Sequence[torch.Tensor],
    step_count: int,
    loss_function: Callable = quadratic_loss,
) -> List[List[torch.Tensor]]:
    """Train ``initial_values`` with a ``torch.optim`` optimizer; return the parameters after every step."""
    parameters = [torch.nn.Parameter(value.clone()) for value in initial_values]
    optimizer = make_optimizer(parameters)
    parameters_after_each_step = []
    for _ in range(step_count):
        optimizer.zero_grad()
        loss_function(parameters).backward()
        optimizer.step()
        parameters_after_each_step.append([parameter.detach().clone() for parameter in parameters])
    return parameters_after_each_step


def largest_difference_over_all_steps(
    first_run: Sequence[Sequence[torch.Tensor]], second_run: Sequence[Sequence[torch.Tensor]]
) -> float:
    """Largest absolute difference between two runs, over every step, tensor and element."""
    assert len(first_run) == len(second_run)
    largest = 0.0
    for first_step, second_step in zip(first_run, second_run):
        assert len(first_step) == len(second_step)
        for first_value, second_value in zip(first_step, second_step):
            assert first_value.shape == second_value.shape
            largest = max(largest, float((first_value - second_value).abs().max()))
    return largest


def tensors_are_identical(first: torch.Tensor, second: torch.Tensor) -> bool:
    """Equal shapes and equal elements, where a NaN equals a NaN in the same place."""
    if first.shape != second.shape:
        return False
    both_are_nan = torch.isnan(first) & torch.isnan(second)
    return bool(((first == second) | both_are_nan).all())


def with_new_keys_and_order(genome, random_generator):
    """The same rule with other hidden-node keys and with its nodes and connections stored in another order."""
    hidden_keys = [node_key for node_key in genome.nodes if node_key not in OUTPUT_KEY_BY_NAME.values()]
    new_key_by_old_key = dict(zip(hidden_keys, random_generator.sample(range(10_000, 20_000), len(hidden_keys))))
    relabelled = UpdateRuleGenome(genome.key)
    node_items = list(genome.nodes.items())
    connection_items = list(genome.connections.items())
    random_generator.shuffle(node_items)
    random_generator.shuffle(connection_items)
    for node_key, node_gene in node_items:
        new_node_gene = copy.deepcopy(node_gene)
        new_node_gene.key = new_key_by_old_key.get(node_key, node_key)
        relabelled.nodes[new_node_gene.key] = new_node_gene
    for (source_key, target_key), connection in connection_items:
        new_connection = copy.deepcopy(connection)
        new_connection.key = (
            new_key_by_old_key.get(source_key, source_key),
            new_key_by_old_key.get(target_key, target_key),
        )
        relabelled.connections[new_connection.key] = new_connection
    return relabelled
