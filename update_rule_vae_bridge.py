"""Convert update-rule genomes to and from the graph format of the graph VAE in search_space_compression.py.

The VAE (``SelfCompressingFitnessRegularizedDAGVAE``) reads and writes graphs as node types, a directed edge
list and one attribute dictionary per node. It has no edge attributes, while an update-rule genome
(update_rule_graph.py) keeps a weight on every connection. So each connection becomes a node of its own:

    source node -> weight node (attributes: sign and log10 magnitude of the weight) -> target node

That conversion loses nothing a rule computes. Node order is: the input pins in ``INPUT_NAMES`` order, then
every other node in topological order, because the decoder only emits edges from an earlier node to a later
one.

Decoding is lenient where a repair is unambiguous and strict otherwise:

* the first ``len(INPUT_NAMES)`` nodes are read as the input pins whatever type the decoder gave them
* a direct edge between two computing nodes (no weight node between) is read as a connection of weight 1
* a weight node with several sources or targets yields one connection per (source, target) pair
* when two nodes claim one output slot the earlier node keeps it and the later one becomes a hidden node
* a graph with no node for the ``parameter_update`` output raises ``UndecodableGraphError``

``decode_report`` counts each repair so a caller can report how often the decoder needed them.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from neat.genes import DefaultNodeGene
from torch_geometric.data import Data

import genes
from update_rule_graph import (
    ACTIVATION_FUNCTIONS,
    AGGREGATION_FUNCTIONS,
    INPUT_KEY_BY_NAME,
    INPUT_NAMES,
    OUTPUT_KEY_BY_NAME,
    OUTPUT_NAMES,
    UpdateRuleGenome,
    _new_connection_gene,
    enabled_connections,
    required_node_keys,
)

NODE_TYPE_PREFIX = "update_rule::"
WEIGHT_NODE_TYPE = NODE_TYPE_PREFIX + "weight"
INPUT_NODE_TYPES = [f"{NODE_TYPE_PREFIX}input::{input_name}" for input_name in INPUT_NAMES]
COMPUTING_NODE_TYPES = [
    f"{NODE_TYPE_PREFIX}node::{aggregation_name}::{activation_name}"
    for aggregation_name in sorted(AGGREGATION_FUNCTIONS)
    for activation_name in sorted(ACTIVATION_FUNCTIONS)
]
WEIGHT_ATTRIBUTE_NAMES = ("weight_sign", "weight_log10")
COMPUTING_ATTRIBUTE_NAMES = ("bias_sign", "bias_log10", "response", "output_slot")
# Magnitudes below this are stored as exactly zero (sign 0). The smallest constant in a seed rule is the
# 1e-8 that Adam adds to its denominator.
SMALLEST_STORED_MAGNITUDE = 1e-12
HIDDEN_OUTPUT_SLOT = -1.0


class UndecodableGraphError(ValueError):
    """A decoded graph that cannot be read as an update rule."""


@dataclass
class DecodeReport:
    """How much repair one decoded graph needed."""

    repairs: Counter = field(default_factory=Counter)
    computing_node_count: int = 0
    connection_count: int = 0


def register_update_rule_vocabulary() -> Dict[str, int]:
    """Register the update-rule node types and attribute names with genes.py; return type name -> index."""
    type_index_by_name: Dict[str, int] = {}
    for type_name in INPUT_NODE_TYPES + [WEIGHT_NODE_TYPE] + COMPUTING_NODE_TYPES:
        type_index_by_name[type_name] = genes.ensure_node_type_registered(type_name)
    for attribute_name in WEIGHT_ATTRIBUTE_NAMES:
        genes.register_attribute_name(WEIGHT_NODE_TYPE, attribute_name, "float")
    for type_name in COMPUTING_NODE_TYPES:
        for attribute_name in COMPUTING_ATTRIBUTE_NAMES:
            genes.register_attribute_name(type_name, attribute_name, "float")
    return type_index_by_name


def _split_sign_and_log10(value: float) -> Tuple[float, float]:
    magnitude = abs(float(value))
    if magnitude < SMALLEST_STORED_MAGNITUDE:
        return 0.0, 0.0
    return math.copysign(1.0, value), math.log10(magnitude)


def _join_sign_and_log10(sign_value: float, log10_magnitude: float) -> float:
    rounded_sign = max(-1, min(1, int(round(float(sign_value)))))
    if rounded_sign == 0:
        return 0.0
    bounded_exponent = max(-12.0, min(6.0, float(log10_magnitude)))
    return rounded_sign * 10.0**bounded_exponent


def _scalar(attribute_value, default: float) -> float:
    """Read a decoder attribute value (float, list or tensor) as one finite float."""
    if attribute_value is None:
        return default
    if torch.is_tensor(attribute_value):
        if attribute_value.numel() == 0:
            return default
        attribute_value = attribute_value.reshape(-1)[0].item()
    elif isinstance(attribute_value, (list, tuple)):
        if not attribute_value:
            return default
        return _scalar(attribute_value[0], default)
    try:
        number = float(attribute_value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def genome_to_graph_data(genome) -> Data:
    """Return the part of ``genome`` that reaches an output as a torch_geometric ``Data`` for the VAE."""
    type_index_by_name = register_update_rule_vocabulary()
    required = required_node_keys(genome) | set(OUTPUT_KEY_BY_NAME.values())
    connections = sorted(
        (source_key, target_key) for source_key, target_key in enabled_connections(genome) if target_key in required
    )
    incoming: Dict[int, List[int]] = {node_key: [] for node_key in required}
    for source_key, target_key in connections:
        incoming[target_key].append(source_key)

    # Topological order of the computing nodes, ties broken by node key so the order is deterministic.
    ordered_node_keys: List[int] = []
    placed = set(INPUT_KEY_BY_NAME.values())
    remaining = set(required)
    while remaining:
        ready = sorted(node_key for node_key in remaining if all(source in placed for source in incoming[node_key]))
        if not ready:
            raise ValueError("genome has a cycle among the nodes that reach an output")
        ordered_node_keys.append(ready[0])
        placed.add(ready[0])
        remaining.discard(ready[0])

    node_types: List[int] = [type_index_by_name[type_name] for type_name in INPUT_NODE_TYPES]
    node_attributes: List[dict] = [{} for _ in INPUT_NAMES]
    index_by_node_key: Dict[int, int] = {INPUT_KEY_BY_NAME[name]: index for index, name in enumerate(INPUT_NAMES)}
    edges: List[List[int]] = []
    output_slot_by_key = {OUTPUT_KEY_BY_NAME[name]: float(slot) for slot, name in enumerate(OUTPUT_NAMES)}
    for node_key in ordered_node_keys:
        weight_node_indices: List[int] = []
        for source_key in incoming[node_key]:
            weight_sign, weight_log10 = _split_sign_and_log10(genome.connections[(source_key, node_key)].weight)
            weight_node_index = len(node_types)
            node_types.append(type_index_by_name[WEIGHT_NODE_TYPE])
            node_attributes.append({"weight_sign": weight_sign, "weight_log10": weight_log10})
            edges.append([index_by_node_key[source_key], weight_node_index])
            weight_node_indices.append(weight_node_index)
        node_gene = genome.nodes[node_key]
        bias_sign, bias_log10 = _split_sign_and_log10(node_gene.bias)
        node_index = len(node_types)
        node_types.append(
            type_index_by_name[f"{NODE_TYPE_PREFIX}node::{node_gene.aggregation}::{node_gene.activation}"]
        )
        node_attributes.append(
            {
                "bias_sign": bias_sign,
                "bias_log10": bias_log10,
                "response": float(node_gene.response),
                "output_slot": output_slot_by_key.get(node_key, HIDDEN_OUTPUT_SLOT),
            }
        )
        index_by_node_key[node_key] = node_index
        edges.extend([weight_node_index, node_index] for weight_node_index in weight_node_indices)

    edge_index = (
        torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.empty((2, 0), dtype=torch.long)
    )
    return Data(
        node_types=torch.tensor(node_types, dtype=torch.long), edge_index=edge_index, node_attributes=node_attributes
    )


def graph_to_genome(
    node_types,
    edge_index,
    node_attributes,
    genome_config,
    genome_key: int,
    first_hidden_key: Optional[int] = None,
) -> Tuple[UpdateRuleGenome, DecodeReport]:
    """Read a graph in the VAE's format as an update-rule genome. Raises ``UndecodableGraphError``."""
    register_update_rule_vocabulary()
    report = DecodeReport()
    type_names: List[str] = []
    for type_index in torch.as_tensor(node_types).reshape(-1).tolist():
        type_index = int(type_index)
        type_names.append(genes.NODE_TYPE_OPTIONS[type_index] if 0 <= type_index < len(genes.NODE_TYPE_OPTIONS) else "")
    node_count = len(type_names)
    input_count = len(INPUT_NAMES)
    if node_count <= input_count:
        raise UndecodableGraphError("graph has no node besides the input pins")
    edge_pairs = torch.as_tensor(edge_index, dtype=torch.long)
    if edge_pairs.numel() and edge_pairs.dim() == 2 and edge_pairs.size(0) != 2:
        edge_pairs = edge_pairs.t()
    edge_list = [] if edge_pairs.numel() == 0 else [tuple(pair) for pair in edge_pairs.t().tolist()]

    is_computing = [False] * node_count
    is_weight = [False] * node_count
    for node_index in range(input_count, node_count):
        type_name = type_names[node_index]
        if type_name == WEIGHT_NODE_TYPE:
            is_weight[node_index] = True
        elif type_name.startswith(NODE_TYPE_PREFIX + "node::"):
            is_computing[node_index] = True
        else:
            report.repairs["node of another type ignored"] += 1
    for node_index in range(input_count):
        if type_names[node_index] != INPUT_NODE_TYPES[node_index]:
            report.repairs["input pin type overridden"] += 1

    def is_value_source(node_index: int) -> bool:
        return node_index < input_count or is_computing[node_index]

    predecessors: Dict[int, List[int]] = {node_index: [] for node_index in range(node_count)}
    successors: Dict[int, List[int]] = {node_index: [] for node_index in range(node_count)}
    for source_index, target_index in edge_list:
        if not (0 <= source_index < target_index < node_count):
            report.repairs["edge not from an earlier to a later node dropped"] += 1
            continue
        predecessors[target_index].append(source_index)
        successors[source_index].append(target_index)

    # Assign genome keys. Output slots go to the first node that claims each; the rest are hidden.
    next_hidden_key = int(first_hidden_key) if first_hidden_key is not None else len(OUTPUT_NAMES)
    genome_key_by_index: Dict[int, int] = {
        node_index: INPUT_KEY_BY_NAME[INPUT_NAMES[node_index]] for node_index in range(input_count)
    }
    claimed_output_keys = set()
    genome = UpdateRuleGenome(genome_key)
    for node_index in range(input_count, node_count):
        if not is_computing[node_index]:
            continue
        attributes = node_attributes[node_index] if isinstance(node_attributes[node_index], dict) else {}
        output_slot = int(round(_scalar(attributes.get("output_slot"), HIDDEN_OUTPUT_SLOT)))
        node_key = None
        if 0 <= output_slot < len(OUTPUT_NAMES):
            output_key = OUTPUT_KEY_BY_NAME[OUTPUT_NAMES[output_slot]]
            if output_key in claimed_output_keys:
                report.repairs["second claim on an output slot made hidden"] += 1
            else:
                node_key = output_key
                claimed_output_keys.add(output_key)
        if node_key is None:
            node_key = next_hidden_key
            next_hidden_key += 1
        _, _, aggregation_name, activation_name = type_names[node_index].split("::")
        node_gene = DefaultNodeGene(node_key)
        node_gene.bias = _join_sign_and_log10(
            _scalar(attributes.get("bias_sign"), 0.0), _scalar(attributes.get("bias_log10"), 0.0)
        )
        node_gene.response = max(-30.0, min(30.0, _scalar(attributes.get("response"), 1.0)))
        node_gene.aggregation = aggregation_name
        node_gene.activation = activation_name
        genome.nodes[node_key] = node_gene
        genome_key_by_index[node_index] = node_key
        report.computing_node_count += 1

    if OUTPUT_KEY_BY_NAME["parameter_update"] not in claimed_output_keys:
        raise UndecodableGraphError("no node claims the parameter_update output")
    for output_name, output_key in OUTPUT_KEY_BY_NAME.items():
        if output_key not in genome.nodes:
            report.repairs["missing state output added as constant zero"] += 1
            node_gene = DefaultNodeGene(output_key)
            node_gene.bias, node_gene.response = 0.0, 1.0
            node_gene.aggregation, node_gene.activation = "sum", "identity"
            genome.nodes[output_key] = node_gene

    def add_connection(source_index: int, target_index: int, weight: float) -> None:
        connection_key = (genome_key_by_index[source_index], genome_key_by_index[target_index])
        if connection_key in genome.connections:
            report.repairs["parallel connection merged by adding weights"] += 1
            genome.connections[connection_key].weight += weight
            return
        connection = _new_connection_gene(genome_config, connection_key)
        connection.weight = float(weight)
        connection.enabled = True
        genome.connections[connection_key] = connection
        report.connection_count += 1

    for node_index in range(input_count, node_count):
        if is_weight[node_index]:
            attributes = node_attributes[node_index] if isinstance(node_attributes[node_index], dict) else {}
            weight = _join_sign_and_log10(
                _scalar(attributes.get("weight_sign"), 1.0), _scalar(attributes.get("weight_log10"), 0.0)
            )
            sources = [index for index in predecessors[node_index] if is_value_source(index)]
            targets = [index for index in successors[node_index] if is_computing[index]]
            if not sources or not targets:
                report.repairs["weight node without a source or a target dropped"] += 1
                continue
            if len(sources) > 1 or len(targets) > 1:
                report.repairs["weight node with several sources or targets expanded"] += 1
            for source_index in sources:
                for target_index in targets:
                    add_connection(source_index, target_index, weight)
        elif is_computing[node_index]:
            for source_index in predecessors[node_index]:
                if is_value_source(source_index):
                    report.repairs["direct edge read as weight 1"] += 1
                    add_connection(source_index, node_index, 1.0)

    genome.learning_rate_connection_keys = []
    genome.fitness = None
    return genome, report


def canonical_form(genome, weight_decimals: int = 3) -> Tuple:
    """A key-independent description of what a genome computes, for comparing a rule with its reconstruction.

    Each output is written as a nested tuple of its inputs, so two genomes that differ only in hidden node
    keys or in the order connections were added compare equal. Weights and biases are compared by sign and
    by log10 magnitude rounded to ``weight_decimals``.
    """
    required = required_node_keys(genome)
    sources_by_target: Dict[int, List[int]] = {}
    for source_key, target_key in enabled_connections(genome):
        if target_key in required:
            sources_by_target.setdefault(target_key, []).append(source_key)
    input_name_by_key = {key: name for name, key in INPUT_KEY_BY_NAME.items()}
    cache: Dict[int, Tuple] = {}

    def rounded(value: float) -> Tuple[float, float]:
        sign_value, log10_magnitude = _split_sign_and_log10(value)
        return sign_value, round(log10_magnitude, weight_decimals)

    def describe(node_key: int) -> Tuple:
        if node_key in input_name_by_key:
            return ("input", input_name_by_key[node_key])
        if node_key not in cache:
            node_gene = genome.nodes[node_key]
            terms = sorted(
                (rounded(genome.connections[(source_key, node_key)].weight), describe(source_key))
                for source_key in sources_by_target.get(node_key, [])
            )
            cache[node_key] = (
                node_gene.aggregation,
                node_gene.activation,
                rounded(node_gene.bias),
                round(float(node_gene.response), weight_decimals),
                tuple(terms),
            )
        return cache[node_key]

    return tuple(
        describe(OUTPUT_KEY_BY_NAME[output_name]) if OUTPUT_KEY_BY_NAME[output_name] in genome.nodes else None
        for output_name in OUTPUT_NAMES
    )
