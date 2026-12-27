"""Convert update-rule genomes to and from the graph format of the graph VAE in search_space_compression.py.

The VAE (``SelfCompressingFitnessRegularizedDAGVAE``) reads and writes graphs as node types, a directed edge
list and one attribute dictionary per node. It has no edge attributes, while an update-rule genome
(update_rule_graph.py) keeps a weight on every connection. So each connection becomes a node of its own:

    source node -> weight node (attributes: sign and log10 magnitude of the weight) -> target node

A graph holds the input pins in ``INPUT_NAMES`` order and after them the computing nodes. Each computing
node stands directly after the weight nodes of its incoming connections, and the node that produces an
output is directly followed by that output's pin, a node with one incoming edge and no attribute.

The conversion loses nothing a rule computes, and it does not depend on the order in which connections were
added: the computing nodes are placed depth first from the live outputs, and the sources of a node are visited
by their structure first, by their constants second and by their keys last (``canonical_node_order``). Two
genomes whose live parts differ only in the keys of the hidden nodes and in weights, biases and responses
therefore give the same node types and edges, and a decoder that emits one node after the other sees one
sequence per structure, except in two cases. A state output without input can be the constant zero (see below)
in one genome and not in the other. And when two sources of a node compute the same expression, their constants
or keys decide which of them is visited first, and the order can change the sequence of node types and the edges,
for example when one of the two reads a node that another node reads too. Equal structure forms
(``structure_form``) are a weaker condition: a computing node that feeds two live nodes and two copies of it, one
for each, give one form and two graphs.

Only the live part of a rule is written (``update_rule_graph.live_node_keys``): the nodes that can influence
the parameter update, directly or through a state slot. A state output whose slot nothing live reads gives
no node and no pin, whatever is connected to it.

Only what differs from a default is stored. A bias of 0 and a response of 1 give no attribute; with the
shipped config no mutation changes the response, so most computing nodes have no attribute at all. A live
state output that is the constant zero (a sum node with the identity as activation, without input, with bias 0
and response 1) gives no node and no pin either; a graph without the pin of a state output is read back as that
constant.

Decoding is lenient where a repair is unambiguous and strict otherwise:

* the first ``len(INPUT_NAMES)`` nodes are read as the input pins whatever type the decoder gave them
* a direct edge between two computing nodes (no weight node between) is read as a connection of weight 1
* a weight node with several sources or targets yields one connection per (source, target) pair
* an output pin takes its first computing source; a pin with weight nodes or input pins as its only sources
  becomes a sum node of them; a computing node that feeds two pins is copied for the second
* of two pins for one output the first counts
* a graph in which nothing feeds the ``parameter_update`` pin raises ``UndecodableGraphError``

``DecodeReport`` counts each repair so a caller can report how often the decoder needed them.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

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
    live_incoming_connections,
)

NODE_TYPE_PREFIX = "update_rule::"
WEIGHT_NODE_TYPE = NODE_TYPE_PREFIX + "weight"
INPUT_NODE_TYPES = [f"{NODE_TYPE_PREFIX}input::{input_name}" for input_name in INPUT_NAMES]
OUTPUT_NODE_TYPES = [f"{NODE_TYPE_PREFIX}output::{output_name}" for output_name in OUTPUT_NAMES]
COMPUTING_NODE_TYPES = [
    f"{NODE_TYPE_PREFIX}node::{aggregation_name}::{activation_name}"
    for aggregation_name in sorted(AGGREGATION_FUNCTIONS)
    for activation_name in sorted(ACTIVATION_FUNCTIONS)
]
WEIGHT_ATTRIBUTE_NAMES = ("weight_sign", "weight_log10")
COMPUTING_ATTRIBUTE_NAMES = ("bias_sign", "bias_log10", "response")
DEFAULT_RESPONSE = 1.0
# Magnitudes below this are stored as exactly zero (sign 0), and a decoded magnitude is kept between it and
# LARGEST_STORED_MAGNITUDE. The smallest constant of a seed rule is the 1e-16 that AdaBelief adds to its
# second moment and to its denominator; the random search over that epsilon reaches 1e-20.
SMALLEST_STORED_MAGNITUDE = 1e-30
LARGEST_STORED_MAGNITUDE = 1e6
# Decimals of the log10 magnitudes that order sources of equal structure (see canonical_node_order).
ORDERING_DECIMALS = 9
# Nodes of the smallest graph that can be read: the input pins, one computing node and the pin of the
# parameter update.
SMALLEST_NODE_COUNT = len(INPUT_NAMES) + 2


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
    for type_name in INPUT_NODE_TYPES + [WEIGHT_NODE_TYPE] + COMPUTING_NODE_TYPES + OUTPUT_NODE_TYPES:
        type_index_by_name[type_name] = genes.ensure_node_type_registered(type_name)
    for attribute_name in WEIGHT_ATTRIBUTE_NAMES:
        genes.register_attribute_name(WEIGHT_NODE_TYPE, attribute_name)
    for type_name in COMPUTING_NODE_TYPES:
        for attribute_name in COMPUTING_ATTRIBUTE_NAMES:
            genes.register_attribute_name(type_name, attribute_name)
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
    bounded_exponent = max(
        math.log10(SMALLEST_STORED_MAGNITUDE), min(math.log10(LARGEST_STORED_MAGNITUDE), float(log10_magnitude))
    )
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


def _live_sources_by_target(genome) -> Dict[int, List[int]]:
    """For every live node (``update_rule_graph.live_node_keys``), the keys of its enabled sources."""
    return {
        node_key: [source_key for source_key, _ in node_inputs]
        for node_key, node_inputs in live_incoming_connections(genome).items()
    }


def _node_describer(
    genome, sources_by_target: Dict[int, List[int]], weight_decimals: Optional[int]
) -> Callable[[int], Tuple]:
    """Return a function that describes a node as a nested tuple of what it computes, without node keys.

    With ``weight_decimals`` None the description holds aggregations, activations and wiring alone. Otherwise
    it also holds every weight and bias as sign and log10 magnitude rounded to ``weight_decimals``, and every
    response rounded likewise.
    """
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
            source_keys = sources_by_target.get(node_key, [])
            if weight_decimals is None:
                cache[node_key] = (
                    node_gene.aggregation,
                    node_gene.activation,
                    tuple(sorted(describe(source_key) for source_key in source_keys)),
                )
            else:
                cache[node_key] = (
                    node_gene.aggregation,
                    node_gene.activation,
                    rounded(node_gene.bias),
                    round(float(node_gene.response), weight_decimals),
                    tuple(
                        sorted(
                            (rounded(genome.connections[(source_key, node_key)].weight), describe(source_key))
                            for source_key in source_keys
                        )
                    ),
                )
        return cache[node_key]

    return describe


def _is_constant_zero(node_gene, ordered_sources: Dict[int, List[int]]) -> bool:
    """Whether the node is what a missing state output is read as: a sum node without input and bias."""
    return (
        not ordered_sources.get(node_gene.key)
        and node_gene.aggregation == "sum"
        and node_gene.activation == "identity"
        and abs(float(node_gene.bias)) < SMALLEST_STORED_MAGNITUDE
        and float(node_gene.response) == DEFAULT_RESPONSE
    )


def canonical_node_order(genome) -> Tuple[List[int], Dict[int, List[int]]]:
    """Order the live computing nodes, and the sources of each, by structure alone.

    Returns the node keys in the order in which the graph format holds them and, for every node, its
    sources in the order of its weight nodes. The nodes are placed depth first from the live outputs in
    ``OUTPUT_NAMES`` order, each node after all of its sources. The sources of a node are visited by their
    structure first, so that rules of one structure share one order, and by their constants second. Node
    keys decide only between sources that compute the same expression with the same constants.
    A live state output that is the constant zero is left out unless another node reads it directly.
    """
    sources_by_target = _live_sources_by_target(genome)
    structure_of = _node_describer(genome, sources_by_target, weight_decimals=None)
    constants_of = _node_describer(genome, sources_by_target, weight_decimals=ORDERING_DECIMALS)
    ordered_sources: Dict[int, List[int]] = {}
    for node_key, source_keys in sources_by_target.items():
        ordered_sources[node_key] = sorted(
            source_keys,
            key=lambda source_key: (
                structure_of(source_key),
                _split_sign_and_log10(genome.connections[(source_key, node_key)].weight),
                constants_of(source_key),
                source_key,
            ),
        )

    ordered_node_keys: List[int] = []
    placed = set(INPUT_KEY_BY_NAME.values())
    being_placed = set()

    def place(node_key: int) -> None:
        if node_key in placed:
            return
        if node_key in being_placed:
            raise ValueError("genome has a cycle among the nodes that reach an output")
        being_placed.add(node_key)
        for source_key in ordered_sources[node_key]:
            place(source_key)
        being_placed.discard(node_key)
        placed.add(node_key)
        ordered_node_keys.append(node_key)

    for output_name in OUTPUT_NAMES:
        output_key = OUTPUT_KEY_BY_NAME[output_name]
        if output_key not in sources_by_target:  # not live: nothing that reaches the update reads the slot
            continue
        if output_name == "parameter_update" or not _is_constant_zero(genome.nodes[output_key], ordered_sources):
            place(output_key)
    return ordered_node_keys, ordered_sources


def genome_to_graph_data(genome) -> Data:
    """Return the live part of ``genome`` as a torch_geometric ``Data`` for the VAE."""
    type_index_by_name = register_update_rule_vocabulary()
    ordered_node_keys, ordered_sources = canonical_node_order(genome)

    node_types: List[int] = [type_index_by_name[type_name] for type_name in INPUT_NODE_TYPES]
    node_attributes: List[dict] = [{} for _ in INPUT_NAMES]
    index_by_node_key: Dict[int, int] = {INPUT_KEY_BY_NAME[name]: index for index, name in enumerate(INPUT_NAMES)}
    output_type_by_key = {
        OUTPUT_KEY_BY_NAME[output_name]: output_type
        for output_name, output_type in zip(OUTPUT_NAMES, OUTPUT_NODE_TYPES)
    }
    edges: List[List[int]] = []
    for node_key in ordered_node_keys:
        weight_node_indices: List[int] = []
        for source_key in ordered_sources[node_key]:
            weight_sign, weight_log10 = _split_sign_and_log10(genome.connections[(source_key, node_key)].weight)
            weight_node_index = len(node_types)
            node_types.append(type_index_by_name[WEIGHT_NODE_TYPE])
            node_attributes.append({"weight_sign": weight_sign, "weight_log10": weight_log10})
            edges.append([index_by_node_key[source_key], weight_node_index])
            weight_node_indices.append(weight_node_index)
        node_gene = genome.nodes[node_key]
        attributes: Dict[str, float] = {}
        bias_sign, bias_log10 = _split_sign_and_log10(node_gene.bias)
        if bias_sign != 0.0:
            attributes["bias_sign"] = bias_sign
            attributes["bias_log10"] = bias_log10
        if float(node_gene.response) != DEFAULT_RESPONSE:
            attributes["response"] = float(node_gene.response)
        node_index = len(node_types)
        node_types.append(
            type_index_by_name[f"{NODE_TYPE_PREFIX}node::{node_gene.aggregation}::{node_gene.activation}"]
        )
        node_attributes.append(attributes)
        index_by_node_key[node_key] = node_index
        edges.extend([weight_node_index, node_index] for weight_node_index in weight_node_indices)
        if node_key in output_type_by_key:
            node_types.append(type_index_by_name[output_type_by_key[node_key]])
            node_attributes.append({})
            edges.append([node_index, node_index + 1])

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
    output_name_of_pin: Dict[int, str] = {}
    output_name_by_type = dict(zip(OUTPUT_NODE_TYPES, OUTPUT_NAMES))
    for node_index in range(input_count, node_count):
        type_name = type_names[node_index]
        if type_name == WEIGHT_NODE_TYPE:
            is_weight[node_index] = True
        elif type_name.startswith(NODE_TYPE_PREFIX + "node::"):
            is_computing[node_index] = True
        elif type_name in output_name_by_type:
            output_name_of_pin[node_index] = output_name_by_type[type_name]
        else:
            report.repairs["node of another type ignored"] += 1
    for node_index in range(input_count):
        if type_names[node_index] != INPUT_NODE_TYPES[node_index]:
            report.repairs["input pin type overridden"] += 1

    predecessors: Dict[int, List[int]] = {node_index: [] for node_index in range(node_count)}
    successors: Dict[int, List[int]] = {node_index: [] for node_index in range(node_count)}
    for source_index, target_index in edge_list:
        if not (0 <= source_index < target_index < node_count):
            report.repairs["edge not from an earlier to a later node dropped"] += 1
            continue
        if source_index in output_name_of_pin:
            report.repairs["edge out of an output pin dropped"] += 1
            continue
        predecessors[target_index].append(source_index)
        successors[source_index].append(target_index)

    # Which node produces each output. A pin that no computing node feeds becomes a sum node itself.
    output_name_of_node: Dict[int, str] = {}
    pins_read_as_sum_nodes: Dict[int, str] = {}
    outputs_seen = set()
    for pin_index in sorted(output_name_of_pin):
        output_name = output_name_of_pin[pin_index]
        if output_name in outputs_seen:
            report.repairs["second pin of an output ignored"] += 1
            continue
        computing_sources = [index for index in predecessors[pin_index] if is_computing[index]]
        other_sources = [index for index in predecessors[pin_index] if index < input_count or is_weight[index]]
        if computing_sources:
            if len(computing_sources) > 1 or other_sources:
                report.repairs["output pin with several sources: first computing node kept"] += 1
            producing_node = computing_sources[0]
            if producing_node in output_name_of_node:
                report.repairs["node feeds two output pins: second output copies it"] += 1
                pins_read_as_sum_nodes[pin_index] = output_name
                predecessors[pin_index] = [producing_node]
            else:
                output_name_of_node[producing_node] = output_name
        elif other_sources:
            report.repairs["output pin without a computing node: read as a sum node"] += 1
            pins_read_as_sum_nodes[pin_index] = output_name
            predecessors[pin_index] = other_sources
        else:
            report.repairs["output pin without a source ignored"] += 1
            continue
        outputs_seen.add(output_name)
    for pin_index in pins_read_as_sum_nodes:
        is_computing[pin_index] = True

    def is_value_source(node_index: int) -> bool:
        return node_index < input_count or is_computing[node_index]

    # Assign genome keys: the node of each output gets that output's key, every other node a hidden key.
    next_hidden_key = int(first_hidden_key) if first_hidden_key is not None else len(OUTPUT_NAMES)
    genome_key_by_index: Dict[int, int] = {
        node_index: INPUT_KEY_BY_NAME[INPUT_NAMES[node_index]] for node_index in range(input_count)
    }
    genome = UpdateRuleGenome(genome_key)
    for node_index in range(input_count, node_count):
        if not is_computing[node_index]:
            continue
        output_name = output_name_of_node.get(node_index) or pins_read_as_sum_nodes.get(node_index)
        if output_name is not None:
            node_key = OUTPUT_KEY_BY_NAME[output_name]
        else:
            node_key = next_hidden_key
            next_hidden_key += 1
        node_gene = DefaultNodeGene(node_key)
        if node_index in pins_read_as_sum_nodes:
            node_gene.bias, node_gene.response = 0.0, DEFAULT_RESPONSE
            node_gene.aggregation, node_gene.activation = "sum", "identity"
        else:
            attributes = node_attributes[node_index] if isinstance(node_attributes[node_index], dict) else {}
            _, _, aggregation_name, activation_name = type_names[node_index].split("::")
            node_gene.bias = _join_sign_and_log10(
                _scalar(attributes.get("bias_sign"), 0.0), _scalar(attributes.get("bias_log10"), 0.0)
            )
            node_gene.response = max(-30.0, min(30.0, _scalar(attributes.get("response"), DEFAULT_RESPONSE)))
            node_gene.aggregation = aggregation_name
            node_gene.activation = activation_name
        genome.nodes[node_key] = node_gene
        genome_key_by_index[node_index] = node_key
        report.computing_node_count += 1

    if OUTPUT_KEY_BY_NAME["parameter_update"] not in genome.nodes:
        raise UndecodableGraphError("nothing feeds the parameter_update pin")
    for output_name, output_key in OUTPUT_KEY_BY_NAME.items():
        if output_key not in genome.nodes:  # a state output without a pin is the constant zero
            node_gene = DefaultNodeGene(output_key)
            node_gene.bias, node_gene.response = 0.0, DEFAULT_RESPONSE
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
            targets = [
                index for index in successors[node_index] if is_computing[index] and node_index in predecessors[index]
            ]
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
                    if node_index not in pins_read_as_sum_nodes:
                        report.repairs["direct edge read as weight 1"] += 1
                    add_connection(source_index, node_index, 1.0)

    genome.fitness = None
    return genome, report


def _output_descriptions(genome, weight_decimals: Optional[int]) -> Tuple:
    """One description per output in ``OUTPUT_NAMES`` order; None for an output that is not live."""
    sources_by_target = _live_sources_by_target(genome)
    describe = _node_describer(genome, sources_by_target, weight_decimals)
    return tuple(
        describe(OUTPUT_KEY_BY_NAME[output_name]) if OUTPUT_KEY_BY_NAME[output_name] in sources_by_target else None
        for output_name in OUTPUT_NAMES
    )


def structure_form(genome) -> Tuple:
    """Aggregations, activations and wiring of every live output, without node keys and without constants.

    Each live output is written as a nested tuple of what it computes (``_node_describer``), which repeats the
    description of a node wherever the node is read. Two genomes with equal structure forms therefore compute
    the same expressions of the inputs up to weights, biases and responses, but their graphs need not have the
    same nodes. A computing node that feeds two live nodes (or an output node that feeds another live node) gives
    the same form as two copies of it, one for each, and genome_to_graph_data gives each copy a node with weight
    nodes of its own. And genome_to_graph_data leaves out a live state output that is the constant zero (no
    input, sum and identity, bias 0, default response) unless another node reads it directly, so whether a state
    output without input gives a node can depend on its bias and response, which this form ignores. Even with
    the same nodes their order in the graph and the edges can differ (see the module docstring).
    For example, the momentum seed without the connection into next_state_0 gives a graph of 14 nodes and 7
    edges with the bias of next_state_0 at 0 and one of 16 nodes and 8 edges with the bias at 0.5, and both
    genomes have one structure form. An output that is not live (``update_rule_graph.live_node_keys``) is None.
    """
    return _output_descriptions(genome, weight_decimals=None)


def canonical_form(genome, weight_decimals: int = 3) -> Tuple:
    """A key-independent description of what a genome computes, for comparing a rule with its reconstruction.

    Each live output is written as a nested tuple of its inputs, so two genomes that differ only in hidden
    node keys, in the order connections were added or in parts that cannot influence the parameter update
    compare equal. Weights and biases are compared by sign and by log10 magnitude rounded to
    ``weight_decimals``.
    """
    return _output_descriptions(genome, weight_decimals=weight_decimals)
