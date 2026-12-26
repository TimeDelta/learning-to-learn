"""Task 5: audit of the bridge representation (no training)."""
from common import *  # noqa: F401,F403
import itertools

config = neat_config()
seeds = seed_genomes(config)
bridge.register_update_rule_vocabulary()
print("node types registered in genes.NODE_TYPE_OPTIONS:", len(genes.NODE_TYPE_OPTIONS))
print("  of which update-rule types:", sum(1 for name in genes.NODE_TYPE_OPTIONS if name.startswith(bridge.NODE_TYPE_PREFIX)))
print("  computing-node types (aggregation x activation):", len(bridge.COMPUTING_NODE_TYPES))

model, trainer = elg.build_vae(16, 1e-3)
decoder = model.decoder
print(
    "decoder limits: max_nodes=%d max_edges_per_node=%d max_edges_per_graph=%d max_attributes_per_node=%d "
    "min_pin_nodes=%d required_inputs=%d required_output_slots=%s edge_threshold=%.2f"
    % (
        decoder.max_nodes,
        decoder.max_edges_per_node,
        decoder.max_edges_per_graph,
        decoder.max_attributes_per_node,
        decoder.min_pin_nodes,
        decoder.required_input_count,
        decoder.required_output_slots,
        decoder.edge_threshold,
    )
)
print("decoder parameter count:", sum(p.numel() for p in decoder.parameters()))
print("encoder parameter count:", sum(p.numel() for p in model.graph_encoder.parameters()))

print("\nseed -> VAE graph size")
print("name        genome_nodes conns | vae_nodes weight_nodes computing edges | edge_decisions positives density | repairs_on_true_graph round_trip_exact")
total_decisions = 0
for name, genome in seeds.items():
    graph = bridge.genome_to_graph_data(genome)
    node_count = graph.node_types.numel()
    names = [type_name(i) for i in graph.node_types.tolist()]
    weight_nodes = sum(1 for n in names if n == "weight")
    computing = sum(1 for n in names if n.startswith("node::"))
    edges = graph.edge_index.size(1)
    decisions = node_count * (node_count - 1) // 2
    total_decisions += decisions
    back, report = bridge.graph_to_genome(graph.node_types, graph.edge_index, graph.node_attributes, config.genome_config, 0)
    exact = bridge.canonical_form(back, weight_decimals=6) == bridge.canonical_form(genome, weight_decimals=6)
    print(
        f"{name:11s} {len(genome.nodes):5d} {len(genome.connections):11d} | {node_count:9d} {weight_nodes:12d} {computing:9d} {edges:5d} |"
        f" {decisions:14d} {edges:9d} {edges / decisions:7.3f} | {dict(report.repairs)} {exact}"
    )
print("total edge decisions over the ten seeds:", total_decisions)

print("\nnode sequence of three seeds (index:type), weight node = 'weight'")
for name in ("sgd", "momentum", "adam"):
    graph = bridge.genome_to_graph_data(seeds[name])
    print(name, [f"{i}:{type_name(t)}" for i, t in enumerate(graph.node_types.tolist())][8:])
    print("   edges", sorted(edge_set(graph.edge_index)))
    print("   attrs", [a for a in graph.node_attributes[8:]][:6])

# ---- is the node order canonical? relabel hidden node keys and compare the sequence the decoder is taught
print("\ncanonical order test: relabel hidden node keys (same rule, same canonical_form), compare target sequences")


def relabel(genome, permutation_seed):
    rng = random.Random(permutation_seed)
    hidden = [key for key in genome.nodes if key >= len(OUTPUT_NAMES)]
    shuffled = hidden[:]
    rng.shuffle(shuffled)
    mapping = dict(zip(hidden, shuffled))
    clone = UpdateRuleGenome(genome.key)
    for key, node in genome.nodes.items():
        new_node = copy.deepcopy(node)
        new_node.key = mapping.get(key, key)
        clone.nodes[new_node.key] = new_node
    for (source, target), connection in genome.connections.items():
        new_key = (mapping.get(source, source), mapping.get(target, target))
        new_connection = copy.deepcopy(connection)
        new_connection.key = new_key
        clone.connections[new_key] = new_connection
    return clone


def sequence_signature(graph):
    return (tuple(graph.node_types.tolist()), tuple(sorted(edge_set(graph.edge_index))), json.dumps(graph.node_attributes, sort_keys=True))


for name, genome in seeds.items():
    hidden_count = sum(1 for key in genome.nodes if key >= len(OUTPUT_NAMES))
    reference = bridge.canonical_form(genome)
    signatures = set()
    type_sequences = set()
    for permutation_seed in range(50):
        clone = relabel(genome, permutation_seed)
        assert bridge.canonical_form(clone) == reference
        graph = bridge.genome_to_graph_data(clone)
        signatures.add(sequence_signature(graph))
        type_sequences.add(tuple(graph.node_types.tolist()))
    print(f"{name:11s} hidden nodes {hidden_count:2d}: distinct target graphs over 50 key relabelings = {len(signatures):2d}, distinct node-type sequences = {len(type_sequences):2d}")

# ---- the same check on mutated rules: does one mutation leave the prefix of the sequence unchanged?
seed_everything(0)
changed_prefix = 0
total = 0
first_change_positions = []
for name, genome in seeds.items():
    base_types = bridge.genome_to_graph_data(genome).node_types.tolist()
    for _ in range(20):
        child = copy.deepcopy(genome)
        child.mutate(config.genome_config)
        if bridge.canonical_form(child) == bridge.canonical_form(genome):
            continue
        try:
            child_types = bridge.genome_to_graph_data(child).node_types.tolist()
        except ValueError:
            continue
        total += 1
        common = min(len(base_types), len(child_types))
        first = next((i for i in range(common) if base_types[i] != child_types[i]), common)
        first_change_positions.append(first / max(1, len(base_types)))
print(
    f"\none-mutation children that differ from the parent: {total}; "
    f"median relative position of the first changed node type = {np.median(first_change_positions):.2f} "
    f"(0 = start of sequence, 1 = only appended at the end); "
    f"share whose change starts in the first half: {np.mean([p < 0.5 for p in first_change_positions]):.2f}"
)
