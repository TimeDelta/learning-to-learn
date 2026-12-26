"""Extra measurements on the README-setting data set (300 scored rules, seed 0; cache written by v7_dataset.py).

finding 6: does the key-dependent node order show up in the real data set, and is `response` constant there?
finding 8: where do the invalid rules sit, and how are the areas tied?
"""
import pickle
from collections import defaultdict

from vcommon import *  # noqa: F401,F403
from vcommon import bridge, elg

with open(os.path.join(HERE, "dataset_rules300_seed0.pkl"), "rb") as handle:
    data = pickle.load(handle)
rules, scores, order = data["rules"], data["scores"], data["order"]
cap = elg.score_rule.__globals__["LOG_RATIO_CAP"]
test_size = max(1, len(order) // 5)
test_indices, train_indices = order[:test_size], order[test_size:]


def relabel(genome, rng):
    hidden = [key for key in genome.nodes if key >= len(OUTPUT_NAMES)]
    new_keys = hidden[:]
    rng.shuffle(new_keys)
    mapping = dict(zip(hidden, new_keys))
    clone = UpdateRuleGenome(genome.key)
    for key, node in genome.nodes.items():
        node_copy = copy.deepcopy(node)
        node_copy.key = mapping.get(key, key)
        clone.nodes[node_copy.key] = node_copy
    for (source, target), connection in genome.connections.items():
        connection_copy = copy.deepcopy(connection)
        connection_copy.key = (mapping.get(source, source), mapping.get(target, target))
        clone.connections[connection_copy.key] = connection_copy
    return clone


def target_signature(graph):
    return (tuple(graph.node_types.tolist()), tuple(sorted(edge_set(graph.edge_index))), json.dumps(graph.node_attributes, sort_keys=True))


print("=== finding 6 on the 300 rules of the README-setting data set")
graphs = [bridge.genome_to_graph_data(g) for g in rules]
sizes = [int(g.node_types.numel()) for g in graphs]
responses = Counter(round(float(node.response), 6) for g in rules for node in g.nodes.values())
hidden_counts = [sum(1 for key in g.nodes if key >= len(OUTPUT_NAMES)) for g in rules]
print(f"  VAE graph sizes: min {min(sizes)}, median {int(np.median(sizes))}, max {max(sizes)}; edge decisions in total {sum(n * (n - 1) // 2 for n in sizes)};"
      f" true edges {sum(int(g.edge_index.size(1)) for g in graphs)}; distinct node.response values: {dict(responses)}")
rng = random.Random(3)
affected, sequence_affected, with_two_hidden = 0, 0, 0
for genome, graph in zip(rules, graphs):
    if sum(1 for key in genome.nodes if key >= len(OUTPUT_NAMES)) < 2:
        continue
    with_two_hidden += 1
    reference = target_signature(graph)
    canonical = bridge.canonical_form(genome)
    changed = sequence_changed = False
    for _ in range(5):
        clone = relabel(genome, rng)
        assert bridge.canonical_form(clone) == canonical
        clone_graph = bridge.genome_to_graph_data(clone)
        if target_signature(clone_graph) != reference:
            changed = True
        if tuple(clone_graph.node_types.tolist()) != reference[0]:
            sequence_changed = True
    affected += int(changed)
    sequence_affected += int(sequence_changed)
print(f"  rules with at least two hidden nodes: {with_two_hidden}/{len(rules)}; of all {len(rules)} rules, the target graph changes under a permutation of hidden keys (5 tries each) for {affected}"
      f" ({100 * affected / len(rules):.0f}%), the node-type sequence for {sequence_affected} ({100 * sequence_affected / len(rules):.0f}%)")
# rules that are the same rule (canonical form with constants ignored) but are presented as different node sequences
groups = defaultdict(list)
for genome, graph in zip(rules, graphs):
    groups[elg._structure_only(genome)].append(tuple(graph.node_types.tolist()))
multi = {k: v for k, v in groups.items() if len(v) > 1}
split = sum(1 for v in multi.values() if len(set(v)) > 1)
print(f"  structures (constants ignored) that occur more than once: {len(multi)} (covering {sum(len(v) for v in multi.values())} rules); of these, presented with more than one node-type sequence: {split}")

print("\n=== finding 8: where the areas sit")
for label, indices in (("all 300", list(range(len(rules)))), ("240 training", train_indices), ("60 held out", test_indices)):
    area = np.array([scores[i].training_area_log_ratio for i in indices])
    valid = np.array([scores[i].valid for i in indices])
    final = np.array([scores[i].final_validation_log_ratio for i in indices]) if hasattr(scores[0], "final_validation_log_ratio") else None
    at_cap = np.isclose(area, cap)
    zero = np.isclose(area, 0.0)
    print(f"  {label}: valid {int(valid.sum())}, invalid {int((~valid).sum())} | area exactly at the cap {int(at_cap.sum())}, exactly 0 {int(zero.sum())},"
          f" invalid and neither {int(((~valid) & ~at_cap & ~zero).sum())} | invalid with area < 0: {int(((~valid) & (area < 0)).sum())} | distinct area values {len(set(np.round(area, 6)))}")
print("  score fields:", [f for f in dir(scores[0]) if not f.startswith("_")][:20])
