"""Task 6 measurements (no VAE training) and tables assembled from the result_*.json files of this directory."""
from common import *  # noqa: F401,F403
from evolve_update_rules import structure_signature

config = neat_config()
seeds = seed_genomes(config)

# ---- 1. what a latent-blind decoder scores on node types (three-graph set)
names3 = ["sgd", "sign_sgd", "momentum"]
sequences = [bridge.genome_to_graph_data(seeds[name]).node_types.tolist() for name in names3]
right = total = 0
for position in range(max(len(s) for s in sequences)):
    present = [s[position] for s in sequences if position < len(s)]
    majority = Counter(present).most_common(1)[0][1]
    right += majority
    total += len(present)
edges_total = sum(len(s) * (len(s) - 1) // 2 for s in sequences)
edges_positive = sum(bridge.genome_to_graph_data(seeds[name]).edge_index.size(1) for name in names3)
print(f"1. latent-blind baselines on {names3}: per-position majority node type = {right}/{total} = {right / total:.4f};"
      f" 'no edge anywhere' edge accuracy = {(edges_total - edges_positive)}/{edges_total} = {1 - edges_positive / edges_total:.4f}")

# ---- 2. floor of the attribute-value MSE when all attributes of a node share one predicted value
print("2. attribute-value MSE floor if every attribute of a node must take one shared value (value head is not told the attribute name)")
for name in ("sgd", "sign_sgd", "momentum", "adam"):
    graph = bridge.genome_to_graph_data(seeds[name])
    squared = count = 0.0
    for attributes in graph.node_attributes:
        values = list(attributes.values())
        if not values:
            continue
        mean = sum(values) / len(values)
        squared += sum((v - mean) ** 2 for v in values)
        count += len(values)
    print(f"   {name:9s} floor = {squared / count:.3f} over {int(count)} values")

# ---- 3. tables from saved runs
print("3. free-running greedy decode vs target, per graph, at 200 epochs (from result_*.json)")
for label in ("baseline_1graph_sgd_200ep", "noprune", "kl0", "latent64", "recon10"):
    path = os.path.join(SCRATCH, f"result_{label}.json")
    if not os.path.exists(path):
        continue
    with open(path) as handle:
        result = json.load(handle)
    for graph_name, entry in result["per_graph"].items():
        comparison = entry["greedy_vs_target"]
        print(
            f"   {label:26s} {graph_name:9s} nodes {comparison['decoded_nodes']}/{comparison['target_nodes']} first type diff at {comparison['first_type_difference']}"
            f" types {comparison['type_matches_on_common_prefix']} edges decoded {comparison['decoded_edges']} missing {comparison['missing_edges']}/{comparison['target_edges']} extra {comparison['extra_edges']}"
            f" attr-name sets {comparison['attribute_name_sets_equal']} values<=0.05 {comparison['values_within_0.05']} slots {comparison['output_slots_right']}"
            f" | sampled: distinct outputs {entry['sampled_distinct_outputs']}/{entry['sampled_decodes']}, node counts min/med/max {entry['sampled_node_counts_min_median_max']},"
            f" P(count right)={entry['p_sampled_node_count_right']:.3g} P(count+edges right)={entry['p_sampled_node_count_and_edges_right']:.3g}"
        )

# ---- 4. one-mutation children: how many are the parent again, and is the novelty count key-dependent?
print("4. one-mutation children of the ten seeds (the script's mutation baseline: copy, mutate once)")
seed_everything(0)
classes = Counter()
key_based_new, key_free_new = set(), set()
key_based_changed = 0
children = []
for name, parent in seeds.items():
    parent_form = bridge.canonical_form(parent)
    parent_structure = elg._structure_only(parent)
    parent_signature = structure_signature(parent)
    for index in range(40):
        child = copy.deepcopy(parent)
        child.key = 900_000 + len(children)
        child.mutate(config.genome_config)
        try:
            child_form = bridge.canonical_form(child)
            child_structure = elg._structure_only(child)
        except Exception:
            classes["cyclic or unreadable"] += 1
            continue
        if child_form == parent_form:
            kind = "identical to parent (same canonical form)"
        elif child_structure == parent_structure:
            kind = "same structure, a constant changed"
        else:
            kind = "structure changed"
            key_free_new.add(child_structure)
        classes[kind] += 1
        if structure_signature(child) != parent_signature:
            key_based_changed += 1
            key_based_new.add(structure_signature(child))
        children.append((name, kind, child))
total_children = sum(classes.values())
print(f"   {total_children} children: {dict(classes)}")
print(f"   children whose key-based structure_signature differs from the parent's: {key_based_changed};"
      f" distinct signatures among them: {len(key_based_new)} (key-based, as the script counts 'new structures')"
      f" vs distinct key-independent structures among structure-changed children: {len(key_free_new)}")

# a decoded genome gets hidden keys >= 1_000_000, so its signature can never equal a known one if it has a hidden node
momentum_graph = bridge.genome_to_graph_data(seeds["momentum"])
round_trip, _ = bridge.graph_to_genome(
    momentum_graph.node_types, momentum_graph.edge_index, momentum_graph.node_attributes, config.genome_config,
    genome_key=1, first_hidden_key=1_000_000,
)
print("   momentum seed, exact round trip through the bridge with the script's first_hidden_key: canonical form equal =",
      bridge.canonical_form(round_trip) == bridge.canonical_form(seeds["momentum"]),
      "| structure_signature equal =", structure_signature(round_trip) == structure_signature(seeds["momentum"]),
      "(so a perfectly reconstructed known rule would be counted as a 'new structure')")

# validity by class on a subsample (8 meta-train problems, 30 steps, as the script)
problems = elg.make_problems(8, random_seed=0)
random.seed(1)
sample = random.sample(children, 60)
start = time.perf_counter()
valid_by_class, count_by_class = Counter(), Counter()
for name, kind, child in sample:
    score = elg.score_rule(child, config.genome_config, problems, 30)
    count_by_class[kind] += 1
    valid_by_class[kind] += int(score.valid)
print(f"   validity of 60 sampled children ({time.perf_counter() - start:.0f} s): "
      + "; ".join(f"{kind}: {valid_by_class[kind]}/{count_by_class[kind]} valid" for kind in count_by_class))
parents_valid = sum(int(elg.score_rule(parent, config.genome_config, problems, 30).valid) for parent in seeds.values())
print(f"   default-learning-rate seeds valid: {parents_valid}/10")
