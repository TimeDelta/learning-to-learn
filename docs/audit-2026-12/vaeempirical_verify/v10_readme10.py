"""The README's memorization column, replicated: --rules 12 --epochs 200 (10 training rules, batch 16 = 200 optimizer steps).

Follows main() of scripts/evaluate_latent_guidance.py statement by statement up to the reconstruction row (the script's own
functions, same seeding), then measures what the trained decoder knows: teacher-forced per-decision accuracy from each
rule's latent mean against latent-blind baselines.
"""
from scipy.stats import spearmanr  # noqa: F401

from vcommon import *  # noqa: F401,F403
from vcommon import bridge, elg, ssc

start_all = time.process_time()
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
config = neat_cfg()
problems = elg.make_problems(8, random_seed=0)
tuned_seeds, _ = elg.tune_seed_learning_rates(config.genome_config, problems, 30)
rules, scores = elg.build_scored_rules(config, tuned_seeds, problems, 30, 12, 4)
order = list(range(len(rules)))
random.shuffle(order)
test_size = max(1, len(order) // 5)
test_indices, train_indices = order[:test_size], order[test_size:]
train_rules = [rules[i] for i in train_indices]
train_scores = [scores[i] for i in train_indices]
print(f"rules {len(rules)} (valid {sum(s.valid for s in scores)}), training rules {len(train_rules)}, held out {test_size}; data built in {time.process_time() - start_all:.0f} CPU s")
graphs = [bridge.genome_to_graph_data(g) for g in train_rules]
sizes = [int(g.node_types.numel()) for g in graphs]
print("  training graph sizes (nodes):", sizes, "| edge decisions", sum(n * (n - 1) // 2 for n in sizes), "| true edges", sum(int(g.edge_index.size(1)) for g in graphs))

model, trainer = elg.build_vae(16, 1e-3)
trainer.add_data(graphs, [elg.fitness_dictionary(g, s) for g, s in zip(train_rules, train_scores)], invalid_flags=[not s.valid for s in train_scores])
terms = {}
prunes = []
trainer.set_progress_callback(lambda **kw: terms.__setitem__(kw["epoch"], [round(v, 4) for v in kw["loss_terms"].values()][:4]))
trainer.set_prune_callback(lambda event: prunes.append((event["epoch"], event["active_after"])))
start = time.process_time()
trainer.train(epochs=200, batch_size=16, kl_weight=0.01, verbose=False)
print(f"trained 200 epochs = {200 * math.ceil(len(graphs) / 16)} optimizer steps in {time.process_time() - start:.0f} CPU s; loss terms [adj, attr, kl*w, fit*w] epoch 1 {terms.get(1)}, 100 {terms.get(100)}, 200 {terms.get(200)}; prunes {prunes}")

# the script's reconstruction row (lines 324-347)
train_latents = elg.encode_rules(model, train_rules)
decoded, repair_counts = elg.decode_latents(model, train_latents, config.genome_config, first_genome_key=500_000)
readable = [g for g in decoded if g is not None]
same_structure = sum(
    1 for original, genome in zip(train_rules, decoded)
    if genome is not None and bridge.canonical_form(genome, weight_decimals=0)[0] is not None
    and elg._structure_only(genome) == elg._structure_only(original)
)
mean_repairs = float(np.mean([c for c in repair_counts if c is not None])) if readable else None
print(f"script's reconstruction row: readable {len(readable)}/{len(train_rules)}, same structure {same_structure} of {len(train_rules)} (README: 0 of 10), mean repairs {mean_repairs} (README: 15.4)")

# what the decoder knows, decision by decision
names = [f"rule{i}_{n}n" for i, n in enumerate(sizes)]
totals, per_graph = evaluate(ssc, model, names, graphs, train_rules, config.genome_config, samples=3, greedy=False)
show_totals(totals, "ten training rules after 200 steps")
for name, entry in per_graph.items():
    tf = entry["tf"]
    print(f"    {name}: types {tf['type_right']}/{tf['nodes']}, edges {tf['edge_right']}/{tf['edge_total']} (true edges found {tf['true_edges_found']}/{tf['true_edges']}), true stop found {tf['true_stop_found']},"
          f" P(count and edges right) {entry['p_count_and_edges']:.3g}, sampled exact {entry['sampled']['exact']}/3")

# latent-blind baselines for these ten graphs
longest = max(sizes)
majority_right = 0
for position in range(longest):
    kinds = [int(g.node_types[position]) for g in graphs if position < int(g.node_types.numel())]
    majority_right += Counter(kinds).most_common(1)[0][1]
total_nodes = sum(sizes)
total_decisions = sum(n * (n - 1) // 2 for n in sizes)
true_edges = sum(int(g.edge_index.size(1)) for g in graphs)
print(f"latent-blind baselines: per-position majority node type {majority_right}/{total_nodes} = {majority_right / total_nodes:.4f}; 'no edge' {total_decisions - true_edges}/{total_decisions} = {1 - true_edges / total_decisions:.4f};"
      f" 'never stop' {total_nodes}/{total_nodes + len(sizes)} = {total_nodes / (total_nodes + len(sizes)):.4f}")
print(f"total {time.process_time() - start_all:.0f} CPU s")
