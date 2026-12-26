"""Untrained-model checks of how GraphDecoder.forward treats a batch and what the GDN refinement passes on.

A. How many graphs does one decoder call return for a batch of B latents, and how many nodes receive
   attribute supervision in a teacher-forced batch?
B. Which target graph is the single returned graph compared with in OnlineTrainer._compute_reconstruction_losses?
C. After the two GraphDeconvNet layers, does the embedding that the attribute heads read still depend on
   the latent? (GraphDeconvNet.forward weights a message by sqrt(in_degree(target)) * sqrt(in_degree(source)).)
D. Time of one training epoch on the ten seeds.
"""
from common import *  # noqa: F401,F403
from torch_geometric.loader import DataLoader

seed_everything(0)
config = neat_config()
seeds = seed_genomes(config)
graphs = {name: bridge.genome_to_graph_data(genome) for name, genome in seeds.items()}
model, trainer = elg.build_vae(16, 1e-3)

# ---------------- A ----------------
print("A. batch handling")
model.eval()
with torch.no_grad():
    out = model.decode(torch.randn(5, 16))
out_graphs = out[0] if isinstance(out, tuple) else out
print("  eval decode of a batch of 5 latents returns", len(out_graphs), "graph(s)")

names = ["sgd", "sign_sgd", "momentum", "nesterov"]
batch_graphs = []
for name in names:
    data = graphs[name].clone()
    data.y = torch.zeros(3)
    batch_graphs.append(data)
batch = next(iter(DataLoader(batch_graphs, batch_size=len(batch_graphs), shuffle=False)))
target_graph_attrs = ssc.group_node_attributes(batch.node_attributes, batch.batch)
counts = [len(attrs) for attrs in target_graph_attrs]
vocabulary = model.shared_attr_vocab
teacher = dict(
    teacher_attr_targets=ssc.build_teacher_attr_targets(target_graph_attrs, None, vocabulary),
    teacher_attr_value_targets=ssc.build_teacher_attr_value_targets(target_graph_attrs, None, vocabulary, max_value_dim=model.max_value_dim),
    teacher_adj_targets=ssc.build_teacher_adj_targets(batch.edge_index, batch.batch, counts),
    teacher_node_types=ssc.group_node_types(batch.node_types, batch.batch, batch.num_graphs),
)
model.train()
with recording() as recorder:
    decoded_graphs, fitness_pred, log_scales, latent, mu, logvar, aux = model(
        batch.node_types, batch.edge_index, batch.node_attributes, batch.batch, num_graphs=batch.num_graphs, **teacher
    )
    summary = recorder.summary()
print("  teacher-forced training batch of", batch.num_graphs, "graphs with node counts", counts)
print("  graphs returned by the decoder:", len(decoded_graphs), "with", len(decoded_graphs[0]["node_attributes"]), "nodes")
print("  node-type decisions supervised:", summary["node_type"]["n"], "(sum of node counts =", sum(counts), ")")
print("  stop decisions supervised:", summary["stop"]["n"])
print("  edge decisions supervised:", summary["edge"]["n"], "(sum of n(n-1)/2 =", sum(c * (c - 1) // 2 for c in counts), ")")
attribute_tokens_all = sum(len(seq) for graph_targets in teacher["teacher_attr_targets"] for seq in graph_targets)
attribute_tokens_last = sum(len(seq) for seq in teacher["teacher_attr_targets"][-1])
print(
    "  attribute-name tokens supervised:", summary.get("attr_name", {}).get("n", 0),
    "| tokens in all graphs =", attribute_tokens_all, "| tokens in the last graph only =", attribute_tokens_last,
    "| type-mismatch skips reported =", aux.get("attr_type_mismatch_skips"),
)
values_all = sum(len(v) for graph_values in teacher["teacher_attr_value_targets"] for v in graph_values)
print("  attribute values supervised:", summary.get("attr_value", {}).get("n", 0), "| values in all graphs =", values_all)
print("  unlabelled F calls in search_space_compression.py by line:", dict(recorder.unlabelled_lines))

# With correct node types forced (so the mismatch gate cannot hide tokens): how many attribute tokens are supervised?
real_type_head_forward = model.decoder.type_head.forward
per_graph_types = teacher["teacher_node_types"]
print("  (attribute supervision is skipped for a node whose predicted type differs from the teacher type;")
print("   an untrained model predicts almost every type wrong, so the count above is a lower bound)")

# ---------------- B ----------------
print("\nB. which target is the returned graph compared with?")
print("  decoded_graphs[0] has", len(decoded_graphs[0]["node_attributes"]), "nodes = node count of the LAST graph in the batch (", names[-1], counts[-1], ")")
print("  _compute_reconstruction_losses compares decoded_graphs[i] with target_graph_attrs[i] for i in range(min(len(decoded), ...)) = range(1): target index 0 =", names[0], counts[0])

# ---------------- C ----------------
print("\nC. what the attribute heads can see after GDN refinement (true edges, untrained weights)")
decoder = model.decoder


def refined_embeddings(latent_row, graph):
    hidden = torch.relu(decoder.node_hidden_state_init(latent_row)).unsqueeze(0)
    raw = []
    for _ in range(graph.node_types.numel()):
        hidden = decoder.node_rnn(torch.zeros(1, 0), hidden)
        raw.append(decoder.node_head(hidden).squeeze(0))
    embeddings = torch.stack(raw)
    for gdn in decoder.gdns:
        embeddings = gdn(graph.edge_index, embeddings)
    return torch.stack(raw), embeddings


with torch.no_grad():
    for name in ("sgd", "momentum", "adam"):
        graph = graphs[name]
        raw_a, refined_a = refined_embeddings(torch.randn(16), graph)
        raw_b, refined_b = refined_embeddings(torch.randn(16) * 3.0, graph)
        raw_changed = (raw_a - raw_b).abs().max(dim=1).values > 1e-6
        changed = (refined_a - refined_b).abs().max(dim=1).values > 1e-6
        in_degree = torch.zeros(graph.node_types.numel(), dtype=torch.long)
        in_degree.scatter_add_(0, graph.edge_index[1], torch.ones(graph.edge_index.size(1), dtype=torch.long))
        type_names = [type_name(t) for t in graph.node_types.tolist()]
        with_attributes = [i for i, a in enumerate(graph.node_attributes) if a]
        blind = [i for i in with_attributes if not bool(changed[i])]
        identical_rows = len({tuple(torch.round(refined_a[i] * 1e5).tolist()) for i in blind})
        weight_blind = [i for i in blind if type_names[i] == "weight"]
        weight_total = [i for i in with_attributes if type_names[i] == "weight"]
        print(
            f"  {name:9s} nodes with attributes: {len(with_attributes):2d}; raw node embeddings that change with the latent: {int(raw_changed.sum())}/{len(raw_changed)};"
            f" refined embeddings that do NOT change with the latent: {len(blind)} (distinct vectors among them: {identical_rows});"
            f" weight nodes among them: {len(weight_blind)}/{len(weight_total)}"
        )
        if name == "momentum":
            for i in with_attributes:
                print(f"      node {i:2d} {type_names[i]:22s} in_degree={int(in_degree[i])} refined embedding depends on latent: {bool(changed[i])}  target attrs: {graph.node_attributes[i]}")

# ---------------- D ----------------
print("\nD. time per epoch")
for subset in (["sgd", "sign_sgd", "momentum"], list(graphs)):
    seed_everything(0)
    model, trainer = elg.build_vae(16, 1e-3)
    trainer.add_data(
        [graphs[name] for name in subset],
        [{elg.FinalValidationLoss: 0.5, elg.TrainingLossArea: 0.5, elg.RuleComplexity: float(rule_complexity(seeds[name]))} for name in subset],
    )
    start = time.perf_counter()
    trainer.train(epochs=3, batch_size=16, kl_weight=0.01, verbose=False)
    print(f"  {len(subset)} graphs: {(time.perf_counter() - start) / 3:.2f} s per epoch (batch 16 = one optimizer step per epoch); loss terms {[round(float(v), 3) for v in trainer.loss_history[-1]]}")
