"""Extra cheap checks.

A. finding 2 side observation: does the repo GDN's positive-power degree factor amplify embeddings when the decoder
   emits spurious edges (as it did at step 100 of my momentum run: edge accuracy 0.74)?
B. finding 3: the auditor's exact line range (1736-2144) moved into the loop: supervised attribute tokens of a batch.
C. finding 6: CPU seconds per optimizer step for the ten seeds at batch 16 (auditor: 1.77 s).
D. finding 4: README step counts.
"""
from torch_geometric.loader import DataLoader

from vcommon import *  # noqa: F401,F403
from vcommon import ssc

cfg, seeds, names, genomes, graphs, fitness = seed_data()
graph_by_name = dict(zip(names, graphs))

print("=== A. GDN output size with spurious edges (17-node momentum seed, random raw embeddings, fresh GDN weights)")
torch.manual_seed(0)
graph = graph_by_name["momentum"]
n = int(graph.node_types.numel())
true_edges = [tuple(e) for e in graph.edge_index.t().tolist()]
rng = random.Random(0)
candidates = [(i, j) for j in range(n) for i in range(j) if (i, j) not in true_edges]
spurious = rng.sample(candidates, 33)
dense = [(i, j) for j in range(n) for i in range(j)]
raw = torch.randn(n, 128)
for label, module in (("repo GDN", ssc), ("proposed GDN (p2)", ssc_variant("p2"))):
    torch.manual_seed(1)
    layers = [module.GraphDeconvNet(128, 128) for _ in range(2)]
    row = []
    for edge_label, edge_list in (("no edges", []), ("true 8 edges", true_edges), ("6 true + 33 spurious", true_edges[:6] + spurious), ("all 136 pairs", dense)):
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().reshape(2, -1)
        x = raw
        with torch.no_grad():
            for layer in layers:
                x = layer(edge_index, x)
        row.append(f"{edge_label}: mean |x| {float(x.abs().mean()):.3g}, max {float(x.abs().max()):.3g}")
    print(f"  {label}: " + "; ".join(row))

print("\n=== B. finding 3, auditor's line range 1736-2144")


class ScriptedTypeHead(torch.nn.Module):
    def __init__(self, sequence, type_count):
        super().__init__()
        self.sequence, self.type_count, self.position = list(sequence), type_count, 0
        self.out_features = type_count

    def forward(self, _):
        logits = torch.full((self.type_count,), -20.0)
        logits[self.sequence[self.position]] = 20.0
        self.position += 1
        return logits


def teacher_batch(module, model, batch_names):
    data_list = []
    for name in batch_names:
        data = graph_by_name[name].clone()
        data.y = torch.zeros(3)
        data_list.append(data)
    batch = next(iter(DataLoader(data_list, batch_size=len(data_list), shuffle=False)))
    attrs = module.group_node_attributes(batch.node_attributes, batch.batch)
    counts = [len(a) for a in attrs]
    vocabulary = model.shared_attr_vocab
    teacher = dict(
        teacher_attr_targets=module.build_teacher_attr_targets(attrs, None, vocabulary),
        teacher_attr_value_targets=module.build_teacher_attr_value_targets(attrs, None, vocabulary, max_value_dim=model.max_value_dim),
        teacher_adj_targets=module.build_teacher_adj_targets(batch.edge_index, batch.batch, counts),
        teacher_node_types=module.group_node_types(batch.node_types, batch.batch, batch.num_graphs),
    )
    real_head = model.decoder.type_head
    model.decoder.type_head = ScriptedTypeHead(batch.node_types.tolist(), real_head.out_features)
    model.train()
    with torch.no_grad():
        decoded, fit, scales, latent, mu, logvar, aux = model(
            batch.node_types, batch.edge_index, batch.node_attributes, batch.batch, num_graphs=batch.num_graphs, **teacher
        )
    model.decoder.type_head = real_head
    tokens = [sum(len(seq) for seq in g) for g in teacher["teacher_attr_targets"]]
    values = [sum(len(v) for v in g) for g in teacher["teacher_attr_value_targets"]]
    return counts, decoded, aux, tokens, values


batch_names = ["sgd", "sign_sgd", "momentum", "nesterov"]
for label, module in (("repo", ssc), ("lines 1736-2144 in the loop", ssc_variant("p3", p3_last_line=2144))):
    seed_all(0)
    model, _ = build_vae(module)
    counts, decoded, aux, tokens, values = teacher_batch(module, model, batch_names)
    print(f"  {label}: graphs returned {len(decoded)} (node counts {[len(g['node_attributes']) for g in decoded]}) for targets {counts};"
          f" attribute-name tokens supervised {aux.get('attribute_tokens', 0)} of {sum(tokens)}; values {aux.get('attr_value_tokens', 0)} of {sum(values)};"
          f" node-type tokens {aux.get('node_type_tokens')}; edge tokens {aux.get('edge_tokens')}")

print("\n=== C. CPU seconds per optimizer step, ten seeds, batch 16 (script defaults)")
seed_all(0)
model, trainer = build_vae(ssc)
trainer.add_data(graphs, fitness)
stamps = []
trainer.set_progress_callback(lambda **kwargs: stamps.append((time.process_time(), time.perf_counter())))
start = (time.process_time(), time.perf_counter())
trainer.train(epochs=4, batch_size=16, kl_weight=0.01, fitness_weight=1.5, verbose=False)
points = [start] + stamps
cpu = [b[0] - a[0] for a, b in zip(points, points[1:])]
wall = [b[1] - a[1] for a, b in zip(points, points[1:])]
print(f"  per-epoch (= per-step) CPU seconds {[round(v, 2) for v in cpu]}, wall {[round(v, 2) for v in wall]}; nodes in the batch {sum(int(g.node_types.numel()) for g in graphs)},"
      f" edge decisions {sum(int(g.node_types.numel()) * (int(g.node_types.numel()) - 1) // 2 for g in graphs)}")

print("\n=== D. README step counts")
for rules, epochs in ((10, 200), (300, 30)):
    test = max(1, rules // 5) if rules > 10 else 0
    print(f"  {rules} rules, {epochs} epochs: if all {rules} are trained on: {math.ceil(rules / 16) * epochs} steps; with a 20% hold-out ({rules - max(1, rules // 5)} training rules): {math.ceil((rules - max(1, rules // 5)) / 16) * epochs} steps")
