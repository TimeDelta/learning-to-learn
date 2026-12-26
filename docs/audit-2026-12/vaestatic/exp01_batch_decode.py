"""Exp 01: does GraphDecoder.forward decode every latent row of a batch, and which graphs get attribute losses?"""
import time

import torch
from torch_geometric.data import Batch

from common import add_rules, build, make_config, seed_everything, seed_rules, ssc
from update_rule_vae_bridge import genome_to_graph_data

seed_everything(0)
config = make_config()
names, rules = seed_rules(config)
graphs = [genome_to_graph_data(g) for g in rules]
print("seed graphs: name nodes edges")
for name, graph in zip(names, graphs):
    print(f"  {name:10s} nodes={graph.node_types.numel():3d} edges={graph.edge_index.size(1):3d}")

model, trainer = build()

# (a) eval-mode decode of a batch of 3 latents
model.eval()
with torch.no_grad():
    out = model.decode(torch.randn(3, 16))
out_graphs = out[0] if isinstance(out, tuple) else out
print("\n(a) eval decode of 3 latent rows returned", len(out_graphs), "graph(s)")

# (b) train-mode teacher-forced decode of a batch of 3 graphs: token counts per loss
batch = Batch.from_data_list([graphs[0], graphs[6], graphs[2]])  # sgd, adam, momentum
target_graph_attrs = ssc.group_node_attributes(batch.node_attributes, batch.batch)
node_counts = [len(a) for a in target_graph_attrs]
teacher_node_types = ssc.group_node_types(batch.node_types, batch.batch, batch.num_graphs)
attr_targets = ssc.build_teacher_attr_targets(target_graph_attrs, None, model.shared_attr_vocab)
value_targets = ssc.build_teacher_attr_value_targets(
    target_graph_attrs, None, model.shared_attr_vocab, max_value_dim=model.max_value_dim
)
adj_targets = ssc.build_teacher_adj_targets(batch.edge_index, batch.batch, node_counts)
model.train()
torch.manual_seed(0)
decoded, aux = model.decode(
    torch.randn(3, 16),
    teacher_attr_targets=attr_targets,
    teacher_adj_targets=adj_targets,
    teacher_attr_value_targets=value_targets,
    teacher_node_types=teacher_node_types,
)
print("\n(b) train decode of a 3-graph batch (node counts %s) returned %d graph(s)" % (node_counts, len(decoded)))
print("    decoded graph node count:", len(decoded[0]["node_attributes"]), "(last graph in batch has", node_counts[-1], ")")
expected_stop_tokens = sum(n + 1 for n in node_counts)
expected_type_tokens = sum(node_counts)
expected_edge_tokens = sum(n * (n - 1) // 2 for n in node_counts)
attr_tokens_all = sum(len(seq) for g in attr_targets for seq in g)
attr_tokens_last = sum(len(seq) for seq in attr_targets[-1])
value_tokens_all = sum(v.numel() for g in value_targets for node in g for v in node)
value_tokens_last = sum(v.numel() for node in value_targets[-1] for v in node)
print("    stop tokens      got %4d  expected for all graphs %4d" % (aux.get("node_tokens", 0), expected_stop_tokens))
print("    type tokens      got %4d  expected for all graphs %4d" % (aux.get("node_type_tokens", 0), expected_type_tokens))
print("    edge tokens      got %4d  expected for all graphs %4d" % (aux.get("edge_tokens", 0), expected_edge_tokens))
print(
    "    attr-name tokens got %4d  all graphs %4d, last graph only %4d (mismatch skips: %s)"
    % (aux.get("attribute_tokens", 0), attr_tokens_all, attr_tokens_last, aux.get("attr_type_mismatch_skips"))
)
print(
    "    attr-value tokens got %4d all graphs %4d, last graph only %4d"
    % (aux.get("attr_value_tokens", 0), value_tokens_all, value_tokens_last)
)

# (c) time one optimisation step on the ten seeds as one batch
add_rules(trainer, rules)
start = time.perf_counter()
trainer.train(epochs=3, batch_size=16, kl_weight=0.01, verbose=False)
print("\n(c) 3 epochs on 10 seed graphs in one batch: %.2f s per epoch" % ((time.perf_counter() - start) / 3))

# (d) is the attribute-name embedding that the model now uses held by the optimizer?
embedding_weight = model.shared_attr_vocab.embedding.weight
held = any(p is embedding_weight for group in trainer.optimizer.param_groups for p in group["params"])
print("\n(d) vocabulary size now", embedding_weight.shape[0], "| embedding weight held by the optimizer:", held)
print("    embedding.grad is None:", embedding_weight.grad is None)
if embedding_weight.grad is not None:
    print("    embedding.grad norm after 3 steps (never zeroed if not held): %.4f" % embedding_weight.grad.norm().item())
print("    vocabulary:", list(model.shared_attr_vocab.name_to_index))
