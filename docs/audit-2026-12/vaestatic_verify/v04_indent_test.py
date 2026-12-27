"""Finding 3, proposed change: run against a scratch copy of search_space_compression.py in which lines
1736-2174 are indented by 4 or by 8 columns (PYTHONPATH decides which copy is imported)."""
import torch
from torch_geometric.data import Batch

from vcommon import SNAPSHOT_CALLS, elg, genome_to_graph_data, neat_config, placeholder_fitness, seeds, set_seed, ssc

print("module in use:", ssc.__file__)
set_seed(7)
config = neat_config()
names, rules = seeds(config)
graphs = [genome_to_graph_data(rule) for rule in rules]
model, trainer = elg.build_vae(16, 1e-3)
decoder = model.decoder


def attribute_token_counts(graph):
    return (sum(len(attrs) + 1 for attrs in graph.node_attributes), sum(len(attrs) for attrs in graph.node_attributes))


model.eval()
for rows in (1, 3, 5):
    with torch.no_grad():
        out = model.decode(torch.randn(rows, 16))
    out = out[0] if isinstance(out, tuple) else out
    print("eval decode of %d latent rows -> %d graph(s)" % (rows, len(out)))


class TeacherTypeHead(torch.nn.Module):
    def __init__(self, queue, width):
        super().__init__()
        self.queue, self.width = list(queue), width

    def forward(self, embedding):
        logits = torch.full((self.width,), -10.0)
        logits[self.queue.pop(0)] = 10.0
        return logits + 0.0 * embedding.sum()


real_type_head = decoder.type_head
order = [0, 6, 2]
chosen = [graphs[i] for i in order]
batch = Batch.from_data_list([g.clone() for g in chosen])
per_graph_attrs = ssc.group_node_attributes(batch.node_attributes, batch.batch)
counts = [len(a) for a in per_graph_attrs]
kwargs = dict(
    teacher_attr_targets=ssc.build_teacher_attr_targets(per_graph_attrs, None, model.shared_attr_vocab),
    teacher_attr_value_targets=ssc.build_teacher_attr_value_targets(per_graph_attrs, None, model.shared_attr_vocab, max_value_dim=model.max_value_dim),
    teacher_adj_targets=ssc.build_teacher_adj_targets(batch.edge_index, batch.batch, counts),
    teacher_node_types=ssc.group_node_types(batch.node_types, batch.batch, batch.num_graphs),
)
decoder.type_head = TeacherTypeHead(batch.node_types.tolist(), real_type_head.out_features)
model.train()
decoded, aux = model.decode(torch.randn(3, 16), **kwargs)
decoder.type_head = real_type_head
tokens = [attribute_token_counts(g) for g in chosen]
print("train decode, batch node counts %s -> %d graph(s) with node counts %s | name tokens %s (all graphs %d, last graph %d) | "
      "value tokens %s (all %d, last %d)"
      % (counts, len(decoded), [len(g["node_attributes"]) for g in decoded], aux.get("attribute_tokens"),
         sum(t[0] for t in tokens), tokens[-1][0], aux.get("attr_value_tokens"), sum(t[1] for t in tokens), tokens[-1][1]))

seen = []


class RecordingList(list):
    def __getitem__(self, index):
        seen.append(index)
        return super().__getitem__(index)


trainer._compute_reconstruction_losses(batch, decoded, None, RecordingList(per_graph_attrs), teacher_node_types=kwargs["teacher_node_types"])
print("compare loop: target indices read %s; decoded node counts %s against target node counts %s"
      % (sorted(set(seen)), [len(g["node_attributes"]) for g in decoded], counts))

# one real optimizer step through OnlineTrainer.train on the three smallest seeds (batch size 16)
set_seed(11)
model, trainer = elg.build_vae(16, 1e-3)
trainer.add_data(graphs[:3], [placeholder_fitness(rules[i], i) for i in range(3)], invalid_flags=[False] * 3)
record = []
model.decoder.register_forward_hook(lambda m, i, o: record.append(o) if isinstance(o, tuple) else None)
trainer.train(epochs=3, batch_size=16, kl_weight=0.01, verbose=False)
print("OnlineTrainer.train, 3 graphs in one batch: decoded graphs per step %s | name tokens %s | mismatch skips %s (name tokens if nothing were skipped: %d)"
      % ([len(o[0]) for o in record], [o[1].get("attribute_tokens", 0) for o in record],
         [o[1].get("attr_type_mismatch_skips", 0) for o in record], sum(attribute_token_counts(g)[0] for g in graphs[:3])))
print("pin-debug snapshot calls intercepted:", len(SNAPSHOT_CALLS))
