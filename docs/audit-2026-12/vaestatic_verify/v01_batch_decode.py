"""Finding 3 (+ parts of 6): what does GraphDecoder.forward return for a batch of latent rows, and which graphs
receive attribute supervision? Unmodified repository code; the type head is temporarily replaced by a stub
that returns the teacher type so that the type-mismatch skip cannot hide attribute tokens."""
import torch
from torch_geometric.data import Batch

from vcommon import SNAPSHOT_CALLS, elg, genome_to_graph_data, neat_config, seeds, set_seed, ssc, teacher_targets

set_seed(7)
config = neat_config()
names, rules = seeds(config)
graphs = [genome_to_graph_data(rule) for rule in rules]
print("seed graphs:", [(n, int(g.node_types.numel()), int(g.edge_index.size(1))) for n, g in zip(names, graphs)])
model, trainer = elg.build_vae(16, 1e-3)
decoder = model.decoder


def attribute_token_counts(graph):
    name_tokens = sum(len([k for k in attrs if k not in ("pin_role", "pin_slot_index")]) + 1 for attrs in graph.node_attributes)
    value_tokens = sum(len(attrs) for attrs in graph.node_attributes)
    return name_tokens, value_tokens


print("name/value tokens per graph:", [attribute_token_counts(g) for g in graphs])
print("name tokens over all ten graphs:", sum(attribute_token_counts(g)[0] for g in graphs))

# (1) eval-mode decode of several latent rows
model.eval()
for rows in (1, 2, 3, 5):
    with torch.no_grad():
        out = model.decode(torch.randn(rows, 16))
    out = out[0] if isinstance(out, tuple) else out
    print("eval decode of %d latent rows -> %d graph(s)" % (rows, len(out)))

# (2) train-mode decode of a 3-graph batch, in three different orders
class TeacherTypeHead(torch.nn.Module):
    """Stands in for decoder.type_head: logits that put the teacher type first, consumed in call order."""

    def __init__(self, queue, width):
        super().__init__()
        self.queue, self.width = list(queue), width

    def forward(self, embedding):
        logits = torch.full((self.width,), -10.0)
        logits[self.queue.pop(0)] = 10.0
        return logits + 0.0 * embedding.sum()


real_type_head = decoder.type_head
width = real_type_head.out_features
for order in ([0, 6, 2], [2, 0, 6], [6, 2, 0]):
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
    decoder.type_head = TeacherTypeHead(batch.node_types.tolist(), width)
    model.train()
    decoded, aux = model.decode(torch.randn(3, 16), **kwargs)
    decoder.type_head = real_type_head
    expected_stop = sum(c + 1 for c in counts)
    expected_edge = sum(c * (c - 1) // 2 for c in counts)
    tokens = [attribute_token_counts(g) for g in chosen]
    print(
        "train decode, batch node counts %s -> %d graph(s) with node counts %s | stop tokens %d (all graphs %d) | "
        "type tokens %d (all %d) | edge tokens %d (all %d) | name tokens %s (all %d, last graph %d) | value tokens %s "
        "(all %d, last graph %d) | mismatch skips %s"
        % (
            counts, len(decoded), [len(g["node_attributes"]) for g in decoded],
            aux["node_tokens"], expected_stop, aux["node_type_tokens"], sum(counts), aux["edge_tokens"], expected_edge,
            aux.get("attribute_tokens"), sum(t[0] for t in tokens), tokens[-1][0],
            aux.get("attr_value_tokens"), sum(t[1] for t in tokens), tokens[-1][1], aux.get("attr_type_mismatch_skips"),
        )
    )

# (3) which target does _compute_reconstruction_losses pair the single decoded graph with?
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
model.train()
decoded, aux = model.decode(torch.randn(3, 16), **kwargs)
seen = {}
original_to_dense = ssc.to_dense_adj


class Spy(dict):
    pass


# The comparison loop reads decoded_graphs[i] and target_graph_attrs[i]; record the sizes it pairs.
class RecordingList(list):
    def __getitem__(self, index):
        seen.setdefault("target_index", []).append(index)
        return super().__getitem__(index)


targets = RecordingList(per_graph_attrs)
loss_adj, loss_feat = trainer._compute_reconstruction_losses(batch, decoded, None, targets, teacher_node_types=kwargs["teacher_node_types"])
print(
    "compare loop: decoded graphs %d (node count %d = last graph in batch has %d) paired with target index %s (node count %d)"
    % (len(decoded), len(decoded[0]["node_attributes"]), counts[-1], sorted(set(seen["target_index"])), counts[0])
)
print("loss_adj %.4f requires_grad=%s | loss_feat %.4f requires_grad=%s (decoder_aux=None: comparison terms only)" % (loss_adj, loss_adj.requires_grad, loss_feat, loss_feat.requires_grad))

# (4) type-mismatch skips at initialisation when each graph is decoded on its own (real type head)
skips, nodes = 0, 0
for graph in chosen:
    model.train()
    _decoded, aux = model.decode(torch.randn(1, 16), **teacher_targets(model, graph))
    skips += aux.get("attr_type_mismatch_skips", 0)
    nodes += int(graph.node_types.numel())
    print("  single-graph decode: nodes %d, name tokens %s, mismatch skips %s" % (graph.node_types.numel(), aux.get("attribute_tokens"), aux.get("attr_type_mismatch_skips")))
print("untrained model, graphs decoded one at a time: attribute supervision skipped for %d of %d nodes" % (skips, nodes))
print("pin-debug snapshot calls intercepted:", len(SNAPSHOT_CALLS), SNAPSHOT_CALLS[:10])
