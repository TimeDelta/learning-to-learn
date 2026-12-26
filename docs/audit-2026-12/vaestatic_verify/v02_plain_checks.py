"""Quick checks on unmodified code for findings 2 (GDN, identical values), 6 (loss assembly, prune counter)
and 7 (resize_bottleneck, optimizer/embedding, TasksEncoder, teacher_force_pass)."""
import math

import torch
from torch_geometric.data import Batch

from vcommon import (
    SNAPSHOT_CALLS, elg, genome_to_graph_data, neat_config, placeholder_fitness, seeds, set_seed, ssc, teacher_targets,
)

set_seed(11)
config = neat_config()
names, rules = seeds(config)
graphs = [genome_to_graph_data(rule) for rule in rules]


def batch_kwargs(model, chosen):
    batch = Batch.from_data_list([g.clone() for g in chosen])
    per_graph_attrs = ssc.group_node_attributes(batch.node_attributes, batch.batch)
    counts = [len(a) for a in per_graph_attrs]
    kwargs = dict(
        teacher_attr_targets=ssc.build_teacher_attr_targets(per_graph_attrs, None, model.shared_attr_vocab),
        teacher_attr_value_targets=ssc.build_teacher_attr_value_targets(per_graph_attrs, None, model.shared_attr_vocab, max_value_dim=model.max_value_dim),
        teacher_adj_targets=ssc.build_teacher_adj_targets(batch.edge_index, batch.batch, counts),
        teacher_node_types=ssc.group_node_types(batch.node_types, batch.batch, batch.num_graphs),
    )
    return batch, per_graph_attrs, kwargs


class TeacherTypeHead(torch.nn.Module):
    def __init__(self, queue, width):
        super().__init__()
        self.queue, self.width = list(queue), width

    def forward(self, embedding):
        logits = torch.full((self.width,), -10.0)
        logits[self.queue.pop(0)] = 10.0
        return logits + 0.0 * embedding.sum()


print("==== 7a: resize_bottleneck after one prune")
model, trainer = elg.build_vae(16, 1e-3)
try:
    model.resize_bottleneck()
    print("  resize_bottleneck with nothing pruned: returned without error")
except Exception as error:  # noqa: BLE001
    print("  resize_bottleneck with nothing pruned raised", type(error).__name__, error)
with torch.no_grad():
    model.log_alpha_g[3] = 0.5
model.prune_latent_dims(num_prune=1)
print("  mask after prune_latent_dims:", model.graph_latent_mask.tolist())
for label, call in (("model.resize_bottleneck()", model.resize_bottleneck), ("trainer.resize_bottleneck()", trainer.resize_bottleneck)):
    try:
        call()
        print("  %s returned without error" % label)
    except Exception as error:  # noqa: BLE001
        print("  %s raised %s: %s" % (label, type(error).__name__, error))
print("  after the failed call: encoder lin_mu out_features", model.graph_encoder.lin_mu.out_features,
      "| decoder init in_features", model.decoder.node_hidden_state_init.in_features, "| mask size", model.graph_latent_mask.numel())

print("==== 7f: TasksEncoder.reparameterize")
encoder = ssc.TasksEncoder(hidden_dim=8, latent_dim=4, type_embedding_dim=3)
try:
    encoder.reparameterize(torch.zeros(1, 4), torch.zeros(1, 4))
    print("  returned without error")
except Exception as error:  # noqa: BLE001
    print("  raised %s: %s" % (type(error).__name__, error))

print("==== 7b: optimizer versus the attribute embedding (three smallest seeds, batch size 16)")
set_seed(11)
model, trainer = elg.build_vae(16, 1e-3)
small = graphs[:3]
trainer.add_data(small, [placeholder_fitness(rules[i], i) for i in range(3)], invalid_flags=[False] * 3)
vocab = model.shared_attr_vocab
first = vocab.embedding.weight
print("  before training: rows %d, held by optimizer %s" % (first.shape[0], any(p is first for g in trainer.optimizer.param_groups for p in g["params"])))
trainer.train(epochs=1, batch_size=16, kl_weight=0.01, verbose=False)
after_one = vocab.embedding.weight
snapshot = after_one.detach().clone()
grad_one = None if after_one.grad is None else float(after_one.grad.norm())
other_before = model.decoder.attr_name_head.weight.detach().clone()
trainer.train(epochs=25, batch_size=16, kl_weight=0.01, verbose=False)
after_many = vocab.embedding.weight
print("  after 1 step: rows %d, same Parameter as before %s, held by optimizer %s, |grad| %s"
      % (after_one.shape[0], after_one is first, any(p is after_one for g in trainer.optimizer.param_groups for p in g["params"]), grad_one))
rows = snapshot.shape[0]
print("  after 26 steps: rows %d, Parameter unchanged since step 1 %s, first %d rows bit-identical to step 1 %s, |grad| %.4f (never zeroed)"
      % (after_many.shape[0], after_many is after_one, rows, torch.equal(after_many.detach()[:rows], snapshot), float(after_many.grad.norm())))
print("  control, attr_name_head weight changed over the same 25 steps:", not torch.equal(model.decoder.attr_name_head.weight.detach(), other_before))
print("  vocabulary:", list(vocab.name_to_index))

print("==== 7f: teacher_force_pass, which teacher-forced losses does the decoder return?")
keys = {}
def remember(_module, _inputs, output):
    if isinstance(output, tuple):
        keys["last"] = sorted(output[1])


handle = model.decoder.register_forward_hook(remember)
trainer.train(epochs=1, batch_size=16, kl_weight=0.01, verbose=False)
print("  train():              ", keys.pop("last"))
trainer.teacher_force_pass(epochs=1, batch_size=16, verbose=False)
print("  teacher_force_pass(): ", keys.pop("last"))
handle.remove()

print("==== 6.1 / 6.2: loss assembly on a batch of three graphs (13, 44, 17 nodes)")
set_seed(5)
model, trainer = elg.build_vae(16, 1e-3)
chosen = [graphs[0], graphs[6], graphs[2]]
batch, per_graph_attrs, kwargs = batch_kwargs(model, chosen)
model.train()
decoded, aux = model.decode(torch.randn(3, 16), **kwargs)
adj_with, feat_with = trainer._compute_reconstruction_losses(batch, decoded, aux, per_graph_attrs, teacher_node_types=kwargs["teacher_node_types"])
adj_without, feat_without = trainer._compute_reconstruction_losses(batch, decoded, None, per_graph_attrs, teacher_node_types=kwargs["teacher_node_types"])
stop = float(aux["node_loss"]) / aux["node_tokens"]
edge = float(aux["edge_loss"]) / aux["edge_tokens"]
kind = float(aux["node_type_loss"]) / aux["node_type_tokens"]
print("  mean stop BCE %.4f + mean edge BCE %.4f = %.4f ; contribution to loss_adj %.4f (= sum / %d graphs: %.4f)"
      % (stop, edge, stop + edge, float(adj_with - adj_without), batch.num_graphs, (stop + edge) / batch.num_graphs))
print("  mean type CE %.4f ; contribution to loss_feat %.4f" % (kind, float(feat_with - feat_without)))
print("  comparison-only parts: loss_adj %.4f requires_grad %s | loss_feat %.4f requires_grad %s"
      % (float(adj_without), adj_without.requires_grad, float(feat_without), feat_without.requires_grad))
# gradient reaching the node GRU from each half of the loss
model.zero_grad()
adj_with.backward(retain_graph=True)
g_adj = float(torch.cat([p.grad.view(-1) for p in model.decoder.node_rnn.parameters()]).norm())
model.zero_grad()
feat_with.backward()
g_feat = float(torch.cat([p.grad.view(-1) for p in model.decoder.node_rnn.parameters()]).norm())
print("  |d loss_adj / d node_rnn| %.4f   |d loss_feat / d node_rnn| %.4f" % (g_adj, g_feat))
# a perfect reconstruction still pays a constant
target = graphs[0]
perfect = [{"node_types": target.node_types, "edge_index": target.edge_index, "node_attributes": [dict(a) for a in target.node_attributes]}]
one = Batch.from_data_list([target.clone()])
adj_perfect, feat_perfect = trainer._compute_reconstruction_losses(one, perfect, None, [target.node_attributes], teacher_node_types=[target.node_types])
pairs = 13 * 12 // 2
expected = ((pairs - 2) * math.log(2.0) + 2 * math.log(1 + math.exp(-1.0))) / pairs
print("  decoded graph identical to the target (sgd): loss_adj %.4f (expected from BCE-with-logits on 0/1 inputs %.4f), loss_feat %.4f"
      % (float(adj_perfect), expected, float(feat_perfect)))

print("==== 6.5: train() restarts its epoch counter, last_prune_epoch persists")
set_seed(3)
model, trainer = elg.build_vae(16, 1e-3)
trainer.add_data(small, [placeholder_fitness(rules[i], i) for i in range(3)], invalid_flags=[False] * 3)
with torch.no_grad():
    model.log_alpha_g.fill_(0.1)  # every dimension has precision > 1, so each prune call can remove one
events = []
trainer.set_prune_callback(lambda info: events.append((info["epoch"], info["active_before"], info["active_after"])))
trainer.set_progress_callback(lambda **info: setattr(trainer, "initial_loss", 1e12))  # threshold test always true
for call in (1, 2, 3):
    events.clear()
    trainer.train(epochs=12, batch_size=16, kl_weight=0.01, verbose=False)
    print("  call %d (12 epochs): prunes at local epochs %s | trainer.last_prune_epoch afterwards %d"
          % (call, [e[0] for e in events], trainer.last_prune_epoch))
trainer.set_progress_callback(None)
trainer.set_prune_callback(None)

print("==== 2: GraphDeconvNet on the true edges of each seed graph (fresh decoder, random biases)")
set_seed(2)
model, trainer = elg.build_vae(16, 1e-3)
gdns = model.decoder.gdns
with torch.no_grad():
    for gdn in gdns:
        gdn.bias.normal_()
hidden = gdns[0].lin.in_features


def refine(edge_index, x):
    for gdn in gdns:
        x = gdn(edge_index, x)
    return x


with torch.no_grad():
    # formula check on one graph: relu(sum_{i->j} sqrt(d_i d_j) (W x_i + c)) + b with d = in-degree
    graph = graphs[3]
    count = int(graph.node_types.numel())
    x = torch.randn(count, hidden)
    in_degree = torch.zeros(count)
    for _s, d in graph.edge_index.t().tolist():
        in_degree[d] += 1
    lin = gdns[0].lin(x)
    manual = torch.zeros(count, hidden)
    for s, d in graph.edge_index.t().tolist():
        manual[d] += math.sqrt(in_degree[s] * in_degree[d]) * lin[s]
    manual = torch.relu(manual) + gdns[0].bias
    print("  one layer equals relu(sum_in sqrt(d_i*d_j)*lin(x_i)) + bias, d = in-degree (max abs difference %.2e)"
          % float((gdns[0](graph.edge_index, x) - manual).abs().max()))
    no_edges = gdns[0](torch.zeros((2, 0), dtype=torch.long), x)
    print("  with no edges the layer returns relu(lin(x) + bias): %s" % bool(torch.allclose(no_edges, torch.relu(lin + gdns[0].bias))))
    total_shared = {}
    for name, graph in zip(names, graphs):
        count = int(graph.node_types.numel())
        a, b = refine(graph.edge_index, torch.randn(count, hidden)), refine(graph.edge_index, torch.randn(count, hidden))
        constant = [(a[j] - b[j]).abs().max().item() == 0.0 for j in range(count)]
        # does a node's refined embedding depend on its own input embedding?
        base = torch.randn(count, hidden)
        own_dependence = 0
        reference = refine(graph.edge_index, base)
        for j in range(count):
            changed = base.clone()
            changed[j] = torch.randn(hidden)
            own_dependence += int((refine(graph.edge_index, changed)[j] - reference[j]).abs().max().item() > 0)
        distinct = len({tuple(row.tolist()) for row in a})
        computing = [j for j in range(8, count) if "output_slot" in graph.node_attributes[j]]
        print("  %-10s nodes %2d | refined rows that ignore every input embedding %2d | distinct refined rows %2d | "
              "rows that depend on the node's own embedding %d | computing nodes %2d, of which input-independent %2d"
              % (name, count, sum(constant), distinct, own_dependence, len(computing), sum(constant[j] for j in computing)))
        for j in range(8, count):
            if constant[j]:
                key = tuple(round(v, 6) for v in a[j].tolist())
                total_shared.setdefault(key, []).append((name, j, graph.node_attributes[j]))
    groups = sorted(total_shared.values(), key=len, reverse=True)
    for group in groups[:3]:
        slots = sorted({attrs["output_slot"] for _n, _j, attrs in group if "output_slot" in attrs})
        logs = sorted({attrs["weight_log10"] for _n, _j, attrs in group if "weight_log10" in attrs})
        targets = {tuple(sorted(attrs.items())) for _n, _j, attrs in group}
        print("  %3d non-input nodes across the ten graphs share one bit-identical refined embedding | distinct attribute targets %d | "
              "output_slot values %s | weight_log10 range %s" % (len(group), len(targets), slots, (min(logs), max(logs)) if logs else None))

print("==== 2: decoded attribute values per node (untrained model, teacher-forced names, teacher types forced)")
set_seed(4)
model, trainer = elg.build_vae(16, 1e-3)
real_head = model.decoder.type_head
nodes_multi = nodes_identical = unequal_targets = 0
for graph in graphs:
    model.decoder.type_head = TeacherTypeHead(graph.node_types.tolist(), real_head.out_features)
    model.train()
    with torch.no_grad():
        decoded, aux = model.decode(torch.randn(1, 16), **teacher_targets(model, graph))
    model.decoder.type_head = real_head
    for attrs, target in zip(decoded[0]["node_attributes"], graph.node_attributes):
        values = [float(v.view(-1)[0]) for k, v in attrs.items() if k not in ("pin_role", "pin_slot_index")]
        if len(values) >= 2:
            nodes_multi += 1
            nodes_identical += int(max(values) - min(values) == 0.0)
        if len(target) >= 2 and len(set(target.values())) > 1:
            unequal_targets += 1
print("  decoded nodes with >= 2 attributes: %d | all values of the node bit-identical: %d | training nodes whose targets are not all equal: %d"
      % (nodes_multi, nodes_identical, unequal_targets))
example = decoded[0]["node_attributes"][-1]
print("  example, last node of %s: decoded %s | target %s"
      % (names[-1], {k: round(float(v.view(-1)[0]), 4) for k, v in example.items() if k not in ("pin_role", "pin_slot_index")}, graphs[-1].node_attributes[-1]))
print("pin-debug snapshot calls intercepted:", len(SNAPSHOT_CALLS))
