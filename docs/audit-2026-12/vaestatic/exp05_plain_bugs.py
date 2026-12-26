"""Exp 05: plain bugs, checked directly.

(a) GraphDecoder.prune_latent_dims uses an undefined name `old` -> resize_bottleneck raises NameError.
(b) SharedAttributeVocab.add_names replaces the nn.Embedding, so an optimizer built before the first batch never
    updates it; its .grad is never zeroed and enters _clip_gradients' global norm.
(c) OnlineTrainer._compute_reconstruction_losses: the adjacency / attribute-value terms computed from the decoded
    graph carry no gradient; with batch > 1 the single decoded graph (last latent) is compared with target graph 0.
(d) The value decoder is not conditioned on the attribute name: all attributes of a node decode to one value.
"""
import math

import torch
from torch_geometric.data import Batch

from common import add_rules, build, make_config, seed_everything, seed_rules, ssc
from update_rule_vae_bridge import genome_to_graph_data

seed_everything(0)
config = make_config()
names, rules = seed_rules(config)
graphs = [genome_to_graph_data(g) for g in rules]

# ---- (a) ---------------------------------------------------------------------------------------
model, trainer = build()
with torch.no_grad():
    model.log_alpha_g[3] = 1.0  # precision e > 1 -> eligible for pruning
model.prune_latent_dims(num_prune=1)
print("(a) mask after prune_latent_dims:", model.graph_latent_mask.tolist())
try:
    model.resize_bottleneck()
    print("    resize_bottleneck succeeded")
except Exception as error:  # noqa: BLE001
    print("    resize_bottleneck raised %s: %s" % (type(error).__name__, error))

# ---- (b) ---------------------------------------------------------------------------------------
seed_everything(0)
model, trainer = build()
add_rules(trainer, rules[:3])
first_embedding = model.shared_attr_vocab.embedding.weight
held_before = any(p is first_embedding for g in trainer.optimizer.param_groups for p in g["params"])
print("\n(b) before training: vocabulary rows %d, embedding held by optimizer: %s" % (first_embedding.shape[0], held_before))
clip_log = []
original_clip = trainer._clip_gradients


def recording_clip():
    weight = model.shared_attr_vocab.embedding.weight
    stale = 0.0 if weight.grad is None else float(weight.grad.norm())
    fresh = math.sqrt(sum(float(p.grad.norm()) ** 2 for p in model.parameters() if p.grad is not None and p is not weight))
    clip_log.append((stale, fresh))
    original_clip()


trainer._clip_gradients = recording_clip
trainer.train(epochs=150, batch_size=1, kl_weight=0.01, verbose=False)
weight = model.shared_attr_vocab.embedding.weight
held_after = any(p is weight for g in trainer.optimizer.param_groups for p in g["params"])
print("    after 150 epochs (450 steps, batch size 1): vocabulary rows %d, same Parameter object as before: %s, held by optimizer: %s"
      % (weight.shape[0], weight is first_embedding, held_after))
for step in (0, 50, 150, 300, 449):
    stale, fresh = clip_log[step]
    total = math.sqrt(stale**2 + fresh**2)
    print("    step %3d: |grad of embedding (never zeroed)| = %9.2f   |all other grads| = %7.2f   clip factor applied to every "
          "gradient = %.4f (would be %.4f without the stale term)" % (step, stale, fresh, min(1.0, 5.0 / total), min(1.0, 5.0 / max(fresh, 1e-12))))

# ---- (c) ---------------------------------------------------------------------------------------
seed_everything(0)
model, trainer = build()
batch = Batch.from_data_list([graphs[0], graphs[6], graphs[2]])
target_graph_attrs = ssc.group_node_attributes(batch.node_attributes, batch.batch)
teacher_node_types = ssc.group_node_types(batch.node_types, batch.batch, batch.num_graphs)
attr_targets = ssc.build_teacher_attr_targets(target_graph_attrs, None, model.shared_attr_vocab)
value_targets = ssc.build_teacher_attr_value_targets(target_graph_attrs, None, model.shared_attr_vocab, model.max_value_dim)
adj_targets = ssc.build_teacher_adj_targets(batch.edge_index, batch.batch, [len(a) for a in target_graph_attrs])
model.train()
decoded, fitness, scales, latent, mu, logvar, aux = model(
    batch.node_types, batch.edge_index, batch.node_attributes, batch.batch,
    teacher_attr_targets=attr_targets, teacher_attr_value_targets=value_targets, teacher_adj_targets=adj_targets,
    teacher_node_types=teacher_node_types, num_graphs=batch.num_graphs,
)
loss_adj_no_aux, loss_feat_no_aux = trainer._compute_reconstruction_losses(
    batch, decoded, None, target_graph_attrs, teacher_node_types=teacher_node_types
)
print("\n(c) batch of 3 graphs with %s nodes -> %d decoded graph with %d nodes (it is compared with target graph 0, %d nodes)"
      % ([len(a) for a in target_graph_attrs], len(decoded), len(decoded[0]["node_attributes"]), len(target_graph_attrs[0])))
print("    reconstruction terms without the decoder's teacher-forced losses: loss_adj=%.4f requires_grad=%s | loss_feat=%.4f requires_grad=%s"
      % (float(loss_adj_no_aux), loss_adj_no_aux.requires_grad, float(loss_feat_no_aux), loss_feat_no_aux.requires_grad))
loss_adj, loss_feat = trainer._compute_reconstruction_losses(batch, decoded, aux, target_graph_attrs, teacher_node_types=teacher_node_types)
stop = float(aux["node_loss"]) / aux["node_tokens"]
edge = float(aux["edge_loss"]) / aux["edge_tokens"]
print("    mean stop BCE %.4f + mean edge BCE %.4f = %.4f ; their contribution to loss_adj = %.4f (divided by batch.num_graphs=%d)"
      % (stop, edge, stop + edge, float(loss_adj) - float(loss_adj_no_aux), batch.num_graphs))
type_ce = float(aux["node_type_loss"]) / aux["node_type_tokens"]
print("    mean type CE %.4f ; its contribution to loss_feat = %.4f (not divided)" % (type_ce, float(loss_feat) - float(loss_feat_no_aux)))

# ---- (d) ---------------------------------------------------------------------------------------
seed_everything(0)
model, trainer = build()
model.shared_attr_vocab.add_names(["weight_log10", "weight_sign", "bias_log10", "bias_sign", "output_slot", "response"])
model.eval()
from common import greedy_bernoulli  # noqa: E402

all_equal, nodes_with_values = 0, 0
with torch.no_grad(), greedy_bernoulli():
    for trial in range(6):
        out = model.decode(torch.randn(1, 16) * 3)
        graph = (out[0] if isinstance(out, tuple) else out)[0]
        for attrs in graph["node_attributes"]:
            values = [round(float(v.reshape(-1)[0]), 6) for k, v in attrs.items() if torch.is_tensor(v)]
            if len(values) >= 2:
                nodes_with_values += 1
                all_equal += len(set(values)) == 1
print("\n(d) untrained decoder, 6 random latents: nodes with >= 2 decoded attribute values: %d; of these, nodes whose "
      "attribute values are all identical: %d" % (nodes_with_values, all_equal))
