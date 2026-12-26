"""Exp 08: what the batch decode returns and supervises, unmodified vs. with the per-graph emulation
(common.install_per_graph_decode = the effect of moving the GDN/attribute block of GraphDecoder.forward into its
`for l in range(latent.size(0))` loop)."""
import torch
from torch_geometric.data import Batch

from common import build, install_per_graph_decode, make_config, seed_everything, seed_rules, ssc
from update_rule_vae_bridge import genome_to_graph_data

config = make_config()
names, rules = seed_rules(config)
graphs = [genome_to_graph_data(g) for g in rules]


def run(label, per_graph):
    seed_everything(0)
    model, trainer = build()
    if per_graph:
        install_per_graph_decode(model)
    batch = Batch.from_data_list([graphs[0], graphs[6], graphs[2]])
    target_graph_attrs = ssc.group_node_attributes(batch.node_attributes, batch.batch)
    teacher_node_types = ssc.group_node_types(batch.node_types, batch.batch, batch.num_graphs)
    attr_targets = ssc.build_teacher_attr_targets(target_graph_attrs, None, model.shared_attr_vocab)
    value_targets = ssc.build_teacher_attr_value_targets(target_graph_attrs, None, model.shared_attr_vocab, model.max_value_dim)
    adj_targets = ssc.build_teacher_adj_targets(batch.edge_index, batch.batch, [len(a) for a in target_graph_attrs])
    available_names = sum(len(seq) for graph in attr_targets for seq in graph)
    available_values = sum(len(node) for graph in value_targets for node in graph)
    # teacher forcing with the true node types so that type-mismatch skips do not hide tokens
    type_head = model.decoder.type_head
    model.train()
    decoded, _f, _s, _z, _mu, _lv, aux = model(
        batch.node_types, batch.edge_index, batch.node_attributes, batch.batch,
        teacher_attr_targets=attr_targets, teacher_attr_value_targets=value_targets, teacher_adj_targets=adj_targets,
        teacher_node_types=teacher_node_types, num_graphs=batch.num_graphs,
    )
    model.eval()
    with torch.no_grad():
        out = model.decode(torch.randn(3, 16))
    eval_graphs = out[0] if isinstance(out, tuple) else out
    print(
        "%-22s train: %d graphs back for %d latents, node counts %s | name tokens supervised %d + skipped nodes %d (available %d) | "
        "value tokens %d (available %d) | eval decode of 3 latents -> %d graphs"
        % (label, len(decoded), batch.num_graphs, [len(g["node_attributes"]) for g in decoded],
           int(aux.get("attribute_tokens", 0)), int(aux.get("attr_type_mismatch_skips", 0)), available_names,
           int(aux.get("attr_value_tokens", 0)), available_values, len(eval_graphs))
    )


run("unmodified", False)
run("per-graph emulation", True)
