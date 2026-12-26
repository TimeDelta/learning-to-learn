"""Exp 07: how far apart does the encoder place the ten seed graphs, at initialisation and after training?"""
import sys

import torch

from common import build, make_config, seed_everything, seed_rules, ssc
from update_rule_vae_bridge import genome_to_graph_data, register_update_rule_vocabulary

seed_everything(0)
register_update_rule_vocabulary()
config = make_config()
names, rules = seed_rules(config)
graphs = [genome_to_graph_data(g) for g in rules]


def report(label, model):
    model.eval()
    pooled = []
    hook = model.graph_encoder.lin_mu.register_forward_hook(lambda m, i, o: pooled.append(i[0].detach()[0]))
    mus, stds = [], []
    with torch.no_grad():
        for graph in graphs:
            batch_vector = torch.zeros(graph.node_types.numel(), dtype=torch.long)
            mu, logvar = model.encode(graph.node_types, graph.edge_index, [graph.node_attributes], batch_vector, num_graphs=1)
            mus.append(mu[0])
            stds.append(torch.exp(0.5 * ssc._sanitize_logvar(logvar[0])))
    hook.remove()
    mus, stds, pooled = torch.stack(mus), torch.stack(stds), torch.stack(pooled)
    mask = model.graph_latent_mask.bool()
    off = ~torch.eye(len(graphs), dtype=torch.bool)
    distance = torch.cdist(mus[:, mask], mus[:, mask])[off]
    pooled_distance = torch.cdist(pooled, pooled)[off]
    centre = mus[:, mask].mean(dim=0)
    print(
        "%-28s active dims %2d | |mean of mu| %.2f | distance between two graphs' mu: min %.3f median %.3f max %.3f | "
        "posterior noise norm %.2f | pooled-feature distance median %.3f vs pooled norm %.3f"
        % (label, int(mask.sum()), centre.norm(), distance.min(), distance.median(), distance.max(),
           stds[:, mask].pow(2).sum(dim=1).sqrt().mean(), pooled_distance.median(), pooled.norm(dim=1).mean())
    )
    return torch.cdist(mus[:, mask], mus[:, mask])


model, _ = build()
report("untrained (seed 0)", model)
for path in sys.argv[1:]:
    state = torch.load(path, weights_only=False)
    matrix = report(path.split("/")[-1], state["model"])
print("\nlast checkpoint, distance matrix between latent means (rows/cols: %s):" % ", ".join(names))
for row in matrix:
    print("  " + " ".join("%5.2f" % v for v in row))
