"""Finding 5, cheap checks of the proposed changes on untrained models (ten README training rules):
distance between latent means of different graphs against the norm of the posterior noise."""
import torch
import torch_geometric.nn as gnn

from vcommon import elg, genome_to_graph_data, latent_means, set_seed, ssc

items = torch.load("/tmp/claude-0/s/053510900313/scratchpad/audit/vaestatic_verify/out/rules.pt", weights_only=False)["by_seed_order"]
graphs = [genome_to_graph_data(i["genome"]) for i in items]


def report(label, means, sigmas):
    distances = torch.cdist(means, means)
    off = distances[~torch.eye(len(graphs), dtype=torch.bool)]
    noise = sigmas.pow(2).sum(dim=1).sqrt()
    print("%-58s distance between means: min %.3f median %.3f max %.3f | noise norm %.3f | median / noise %.2f"
          % (label, off.min(), off.median(), off.max(), noise.mean(), off.median() / noise.mean()))


for seed in (0, 1, 2):
    set_seed(seed)
    model, _trainer = elg.build_vae(16, 1e-3)
    report("seed %d unmodified" % seed, *latent_means(model, graphs))
    for bias in (-6.0, -10.0):
        with torch.no_grad():
            saved = model.graph_encoder.lin_logvar.bias.clone()
            model.graph_encoder.lin_logvar.bias.fill_(bias)
        report("seed %d lin_logvar.bias = %g" % (seed, bias), *latent_means(model, graphs))
        with torch.no_grad():
            model.graph_encoder.lin_logvar.bias.copy_(saved)
    # proposal 1: sum, mean and max pooling concatenated with log(node count), fresh default-initialised heads
    pooled_rows = {}
    original_pool = ssc.global_mean_pool

    def capture(x, batch, *args, **kwargs):
        pooled_rows["x"] = (x.detach(), batch)
        return original_pool(x, batch, *args, **kwargs)

    ssc.global_mean_pool = capture
    features = []
    model.eval()
    with torch.no_grad():
        for graph in graphs:
            batch_vector = torch.zeros(graph.node_types.numel(), dtype=torch.long)
            model.encode(graph.node_types, graph.edge_index, [graph.node_attributes], batch_vector, num_graphs=1)
            x, batch = pooled_rows["x"]
            features.append(torch.cat([gnn.global_add_pool(x, batch), gnn.global_mean_pool(x, batch), gnn.global_max_pool(x, batch),
                                       torch.log(torch.tensor([[float(x.size(0))]]))], dim=1)[0])
    ssc.global_mean_pool = original_pool
    features = torch.stack(features)
    torch.manual_seed(100 + seed)
    lin_mu, lin_logvar = torch.nn.Linear(features.size(1), 16), torch.nn.Linear(features.size(1), 16)
    with torch.no_grad():
        means, sigmas = lin_mu(features), torch.exp(0.5 * ssc._sanitize_logvar(lin_logvar(features)))
        report("seed %d sum|mean|max|log n pooling, default heads" % seed, means, sigmas)
        lin_logvar.bias.fill_(-6.0)
        sigmas = torch.exp(0.5 * ssc._sanitize_logvar(lin_logvar(features)))
        report("seed %d sum|mean|max|log n pooling and bias -6" % seed, means, sigmas)
