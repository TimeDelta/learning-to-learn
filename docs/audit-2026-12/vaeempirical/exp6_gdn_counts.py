"""Share of attribute-bearing nodes whose GDN-refined embedding cannot depend on the latent, all ten seeds (true edges)."""
from common import *  # noqa: F401,F403
seed_everything(0)
config = neat_config(); seeds = seed_genomes(config)
model, _ = elg.build_vae(16, 1e-3); decoder = model.decoder

def refined(latent_row, graph, scale):
    hidden = torch.relu(decoder.node_hidden_state_init(latent_row)).unsqueeze(0)
    raw = [torch.randn(decoder.node_head.out_features) * scale for _ in range(graph.node_types.numel())]  # arbitrary raw embeddings
    x = torch.stack(raw)
    for gdn in decoder.gdns:
        x = gdn(graph.edge_index, x)
    return x

tot = blind_tot = w_tot = w_blind = groups_tot = 0
with torch.no_grad():
    for name, genome in seeds.items():
        graph = bridge.genome_to_graph_data(genome)
        a = refined(torch.randn(16), graph, 1.0); b = refined(torch.randn(16), graph, 5.0)  # two unrelated sets of raw node embeddings
        changed = (a - b).abs().max(dim=1).values > 1e-6
        names = [type_name(t) for t in graph.node_types.tolist()]
        attr = [i for i, d in enumerate(graph.node_attributes) if d]
        blind = [i for i in attr if not bool(changed[i])]
        distinct = len({tuple(torch.round(a[i] * 1e5).tolist()) for i in blind})
        wn = [i for i in attr if names[i] == "weight"]; wb = [i for i in blind if names[i] == "weight"]
        tot += len(attr); blind_tot += len(blind); w_tot += len(wn); w_blind += len(wb); groups_tot += distinct
        print(f"{name:10s} attribute nodes {len(attr):2d}: refined embedding independent of ALL raw node embeddings: {len(blind):2d} (only {distinct} distinct vectors); weight nodes {len(wb)}/{len(wn)}")
print(f"total: {blind_tot}/{tot} attribute-bearing nodes ({w_blind}/{w_tot} weight nodes) read a constant vector; {groups_tot} distinct constants for {blind_tot} nodes")
