"""Which seed rules share node types + edges (the VAE's structure targets), and which share _structure_only?"""
import torch
from vcommon import elg, genome_to_graph_data

items = torch.load("/tmp/claude-0/s/053510900313/scratchpad/audit/vaestatic_verify/out/rules.pt", weights_only=False)["by_seed_order"]
names = [i["name"] for i in items]
graphs = [genome_to_graph_data(i["genome"]) for i in items]
for a in range(len(items)):
    for b in range(a + 1, len(items)):
        ga, gb = graphs[a], graphs[b]
        same_types = ga.node_types.tolist() == gb.node_types.tolist()
        same_edges = ga.edge_index.shape == gb.edge_index.shape and bool((ga.edge_index == gb.edge_index).all())
        same_so = elg._structure_only(items[a]["genome"]) == elg._structure_only(items[b]["genome"])
        if same_types or same_edges or same_so or ga.node_types.numel() == gb.node_types.numel():
            differing = sum(1 for x, y in zip(ga.node_attributes, gb.node_attributes) if x != y) if same_types else None
            print("%-9s %-9s nodes %2d/%2d | same node types %-5s same edges %-5s same _structure_only %-5s | nodes with different attribute targets %s"
                  % (names[a], names[b], ga.node_types.numel(), gb.node_types.numel(), same_types, same_edges, same_so, differing))
free_stop = lambda n: n - 9 + 1
for name, g in zip(names, graphs):
    n = int(g.node_types.numel())
    print("%-9s nodes %2d edges %2d | edge decisions n(n-1)/2 = %4d | stop decisions after the forced 9 nodes = %2d | name tokens %3d value tokens %3d"
          % (name, n, g.edge_index.size(1), n * (n - 1) // 2, free_stop(n),
             sum(len(a) + 1 for a in g.node_attributes if a), sum(len(a) for a in g.node_attributes)))
print("per-decision confidence q with q**982 = 0.9: %.6f" % (0.9 ** (1 / 982)))
