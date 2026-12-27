import sys, glob, torch
sys.path.insert(0, "/home/user/learning-to-learn")
torch.set_num_threads(1)
path = sorted(glob.glob(sys.argv[1] + "/*.pt"))[-1]
snap = torch.load(path, weights_only=False)
print("file", path)
print({k: snap[k] for k in ("generation", "population_size", "species_count", "task")})
for e in snap["entries"]:
    g = e["graph"] or {}
    nt = g.get("node_types")
    ei = g.get("edge_index")
    print(
        f"key={e['genome_id']:4d} species={e['species_id']} fitness={e['fitness']} invalid={e['invalid_graph']} "
        f"reason={e['invalid_reason']} path={e['optimizer_path']} nodes={None if nt is None else int(nt.numel())} "
        f"edges={None if ei is None else int(ei.size(1))} has_ir={'graph_ir' in g} has_ser={'serialized_module' in g}"
    )
