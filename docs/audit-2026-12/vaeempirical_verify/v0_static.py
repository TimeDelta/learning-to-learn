"""Checks that need no training: representation (finding 6), GDN constants (finding 2), batch handling (finding 3),
latent-blind baselines and the hard-adjacency BCE (finding 4), attribute-value floors (finding 1)."""
from vcommon import *  # noqa: F401,F403
from vcommon import bridge, elg, genes, ssc
from torch_geometric.loader import DataLoader

seed_all(123)
cfg, seeds, names, genomes, graphs, fitness = seed_data()
graph_by_name = dict(zip(names, graphs))

print("=== A. representation (finding 6)")
update_types = [n for n in genes.NODE_TYPE_OPTIONS if n.startswith(bridge.NODE_TYPE_PREFIX)]
print("node types registered:", len(genes.NODE_TYPE_OPTIONS), "| update-rule types:", len(update_types),
      "| other (legacy) types:", len(genes.NODE_TYPE_OPTIONS) - len(update_types))
model, trainer = build_vae()
decoder = model.decoder
print("type_head classes:", decoder.type_head.out_features, "| decoder caps: max_nodes", decoder.max_nodes, "max_edges_per_node",
      decoder.max_edges_per_node, "max_edges_per_graph", decoder.max_edges_per_graph, "max_attributes_per_node", decoder.max_attributes_per_node,
      "| _min_required_nodes", decoder._min_required_nodes, "resolved input slots", decoder._resolved_required_input_slots())
total_decisions = total_edges = 0
responses = set()
for name, genome, graph in zip(names, genomes, graphs):
    n = int(graph.node_types.numel())
    kinds = [short_type(t) for t in graph.node_types.tolist()]
    weights = sum(k == "weight" for k in kinds)
    computing = sum(k.startswith("node::") for k in kinds)
    e = int(graph.edge_index.size(1))
    decisions = n * (n - 1) // 2
    total_decisions += decisions
    total_edges += e
    back, report = bridge.graph_to_genome(graph.node_types, graph.edge_index, graph.node_attributes, cfg.genome_config, 0)
    exact = bridge.canonical_form(back, weight_decimals=9) == bridge.canonical_form(genome, weight_decimals=9)
    responses.update(float(node.response) for node in genome.nodes.values())
    max_in = max(Counter(graph.edge_index[1].tolist()).values())
    print(f"  {name:10s} VAE nodes {n:2d} (weights {weights:2d}, computing {computing:2d}) edges {e:2d} decisions {decisions:4d} density {e / decisions:.3f}"
          f" max in-degree {max_in} | round trip exact {exact}, repairs {dict(report.repairs)}")
print("  total edge decisions", total_decisions, "positives", total_edges, "| distinct node.response values in the ten seeds:", sorted(responses))
print("  0.999 ** 946 =", round(0.999 ** 946, 4))


def relabel(genome, rng, fresh_keys: bool):
    hidden = [key for key in genome.nodes if key >= len(OUTPUT_NAMES)]
    if fresh_keys:
        new_keys = rng.sample(range(1000, 100000), len(hidden))
    else:
        new_keys = hidden[:]
        rng.shuffle(new_keys)
    mapping = dict(zip(hidden, new_keys))
    clone = UpdateRuleGenome(genome.key)
    for key, node in genome.nodes.items():
        node_copy = copy.deepcopy(node)
        node_copy.key = mapping.get(key, key)
        clone.nodes[node_copy.key] = node_copy
    for (source, target), connection in genome.connections.items():
        connection_copy = copy.deepcopy(connection)
        connection_copy.key = (mapping.get(source, source), mapping.get(target, target))
        clone.connections[connection_copy.key] = connection_copy
    return clone


def target_signature(graph):
    return (tuple(graph.node_types.tolist()), tuple(sorted(edge_set(graph.edge_index))), json.dumps(graph.node_attributes, sort_keys=True))


print("  relabel hidden node keys 50 times (canonical_form asserted equal): distinct target graphs / distinct node-type sequences")
for fresh in (False, True):
    rng = random.Random(7)
    row = []
    for name, genome in zip(names, genomes):
        hidden_count = sum(1 for key in genome.nodes if key >= len(OUTPUT_NAMES))
        reference = bridge.canonical_form(genome)
        signatures, sequences = set(), set()
        for _ in range(50):
            clone = relabel(genome, rng, fresh)
            assert bridge.canonical_form(clone) == reference
            graph = bridge.genome_to_graph_data(clone)
            signatures.add(target_signature(graph))
            sequences.add(tuple(graph.node_types.tolist()))
        row.append(f"{name}(h={hidden_count}): {len(signatures)}/{len(sequences)}")
    print("   ", "fresh random keys" if fresh else "permuted among themselves", "->", "; ".join(row))

print("\n=== B. GDN refinement (finding 2): which attribute-bearing nodes read a vector that no raw embedding can change")


def refined(graph, raw):
    x = raw
    for gdn in decoder.gdns:
        x = gdn(graph.edge_index, x)
    return x


totals = Counter()
with torch.no_grad():
    for name, graph in zip(names, graphs):
        n = int(graph.node_types.numel())
        kinds = [short_type(t) for t in graph.node_types.tolist()]
        parents = {i: [] for i in range(n)}
        for s, d in graph.edge_index.t().tolist():
            parents[d].append(s)
        indegree = {i: len(parents[i]) for i in range(n)}
        # analytic rule: after two layers node v depends on raw x_w only for grandparents w with in-degree > 0
        analytic_constant = [not any(indegree[w] > 0 for u in parents[v] for w in parents[u]) for v in range(n)]
        raw_a, raw_b = torch.randn(n, 128), torch.randn(n, 128) * 4.0 + 1.0
        out_a, out_b = refined(graph, raw_a), refined(graph, raw_b)
        empirical_constant = ((out_a - out_b).abs().max(dim=1).values < 1e-6).tolist()
        # own-embedding dependence: change only node v's raw embedding and look at node v's refined vector
        own_dependence = 0
        for v in range(n):
            raw_c = raw_a.clone()
            raw_c[v] = torch.randn(128) * 3.0
            own_dependence += int((refined(graph, raw_c)[v] - out_a[v]).abs().max() > 1e-6)
        attribute_nodes = [i for i, a in enumerate(graph.node_attributes) if a]
        blind = [i for i in attribute_nodes if empirical_constant[i]]
        weight_nodes = [i for i in attribute_nodes if kinds[i] == "weight"]
        weight_blind = [i for i in blind if kinds[i] == "weight"]
        weight_reading_pin = [i for i in weight_nodes if parents[i] and all(p < 8 for p in parents[i])]
        distinct = len({tuple(torch.round(out_a[i] * 1e4).tolist()) for i in blind})
        assert analytic_constant == empirical_constant, name
        totals.update(attr=len(attribute_nodes), blind=len(blind), weights=len(weight_nodes), weight_blind=len(weight_blind),
                      distinct=distinct, own=own_dependence, nodes=n, weight_pin=len(weight_reading_pin),
                      weight_pin_blind=len([i for i in weight_reading_pin if empirical_constant[i]]))
        print(f"  {name:10s} constant {len(blind):2d}/{len(attribute_nodes):2d} attribute nodes ({distinct} distinct vectors); weight nodes {len(weight_blind)}/{len(weight_nodes)};"
              f" weight nodes reading a pin {len(weight_reading_pin)}; nodes whose refined vector depends on their own raw embedding: {own_dependence}/{n}")
print(f"  TOTAL constant {totals['blind']}/{totals['attr']} attribute nodes, weight nodes {totals['weight_blind']}/{totals['weights']}, distinct constants {totals['distinct']};"
      f" weight nodes reading a pin {totals['weight_pin']} of which constant {totals['weight_pin_blind']}; own-embedding dependence {totals['own']}/{totals['nodes']}")
with torch.no_grad():
    x = torch.randn(5, 128)
    no_edges = decoder.gdns[0](torch.zeros((2, 0), dtype=torch.long), x)
    print("  no-edge branch keeps x: equals relu(lin(x)+bias):", bool(torch.allclose(no_edges, torch.relu(decoder.gdns[0].lin(x) + decoder.gdns[0].bias))))
    chain = torch.tensor([[0, 1], [1, 2]])  # pin -> weight -> node
    a = torch.randn(3, 128)
    b = a.clone(); b[1] = torch.randn(128)
    for label, module in (("repo GDN", ssc), ("proposed GDN (p2)", ssc_variant("p2"))):
        torch.manual_seed(5)
        layers = [module.GraphDeconvNet(128, 128) for _ in range(2)]
        ya, yb = a, b
        for layer in layers:
            ya, yb = layer(chain, ya), layer(chain, yb)
        print(f"  {label}: pin->weight->node, change the weight node's raw embedding: weight node's refined vector changes = {bool((ya[1] - yb[1]).abs().max() > 1e-6)},"
              f" node's refined vector changes = {bool((ya[2] - yb[2]).abs().max() > 1e-6)}")
    # proposed GDN on the ten seeds
    proposed = [ssc_variant("p2").GraphDeconvNet(128, 128) for _ in range(2)]
    still_blind = total_attr = 0
    for graph in graphs:
        n = int(graph.node_types.numel())
        ra, rb = torch.randn(n, 128), torch.randn(n, 128) * 4.0 + 1.0
        ya, yb = ra, rb
        for layer in proposed:
            ya, yb = layer(graph.edge_index, ya), layer(graph.edge_index, yb)
        attr = [i for i, d in enumerate(graph.node_attributes) if d]
        total_attr += len(attr)
        still_blind += sum(int((ya[i] - yb[i]).abs().max() < 1e-6) for i in attr)
    print(f"  proposed GDN on the ten seeds: constant {still_blind}/{total_attr} attribute nodes")

print("\n=== C. batch handling (finding 3)")
model.eval()
with torch.no_grad():
    out = model.decode(torch.randn(5, 16))
out_graphs = out[0] if isinstance(out, tuple) else out
print("  repo decoder, eval decode of 5 latents returns", len(out_graphs), "graph(s)")
model_p3, _ = build_vae(ssc_variant("p3"))
model_p3.eval()
with torch.no_grad():
    out = model_p3.decode(torch.randn(5, 16))
out_graphs = out[0] if isinstance(out, tuple) else out
print("  p3 variant (lines 1736-2174 moved into the loop), eval decode of 5 latents returns", len(out_graphs), "graph(s)")


class ScriptedTypeHead(torch.nn.Module):
    """Returns the teacher's node type for each successive node, so the type gate cannot hide attribute tokens."""

    def __init__(self, sequence, type_count):
        super().__init__()
        self.sequence, self.type_count, self.position = list(sequence), type_count, 0
        self.out_features = type_count

    def forward(self, _):
        logits = torch.full((self.type_count,), -20.0)
        logits[self.sequence[self.position]] = 20.0
        self.position += 1
        return logits


def teacher_batch(module, model, batch_names, scripted_types):
    data_list = []
    for name in batch_names:
        data = graph_by_name[name].clone()
        data.y = torch.zeros(3)
        data_list.append(data)
    batch = next(iter(DataLoader(data_list, batch_size=len(data_list), shuffle=False)))
    attrs = module.group_node_attributes(batch.node_attributes, batch.batch)
    counts = [len(a) for a in attrs]
    vocabulary = model.shared_attr_vocab
    teacher = dict(
        teacher_attr_targets=module.build_teacher_attr_targets(attrs, None, vocabulary),
        teacher_attr_value_targets=module.build_teacher_attr_value_targets(attrs, None, vocabulary, max_value_dim=model.max_value_dim),
        teacher_adj_targets=module.build_teacher_adj_targets(batch.edge_index, batch.batch, counts),
        teacher_node_types=module.group_node_types(batch.node_types, batch.batch, batch.num_graphs),
    )
    real_head = model.decoder.type_head
    if scripted_types:
        model.decoder.type_head = ScriptedTypeHead(batch.node_types.tolist(), real_head.out_features)
    model.train()
    with torch.no_grad():
        decoded, fit, scales, latent, mu, logvar, aux = model(
            batch.node_types, batch.edge_index, batch.node_attributes, batch.batch, num_graphs=batch.num_graphs, **teacher
        )
    model.decoder.type_head = real_head
    tokens_per_graph = [sum(len(seq) for seq in g) for g in teacher["teacher_attr_targets"]]
    values_per_graph = [sum(len(v) for v in g) for g in teacher["teacher_attr_value_targets"]]
    return batch, attrs, counts, teacher, decoded, aux, tokens_per_graph, values_per_graph


batch_names = ["sgd", "sign_sgd", "momentum", "nesterov"]
for label, module, mdl in (("repo", ssc, model), ("p3", ssc_variant("p3"), model_p3)):
    for scripted in (False, True):
        batch, attrs, counts, teacher, decoded, aux, tokens, values = teacher_batch(module, mdl, batch_names, scripted)
        print(f"  {label} decoder, teacher-forced batch {batch_names} node counts {counts}, scripted correct types={scripted}:")
        print(f"     graphs returned {len(decoded)} (node counts {[len(g['node_attributes']) for g in decoded]});"
              f" node-type tokens {aux.get('node_type_tokens')} of {sum(counts)}; stop tokens {aux.get('node_tokens')};"
              f" edge tokens {aux.get('edge_tokens')} of {sum(c * (c - 1) // 2 for c in counts)};")
        print(f"     attribute-name tokens supervised {aux.get('attribute_tokens', 0)} of {sum(tokens)} (per graph {tokens});"
              f" attribute values supervised {aux.get('attr_value_tokens', 0)} of {sum(values)} (per graph {values});"
              f" type-mismatch skips {aux.get('attr_type_mismatch_skips', 0)}")

# which target does the trainer pair the single returned graph with, and how are the teacher terms normalized?
batch, attrs, counts, teacher, decoded, aux, tokens, values = teacher_batch(ssc, model, batch_names, True)
print(f"  trainer pairing: len(decoded_graphs)={len(decoded)}, decoded_graphs[0] has {len(decoded[0]['node_attributes'])} nodes (last graph {batch_names[-1]} has {counts[-1]});"
      f" target_graph_attrs[0] ({batch_names[0]}) has {len(attrs[0])} nodes")
loss_adj, loss_feat = trainer._compute_reconstruction_losses(batch, decoded, aux, attrs, teacher_node_types=teacher["teacher_node_types"])
loss_adj_noaux, loss_feat_noaux = trainer._compute_reconstruction_losses(batch, decoded, None, attrs, teacher_node_types=teacher["teacher_node_types"])
stop_term = float(aux["node_loss"]) / aux["node_tokens"]
edge_term = float(aux["edge_loss"]) / aux["edge_tokens"]
B = batch.num_graphs
print(f"  loss_adj returned {float(loss_adj):.5f}; hard-adjacency comparison term alone (aux=None) x B = {float(loss_adj_noaux) * B:.5f};"
      f" stop mean {stop_term:.5f}; edge mean {edge_term:.5f}; (hard + stop + edge)/B = {(float(loss_adj_noaux) * B + stop_term + edge_term) / B:.5f}")
name_term = float(aux["loss"]) / aux["attribute_tokens"]
value_term = float(aux["attr_value_loss"]) / aux["attr_value_tokens"]
dim_term = float(aux["attr_dim_loss"]) / aux["attr_dim_tokens"]
type_term = float(aux["node_type_loss"]) / aux["node_type_tokens"]
print(f"  loss_feat returned {float(loss_feat):.5f}; comparison term alone {float(loss_feat_noaux):.5f}; name {name_term:.5f} + value {value_term:.5f} + dim {dim_term:.5f} + type {type_term:.5f}"
      f" -> comparison + sum (not divided by B) = {float(loss_feat_noaux) + name_term + value_term + dim_term + type_term:.5f}")
print(f"  comparison terms require grad: adj {loss_adj_noaux.requires_grad}, feat {loss_feat_noaux.requires_grad}")

print("\n=== D. baselines and logged-term arithmetic (finding 4)")
three = ["sgd", "sign_sgd", "momentum"]
sequences = [graph_by_name[n].node_types.tolist() for n in three]
right = total = 0
for position in range(max(map(len, sequences))):
    present = [s[position] for s in sequences if position < len(s)]
    right += Counter(present).most_common(1)[0][1]
    total += len(present)
decisions = sum(len(s) * (len(s) - 1) // 2 for s in sequences)
positives = sum(int(graph_by_name[n].edge_index.size(1)) for n in three)
print(f"  three seeds {three}: nodes {[len(s) for s in sequences]}; per-position majority type {right}/{total} = {right / total:.4f};"
      f" no-edge accuracy {(decisions - positives)}/{decisions} = {(decisions - positives) / decisions:.4f}; true edges {positives}; stop decisions {sum(len(s) + 1 for s in sequences)}")
attr_tokens = {n: sum(len(a) + 1 for a in graph_by_name[n].node_attributes) for n in three}
print(f"  attribute-name tokens per graph {attr_tokens} (sum {sum(attr_tokens.values())})")
sgd = graph_by_name["sgd"]
n = int(sgd.node_types.numel())
adjacency = torch.zeros(n, n)
for s, d in sgd.edge_index.t().tolist():
    adjacency[s, d] = 1.0
mask = torch.triu(torch.ones(n, n), diagonal=1).bool()
print("  BCE-with-logits of a PERFECT hard 0/1 adjacency against itself, sgd graph:",
      round(float(TF.binary_cross_entropy_with_logits(adjacency[mask], adjacency[mask])), 5))
print("  optimizer steps: 10 rules, batch 16, 200 epochs ->", 200 * math.ceil(10 / 16), "; 240 rules, batch 16, 30 epochs ->", 30 * math.ceil(240 / 16))

print("\n=== E. attribute-value floors (finding 1)")
for name in names:
    graph = graph_by_name[name]
    sse = count = 0.0
    for attributes in graph.node_attributes:
        v = list(attributes.values())
        if v:
            mean = sum(v) / len(v)
            sse += sum((x - mean) ** 2 for x in v)
            count += len(v)
    print(f"  {name:10s} floor with one shared value per node: {sse / count:.4f} over {int(count)} values")
graph = graph_by_name["sgd"]
kinds = [short_type(t) for t in graph.node_types.tolist()]
print("  sgd nodes 8..:", [(i, kinds[i], graph.node_attributes[i]) for i in range(8, 13)])
group = [x for i in (8, 10, 11, 12) for x in graph.node_attributes[i].values()]
own = list(graph.node_attributes[9].values())
gm, om = sum(group) / len(group), sum(own) / len(own)
sse = sum((x - gm) ** 2 for x in group) + sum((x - om) ** 2 for x in own)
print(f"  sgd floor when nodes 8,10,11,12 share ONE value ({gm}) and node 9 has its own ({om}): {sse}/{len(group) + len(own)} = {sse / (len(group) + len(own)):.5f}")
