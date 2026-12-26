"""Finding 7 items (c) and (e).

  v03_pin_and_registry.py pin            run with cwd = an empty scratch directory (it lets the decoder write)
  v03_pin_and_registry.py save FILE      build model + graphs with the vocabulary registered, pickle both
  v03_pin_and_registry.py load FILE      fresh process: load, do NOT register, measure the name loss, then register
"""
import os
import sys

import torch

import vcommon
from vcommon import elg, genome_to_graph_data, neat_config, seeds, set_seed, ssc, teacher_targets

mode = sys.argv[1]

if mode == "pin":
    assert os.path.realpath(os.getcwd()) != os.path.realpath(vcommon.REPO), "run this mode outside the repository"
    ssc.GraphDecoder._emit_pin_debug_snapshot = vcommon._ORIGINAL_SNAPSHOT  # the repository's own method
    set_seed(1)
    model, trainer = elg.build_vae(16, 1e-3)
    decoder = model.decoder
    print("decoder.min_pin_nodes", decoder.min_pin_nodes, "| required_input_count", decoder.required_input_count,
          "| required_output_slots", list(decoder.required_output_slots),
          "| _resolved_required_input_slots()", decoder._resolved_required_input_slots())
    model.eval()
    before = set(os.listdir("."))
    sizes, stamped = [], []
    with torch.no_grad():
        for _ in range(12):
            graph = model.decode(torch.randn(1, 16))
            graph = (graph[0] if isinstance(graph, tuple) else graph)[0]
            sizes.append(len(graph["node_attributes"]))
            stamped.append([(i, a.get("pin_role"), a.get("pin_slot_index")) for i, a in enumerate(graph["node_attributes"]) if "pin_role" in a])
    print("node counts of 12 decodes of an untrained model:", sizes)
    print("pin stamps on the first decode:", stamped[0])
    print("node 8 stamped as an input pin in every decode:", all((8, "input", 8) in s for s in stamped))
    created = []
    for root, _dirs, files in os.walk("."):
        created += [os.path.join(root, f) for f in files]
    print("cwd:", os.getcwd())
    print("new entries in cwd:", sorted(set(os.listdir(".")) - before))
    print("files written under cwd: %d, e.g. %s" % (len(created), sorted(created)[:2]))
    print("decodes with exactly 9 nodes:", sum(1 for s in sizes if s == 9))
    import inspect
    source = inspect.getsource(vcommon._ORIGINAL_SNAPSHOT)
    print("snapshot method consults an environment variable or flag:", any(k in source for k in ("os.environ", "DEBUG", "getattr(self")))

elif mode == "save":
    set_seed(1)
    config = neat_config()
    names, rules = seeds(config)
    model, trainer = elg.build_vae(16, 1e-3)
    graphs = [genome_to_graph_data(rule) for rule in rules[:3]]
    model.train()
    # teacher-forced pass with the teacher's types so that name tokens exist; this also grows the vocabulary
    targets = [teacher_targets(model, g) for g in graphs]
    from genes import ATTRIBUTE_NAMES_VERSION, NODE_TYPE_OPTIONS
    print("saving process: len(genes.NODE_TYPE_OPTIONS) %d, genes.ATTRIBUTE_NAMES_VERSION %d, vocabulary %s"
          % (len(NODE_TYPE_OPTIONS), ATTRIBUTE_NAMES_VERSION, list(model.shared_attr_vocab.name_to_index)))
    torch.save({"model": model, "graphs": graphs, "targets": targets}, sys.argv[2])

elif mode == "load":
    import genes

    state = torch.load(sys.argv[2], weights_only=False)
    model, graphs, targets = state["model"], state["graphs"], state["targets"]

    class TeacherTypeHead(torch.nn.Module):
        def __init__(self, queue, width):
            super().__init__()
            self.queue, self.width = list(queue), width

        def forward(self, embedding):
            logits = torch.full((self.width,), -10.0)
            logits[self.queue.pop(0)] = 10.0
            return logits + 0.0 * embedding.sum()

    def name_loss(label):
        set_seed(3)
        model.train()
        real = model.decoder.type_head
        rows = []
        for graph, target in zip(graphs, targets):
            model.decoder.type_head = TeacherTypeHead(graph.node_types.tolist(), real.out_features)
            with torch.no_grad():
                _decoded, aux = model.decode(torch.randn(1, 16), **target)
            model.decoder.type_head = real
            tokens = aux["attribute_tokens"]
            mean = float(aux["loss"]) / max(1, tokens)
            rows.append((tokens, mean, float(ssc._finite_loss(torch.as_tensor(mean)))))
        print("  %s: len(genes.NODE_TYPE_OPTIONS) %d, ATTRIBUTE_NAMES_VERSION %d" % (label, len(genes.NODE_TYPE_OPTIONS), genes.ATTRIBUTE_NAMES_VERSION))
        for tokens, mean, clamped in rows:
            print("    name tokens %3d | mean name cross-entropy %.4g | after _finite_loss %.4g" % (tokens, mean, clamped))

    print("fresh process, model and graphs unpickled:")
    name_loss("without register_update_rule_vocabulary()")
    from update_rule_vae_bridge import register_update_rule_vocabulary
    register_update_rule_vocabulary()
    name_loss("after register_update_rule_vocabulary()")
    print("  LOSS_VALUE_CLAMP", ssc.LOSS_VALUE_CLAMP)
