"""Minimal reproduction of finding 1 without the bridge or the trainer: ONE node with attributes {a: 0.0, b: 3.0}.
The decoder is trained by teacher forcing from a fixed latent; then decoded in eval mode."""
from vcommon import *  # noqa: F401,F403
from vcommon import genes, ssc


def run(module, label, steps=400):
    torch.manual_seed(0)
    names_backup = set(genes.ATTRIBUTE_NAMES)
    map_backup = {k: set(v) for k, v in genes.ATTRIBUTE_NAMES_BY_KIND.items()}
    version_backup = genes.ATTRIBUTE_NAMES_VERSION
    try:
        node_type = genes.NODE_TYPE_OPTIONS[0]
        genes.register_attribute_name(node_type, "a", "float")
        genes.register_attribute_name(node_type, "b", "float")
        vocab = module.SharedAttributeVocab([], embedding_dim=8)
        vocab.set_allowed_names({"a", "b"})
        vocab.add_names(["a", "b"])
        decoder = module.GraphDecoder(len(genes.NODE_TYPE_OPTIONS), latent_dim=4, shared_attr_vocab=vocab, min_pin_nodes=0)
        optimizer = torch.optim.Adam(list(decoder.parameters()) + list(vocab.parameters()), lr=3e-3)
        latent = torch.randn(1, 4)
        a_index, b_index = vocab.name_to_index["a"], vocab.name_to_index["b"]
        targets = dict(
            teacher_attr_targets=[[[a_index, b_index, vocab.eos_index]]],
            teacher_attr_value_targets=[[[torch.tensor([0.0]), torch.tensor([3.0])]]],
            teacher_node_types=[torch.tensor([0], dtype=torch.long)],
        )
        value_mse = None
        for step in range(steps):
            decoder.train()
            optimizer.zero_grad()
            _, aux = decoder(latent, **targets)
            loss = aux["node_loss"] / aux["node_tokens"] + aux["node_type_loss"] / aux["node_type_tokens"]
            if "loss" in aux:
                loss = loss + aux["loss"] / aux["attribute_tokens"]
            if "attr_value_loss" in aux:
                value_mse = float(aux["attr_value_loss"]) / aux["attr_value_tokens"]
                loss = loss + aux["attr_value_loss"] / aux["attr_value_tokens"] + aux["attr_dim_loss"] / aux["attr_dim_tokens"]
            loss.backward()
            optimizer.step()
        decoder.eval()
        with torch.no_grad(), thresholded_bernoulli():
            out = decoder(latent)
        graphs = out[0] if isinstance(out, tuple) else out
        graph = graphs[0]
        values = [{k: round(scalar(v), 4) for k, v in attrs.items() if not k.startswith("pin_")} for attrs in graph["node_attributes"]]
        print(f"{label}: teacher-forced value MSE after {steps} steps = {value_mse:.5f}; eval decode: node types {torch.as_tensor(graph['node_types']).tolist()}, attributes {values}")
    finally:
        genes.ATTRIBUTE_NAMES.clear()
        genes.ATTRIBUTE_NAMES.update(names_backup)
        genes.ATTRIBUTE_NAMES_BY_KIND.clear()
        for kind, kind_names in map_backup.items():
            genes.ATTRIBUTE_NAMES_BY_KIND[kind] = set(kind_names)
        genes.ATTRIBUTE_NAMES_VERSION = version_backup


run(ssc, "repo decoder     ")
run(ssc_variant("p1"), "p1 (name-conditioned value RNN)")
print("analytic floor for one shared value: both 1.5, MSE = ((0-1.5)^2 + (3-1.5)^2)/2 =", ((0 - 1.5) ** 2 + (3 - 1.5) ** 2) / 2)

# The auditor's exact proposed line range for finding 3 (1736-2144, leaving the DEBUG block outside): does it compile and work?
variant = ssc_variant("p3", p3_last_line=2144)
model, _ = build_vae(variant)
model.eval()
with torch.no_grad():
    out = model.decode(torch.randn(5, 16))
print("p3 with lines 1736-2144 only: eval decode of 5 latents returns", len(out[0] if isinstance(out, tuple) else out), "graphs")
