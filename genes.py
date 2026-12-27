"""The node types and attribute names of the graph VAE in search_space_compression.py.

update_rule_vae_bridge.register_update_rule_vocabulary appends the node types of the update rules to
NODE_TYPE_OPTIONS and registers the attribute names of the weight node type and of the computing node types; the
node types of the input and output pins have no attribute names. The decoder reads the names of a node type with
canonical_attribute_names_for_kind and rebuilds its cache when ATTRIBUTE_NAMES_VERSION changes.
"""

from typing import Dict, Set

# The first 20 node types are those of the TorchScript genomes: 19 operator kinds (aten::add to prim::min) and tensor.
# Their pipeline was removed after commit 2066118 (see the History section of README.md). They stay so that the node
# types of the update rules keep the indices 20 to 72 and the VAE of scripts/evaluate_latent_guidance.py keeps its 73
# node types: the sizes of its layers, and so the numbers of its runs, depend on that count.
NODE_TYPE_OPTIONS = [
    "aten::add",
    "aten::sub",
    "aten::mul",
    "aten::div",
    "aten::pow",
    "aten::matmul",
    "aten::transpose",
    "aten::max",
    "aten::min",
    "aten::sum",
    "aten::len",
    "aten::grad",
    "prim::Constant",
    "prim::ListConstruct",
    "prim::DictConstruct",
    "prim::Loop",
    "prim::GetAttr",
    "prim::SetAttr",
    "prim::min",
    "tensor",
]
NODE_TYPE_TO_INDEX = {nt: i for i, nt in enumerate(NODE_TYPE_OPTIONS)}
ATTRIBUTE_NAMES: Set[str] = set()
ATTRIBUTE_NAMES_BY_KIND: Dict[str, Set[str]] = {}
ATTRIBUTE_NAMES_VERSION = 0


def register_attribute_name(node_type: str | None, attribute_name: str | None) -> None:
    """Record that nodes of the type node_type have the attribute attribute_name."""
    if not attribute_name:
        return
    ATTRIBUTE_NAMES.add(attribute_name)
    if node_type:
        names = ATTRIBUTE_NAMES_BY_KIND.setdefault(node_type, set())
        if attribute_name not in names:
            names.add(attribute_name)
            global ATTRIBUTE_NAMES_VERSION
            ATTRIBUTE_NAMES_VERSION += 1


def canonical_attribute_names_for_kind(node_type: str | None) -> Set[str]:
    if not node_type:
        return set()
    return ATTRIBUTE_NAMES_BY_KIND.get(node_type, set())


def ensure_node_type_registered(name: str) -> int:
    """Ensure a node type has a stable index, extending the vocabulary if needed."""
    if not name:
        raise KeyError("Empty node type name")
    idx = NODE_TYPE_TO_INDEX.get(name)
    if idx is not None:
        return idx
    idx = len(NODE_TYPE_OPTIONS)
    NODE_TYPE_TO_INDEX[name] = idx
    NODE_TYPE_OPTIONS.append(name)
    return idx
