"""The attribute registry of genes.py, the attribute limit of its node genes and an import of genes.py without the
node class of TorchScript."""

import subprocess
import sys
from types import SimpleNamespace

import torch
from conftest import REPOSITORY_ROOT

from attributes import FloatAttribute
from genes import NodeGene, attribute_value_kind, canonical_attribute_names_for_kind, register_schema_argument_names


class _AttrRegistryGuard:
    def __enter__(self):
        import genes

        self._names = set(genes.ATTRIBUTE_NAMES)
        self._map = {kind: set(names) for kind, names in genes.ATTRIBUTE_NAMES_BY_KIND.items()}
        self._version = genes.ATTRIBUTE_NAMES_VERSION
        genes.ATTRIBUTE_NAMES.clear()
        genes.ATTRIBUTE_NAMES_BY_KIND.clear()
        genes.ATTRIBUTE_NAMES_VERSION = 0
        return self

    def __exit__(self, exc_type, exc, tb):
        import genes

        genes.ATTRIBUTE_NAMES.clear()
        genes.ATTRIBUTE_NAMES.update(self._names)
        genes.ATTRIBUTE_NAMES_BY_KIND.clear()
        for kind, names in self._map.items():
            genes.ATTRIBUTE_NAMES_BY_KIND[kind] = set(names)
        genes.ATTRIBUTE_NAMES_VERSION = self._version


def test_registers_schema_argument_names_for_aten_ops():
    add = torch.jit.trace(lambda x, y: x + y, (torch.ones(1), torch.ones(1)))
    with _AttrRegistryGuard():
        target = None
        for node in add.graph.nodes():
            if node.kind() == "aten::add":
                target = node
                break
        assert target is not None
        register_schema_argument_names(target)
        names = canonical_attribute_names_for_kind("aten::add")
        assert {"self", "other"}.issubset(names)
        kind = attribute_value_kind("aten::add", "self")
        assert kind == "tensor"


def test_node_gene_attribute_cap():
    # add_attribute reads only max_attributes_per_node; FloatAttribute takes its defaults for the other keys
    genome_config = SimpleNamespace(max_attributes_per_node=1)
    node = NodeGene(0)

    assert node.add_attribute(FloatAttribute("alpha"), genome_config) is True
    assert node.add_attribute(FloatAttribute("beta"), genome_config) is False
    assert len(node.dynamic_attributes) == 1


def test_genes_can_be_imported_without_the_node_class_of_torchscript():
    """genes.py names torch._C.Node only in annotations that are strings, so the graph VAE, which imports genes.py,
    loads without that class; NodeGene and register_schema_argument_names need TorchScript only when they are given
    a TorchScript node."""
    importing_code = "import torch\nif hasattr(torch._C, 'Node'):\n    del torch._C.Node\nimport genes\n"
    completed = subprocess.run(
        [sys.executable, "-B", "-c", importing_code], cwd=REPOSITORY_ROOT, capture_output=True, text=True, timeout=300
    )
    assert completed.returncode == 0, completed.stderr
