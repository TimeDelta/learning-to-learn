"""Verifier's own prototypes of the changes the auditor proposes. They are applied to model instances only;
nothing in the repository is edited. Every class is importable so that patched models can be pickled."""
import torch
from torch import nn

import vcommon  # noqa: F401  (puts the repository on sys.path)
import search_space_compression as ssc


# ---- finding 2, change 2: skip the GraphDeconvNet refinement -----------------------------------------
def skip_refinement(model):
    model.decoder.gdns = nn.ModuleList()  # "for gdn in self.gdns" then leaves the node embeddings untouched


# ---- finding 2, change 1: the value GRU starts from node embedding + projection of the attribute name --
class NameAwareDecoder(ssc.GraphDecoder):
    """GraphDecoder.forward calls _is_name_allowed_for_type(type, name_index) immediately before add_attribute in
    the teacher-forced loop (search_space_compression.py:2022) and in the free-running loop (:2091), so the last
    name index seen there is the attribute whose value is decoded next."""

    def _is_name_allowed_for_type(self, node_type_idx, name_index):
        self._verifier_current_name = int(name_index)
        return super()._is_name_allowed_for_type(node_type_idx, name_index)


class NameConditionedValueGRU(nn.Module):
    def __init__(self, inner, name_dimension, owner):
        super().__init__()
        self.inner = inner
        self.name_to_hidden = nn.Linear(name_dimension, inner.hidden_size)
        self._owner = [owner]  # a list, so the decoder is not registered as a child module of its own child

    def forward(self, value_input, value_hidden):
        decoder = self._owner[0]
        name_vector = decoder.shared_attr_vocab.embedding.weight[decoder._verifier_current_name].detach()
        return self.inner(value_input, value_hidden + self.name_to_hidden(name_vector).view(1, 1, -1))


def condition_values_on_name(model):
    decoder = model.decoder
    decoder.__class__ = NameAwareDecoder
    decoder._verifier_current_name = decoder.attr_eos_index
    wrapper = NameConditionedValueGRU(decoder.attr_val_rnn, decoder.shared_attr_vocab.embedding.embedding_dim, decoder)
    decoder.attr_val_rnn = wrapper
    return list(wrapper.name_to_hidden.parameters())


# ---- finding 1, change 2: tell the structure RNNs where they are ---------------------------------------
class StepAwareNodeGRU(nn.Module):
    def __init__(self, hidden_size, max_steps=600, width=32):
        super().__init__()
        self.position = nn.Embedding(max_steps, width)
        self.cell = nn.GRUCell(width, hidden_size)
        self.step = 0

    def forward(self, _empty_input, hidden):
        index = min(self.step, self.position.num_embeddings - 1)
        self.step += 1
        return self.cell(self.position.weight[index].unsqueeze(0), hidden)


class SourceAwareEdgeGRU(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.cell = nn.GRUCell(hidden_size + 1, hidden_size)
        self.sources = []
        self.cursor = 0

    def forward(self, edge_input, hidden_edge):
        source = self.sources[self.cursor]
        self.cursor += 1
        return self.cell(torch.cat([source.reshape(1, -1), edge_input.reshape(1, 1)], dim=1), hidden_edge)


class StructureBookkeeping:
    """Forward hooks: a call of node_hidden_state_init starts a graph, a call of node_head emits a node."""

    def __init__(self, node_rnn, edge_rnn):
        self.node_rnn, self.edge_rnn = node_rnn, edge_rnn

    def graph_started(self, _module, _inputs, _output):
        self.node_rnn.step = 0
        self.edge_rnn.sources = []
        self.edge_rnn.cursor = 0

    def node_emitted(self, _module, _inputs, output):
        self.edge_rnn.sources.append(output.reshape(-1))
        self.edge_rnn.cursor = 0


def positional_structure(model):
    decoder = model.decoder
    hidden = decoder.node_head.in_features
    decoder.node_rnn = StepAwareNodeGRU(hidden)
    decoder.edge_rnn = SourceAwareEdgeGRU(hidden)
    book = StructureBookkeeping(decoder.node_rnn, decoder.edge_rnn)
    decoder.node_hidden_state_init.register_forward_hook(book.graph_started)
    decoder.node_head.register_forward_hook(book.node_emitted)
    return list(decoder.node_rnn.parameters()) + list(decoder.edge_rnn.parameters())


def clear_transient_state(model):
    """Drop tensors with autograd history kept by the prototypes, so the model can be pickled."""
    edge_rnn = model.decoder.edge_rnn
    if isinstance(edge_rnn, SourceAwareEdgeGRU):
        edge_rnn.sources, edge_rnn.cursor = [], 0


# ---- oracle latent: a fixed, well separated code per training graph instead of the encoder -------------
class OracleLatentVAE(ssc.SelfCompressingFitnessRegularizedDAGVAE):
    """encode() looks the graph up by the repository's own graph signature (batch size 1 only) and returns its
    fixed code with log-variance -20. Pruning is switched off."""

    def encode(self, node_types, edge_index, node_attributes, batch, num_graphs=None):
        per_graph = ssc.group_node_attributes(node_attributes, batch)
        if len(per_graph) != 1:
            raise ValueError("OracleLatentVAE supports one graph per call")
        signature = ssc.graph_signature_from_components(node_types, edge_index, per_graph[0])
        mean = self._verifier_codes[self._verifier_index[signature]].unsqueeze(0)
        return mean, torch.full_like(mean, -20.0)

    def prune_latent_dims(self, num_prune=1):
        return None


def oracle_latents(model, graphs, codes):
    model.__class__ = OracleLatentVAE
    model._verifier_codes = codes
    model._verifier_index = {
        ssc.graph_signature_from_components(g.node_types, g.edge_index, g.node_attributes): i for i, g in enumerate(graphs)
    }
    assert len(model._verifier_index) == len(graphs), "graphs must be distinct"


class NoPruneVAE(ssc.SelfCompressingFitnessRegularizedDAGVAE):
    def prune_latent_dims(self, num_prune=1):
        return None


class MeanLatentVAE(ssc.SelfCompressingFitnessRegularizedDAGVAE):
    """Finding 5, no-noise control: the decoder is trained on the latent mean (no posterior noise)."""

    def reparameterize(self, mu, logvar, latent_mask):
        mu = ssc._sanitize_latent_sample(mu)
        return mu if latent_mask is None else mu * latent_mask


# ---- finding 2, change 2 as proposed (the variant the auditor did not run): residual connection around the
# refinement, symmetric normalisation deg^-0.5 with self loops -------------------------------------------------
class ResidualNormalisedGDN(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner  # the repository's GraphDeconvNet: reuse its lin and bias parameters

    def forward(self, edge_index, x):
        h = self.inner.lin(x)
        count = x.size(0)
        loops = torch.arange(count, device=x.device)
        if edge_index.numel() == 0 or edge_index.shape[1] == 0:
            row, col = loops, loops
        else:
            row, col = torch.cat([edge_index[0], loops]), torch.cat([edge_index[1], loops])
        degree = torch.zeros(count, dtype=h.dtype, device=x.device).index_add_(0, col, torch.ones(col.numel(), dtype=h.dtype))
        scale = degree.clamp(min=1).pow(-0.5)
        gathered = torch.zeros_like(h).index_add_(0, col, h[row] * (scale[col] * scale[row]).view(-1, 1))
        return x + torch.relu(gathered) + self.inner.bias


def residual_refinement(model):
    model.decoder.gdns = nn.ModuleList([ResidualNormalisedGDN(g) for g in model.decoder.gdns])
