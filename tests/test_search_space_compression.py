import math

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

import genes
import search_space_compression
from metrics import AreaUnderTaskMetrics, MSELoss, TimeCost, canonical_log_distance
from search_space_compression import (
    AsynchronousDAGEncoding,
    GraphDecoder,
    GraphEncoder,
    NodeAttributeDeepSetEncoder,
    OnlineTrainer,
    SharedAttributeVocab,
    StagedBetaSchedule,
    _weisfeiler_lehman_histograms,
    build_teacher_attr_targets,
    build_teacher_attr_value_targets,
    node_depths,
    teacher_forced_decision_rates,
)


class _DummyAttrEncoder(torch.nn.Module):
    def forward(self, *args, **kwargs):  # pragma: no cover - not exercised in unit tests
        raise NotImplementedError

    def get_value_tensor(self, value):
        if isinstance(value, torch.Tensor):
            return value.float()
        if value is None:
            return torch.tensor([0.0])
        try:
            return torch.as_tensor([float(value)], dtype=torch.float32)
        except (TypeError, ValueError):
            return torch.tensor([0.0])


class _MinimalFitness(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(1, 1)
        self.fc2 = torch.nn.Linear(1, 1)
        self.log_metric_scale = torch.nn.Parameter(torch.zeros(1))

    def forward(self, *args, **kwargs):  # pragma: no cover - not exercised in unit tests
        raise NotImplementedError


class MinimalGuide(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_attr_vocab = SharedAttributeVocab([], embedding_dim=4)
        self.attr_encoder = _DummyAttrEncoder()
        self.graph_encoder = torch.nn.Linear(1, 4)
        self.decoder = torch.nn.Linear(4, 1)
        self.fitness_predictor = _MinimalFitness()
        self.log_alpha_g = torch.nn.Parameter(torch.zeros(4))
        self.register_buffer("graph_latent_mask", torch.ones(4))

    def prune_latent_dims(self, num_prune: int = 1):  # pragma: no cover - simple helper
        if num_prune <= 0:
            return
        active = (self.graph_latent_mask > 0).nonzero(as_tuple=True)[0]
        if active.numel() == 0:
            return
        drop = min(num_prune, active.numel())
        self.graph_latent_mask[active[-drop:]] = 0

    def forward(self, *args, **kwargs):  # pragma: no cover - not exercised here
        raise NotImplementedError


class _AttrRegistryGuard:
    def __enter__(self):
        self._names_backup = set(genes.ATTRIBUTE_NAMES)
        self._map_backup = {k: set(v) for k, v in genes.ATTRIBUTE_NAMES_BY_KIND.items()}
        self._version_backup = genes.ATTRIBUTE_NAMES_VERSION
        genes.ATTRIBUTE_NAMES.clear()
        genes.ATTRIBUTE_NAMES_BY_KIND.clear()
        genes.ATTRIBUTE_NAMES_VERSION = 0
        return self

    def __exit__(self, exc_type, exc, tb):
        genes.ATTRIBUTE_NAMES.clear()
        genes.ATTRIBUTE_NAMES.update(self._names_backup)
        genes.ATTRIBUTE_NAMES_BY_KIND.clear()
        for kind, names in self._map_backup.items():
            genes.ATTRIBUTE_NAMES_BY_KIND[kind] = set(names)
        genes.ATTRIBUTE_NAMES_VERSION = self._version_backup


def test_shared_attribute_vocab_rejects_non_canonical_names():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    vocab.set_allowed_names({"foo"})
    vocab.add_names(["foo"])
    with pytest.raises(ValueError):
        vocab.add_names(["bar"])


def test_teacher_value_targets_allow_string_literals_via_private_tokens():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    vocab.set_allowed_names({"foo"})
    vocab.add_names(["foo"])
    data = [{"foo": "prim::Param"}]
    outputs = build_teacher_attr_value_targets(data, batch_vec=None, shared_vocab=vocab, max_value_dim=4)
    assert outputs and outputs[0][0]
    assert "__value__prim::Param" in vocab.name_to_index


def test_teacher_attr_targets_drop_node_type_metadata():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    vocab.set_allowed_names({"foo"})
    vocab.add_names(["foo"])
    sequences = build_teacher_attr_targets([{"node_type": "aten::add", "foo": 1.0}], batch_vec=None, shared_vocab=vocab)
    assert sequences == [[[vocab.name_to_index["foo"], vocab.eos_index]]]
    assert "node_type" not in vocab.name_to_index


def test_teacher_attr_targets_skip_metadata_only_entries():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    vocab.set_allowed_names(set())
    sequences = build_teacher_attr_targets([{"node_type": "aten::add"}], batch_vec=None, shared_vocab=vocab)
    assert sequences == [[[vocab.eos_index]]]
    assert "node_type" not in vocab.name_to_index


def test_shared_attribute_vocab_tracks_allowed_set_updates():
    allowed = set()
    vocab = SharedAttributeVocab([], embedding_dim=4)
    vocab.set_allowed_names(allowed)
    allowed.add("alpha")
    vocab.add_names(["alpha"])
    assert vocab.ensure_index("alpha") == vocab.name_to_index["alpha"]


def test_wl_histograms_reflect_attribute_differences():
    node_types = torch.tensor([0, 0], dtype=torch.long)
    edge_index = torch.empty((2, 0), dtype=torch.long)
    batch_vec = torch.tensor([0, 1], dtype=torch.long)
    attrs = [{"alpha": 1.0}, {"alpha": 2.0}]
    hist = _weisfeiler_lehman_histograms(
        node_types,
        edge_index,
        batch_vec,
        num_graphs=2,
        node_attributes=attrs,
        iterations=1,
    )
    assert hist is not None
    assert hist.size(0) == 2
    assert not torch.allclose(hist[0], hist[1])


def test_wl_histograms_match_when_attributes_match():
    node_types = torch.tensor([1, 1], dtype=torch.long)
    edge_index = torch.empty((2, 0), dtype=torch.long)
    batch_vec = torch.tensor([0, 1], dtype=torch.long)
    attrs = [{"beta": [0.5, 1.5]}, {"beta": torch.tensor([0.5, 1.5])}]
    hist = _weisfeiler_lehman_histograms(
        node_types,
        edge_index,
        batch_vec,
        num_graphs=2,
        node_attributes=attrs,
        iterations=1,
    )
    assert hist is not None
    assert torch.allclose(hist[0], hist[1])


def test_decoder_skips_attr_loss_on_type_mismatch():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    with _AttrRegistryGuard():
        node_type = genes.NODE_TYPE_OPTIONS[0]
        genes.register_attribute_name(node_type, "foo")
        vocab.set_allowed_names(genes.ATTRIBUTE_NAMES)
        vocab.add_names(list(genes.ATTRIBUTE_NAMES))
        decoder = GraphDecoder(len(genes.NODE_TYPE_OPTIONS), latent_dim=4, shared_attr_vocab=vocab, min_pin_nodes=0)
        decoder.train()
        with torch.no_grad():
            decoder.type_head.weight.zero_()
            decoder.type_head.bias.fill_(-10.0)
            decoder.type_head.bias[0] = 10.0
            decoder.stop_head.weight.zero_()
            decoder.stop_head.bias.fill_(-10.0)
        latent = torch.zeros(1, decoder.latent_dim)
        foo_idx = vocab.name_to_index["foo"]
        teacher_attr_targets = [[[foo_idx, vocab.eos_index]]]
        teacher_attr_value_targets = [[[torch.tensor([1.0])]]]
        match_types = [torch.tensor([0], dtype=torch.long)]
        mismatch_types = [torch.tensor([1], dtype=torch.long)]
        _, aux_match = decoder(
            latent,
            teacher_attr_targets=teacher_attr_targets,
            teacher_attr_value_targets=teacher_attr_value_targets,
            teacher_node_types=match_types,
        )
        assert "loss" in aux_match
        assert "node_type_loss" in aux_match
        assert aux_match.get("node_type_tokens") == 1
        _, aux_mismatch = decoder(
            latent,
            teacher_attr_targets=teacher_attr_targets,
            teacher_attr_value_targets=teacher_attr_value_targets,
            teacher_node_types=mismatch_types,
        )
        assert "loss" not in aux_mismatch
        assert aux_mismatch.get("attr_type_mismatch_skips") == 1
        assert "node_type_loss" in aux_mismatch
        assert aux_mismatch.get("node_type_tokens") == 1
        assert aux_mismatch["node_type_loss"].item() > aux_match["node_type_loss"].item()


def test_graph_decoder_materializes_scalar_attribute_values():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(num_node_types=1, latent_dim=2, shared_attr_vocab=vocab)
    assert decoder._materialize_attribute_value([torch.tensor([0.7])], "bool") is True
    assert decoder._materialize_attribute_value([torch.tensor([2.4])], "int") == 2
    list_vals = decoder._materialize_attribute_value([torch.tensor([1.2]), torch.tensor([3.8])], "list[int]")
    assert list_vals == [1, 4]
    assert decoder._materialize_attribute_value(np.array([0.125], dtype=np.float32), "float") == pytest.approx(0.125)
    literal_idx = vocab.ensure_value_literal("spam")
    literal_vec = decoder.shared_attr_vocab.embedding.weight[literal_idx].detach().clone()
    assert decoder._materialize_attribute_value([literal_vec], "string") == "spam"
    tensor_vals = decoder._materialize_attribute_value(torch.tensor([1.0, 2.0]), "tensor")
    assert torch.allclose(tensor_vals, torch.tensor([1.0, 2.0]))
    fallback_tensor = decoder._materialize_attribute_value(torch.tensor([5.0, 6.0]), None)
    assert torch.allclose(fallback_tensor, torch.tensor([5.0, 6.0]))
    assert decoder._materialize_attribute_value([], "int") is None


def test_graph_decoder_masks_noncanonical_names_per_type():
    with _AttrRegistryGuard():
        kind_a = genes.NODE_TYPE_OPTIONS[0]
        kind_b = genes.NODE_TYPE_OPTIONS[1]
        genes.register_attribute_name(kind_a, "alpha")
        genes.register_attribute_name(kind_b, "beta")
        vocab = SharedAttributeVocab([], embedding_dim=4)
        vocab.set_allowed_names(genes.ATTRIBUTE_NAMES)
        vocab.add_names(list(genes.ATTRIBUTE_NAMES))
        decoder = GraphDecoder(len(genes.NODE_TYPE_OPTIONS), latent_dim=4, shared_attr_vocab=vocab)
        logits = torch.zeros(vocab.embedding.num_embeddings)
        masked = decoder._mask_logits_for_type(0, logits.clone())
        assert masked[vocab.name_to_index["alpha"]] == pytest.approx(0.0)
        assert masked[vocab.name_to_index["beta"]] < -1e3


def test_graph_decoder_allows_metadata_names_globally():
    with _AttrRegistryGuard():
        genes.register_attribute_name(genes.NODE_TYPE_OPTIONS[0], "alpha")
        vocab = SharedAttributeVocab([], embedding_dim=4)
        vocab.set_allowed_names(genes.ATTRIBUTE_NAMES)
        vocab.add_names(list(genes.ATTRIBUTE_NAMES))
        vocab.add_names(["__node_kind__"])
        decoder = GraphDecoder(len(genes.NODE_TYPE_OPTIONS), latent_dim=4, shared_attr_vocab=vocab)
        logits = torch.zeros(vocab.embedding.num_embeddings)
        masked = decoder._mask_logits_for_type(0, logits.clone())
        meta_idx = vocab.name_to_index["__node_kind__"]
        assert masked[meta_idx] == pytest.approx(0.0)
        assert decoder._is_name_allowed_for_type(0, meta_idx)


def test_staged_beta_schedule_phases():
    schedule = StagedBetaSchedule(
        start_beta=0.0,
        target_beta=0.2,
        warmup_epochs=2,
        ramp_epochs=2,
        hold_epochs=1,
        cycle_length=3,
        cycle_floor=0.05,
    )
    values = [schedule.value(i) for i in range(10)]
    assert values[0] == pytest.approx(0.0)
    assert values[1] == pytest.approx(0.0)
    assert values[2] == pytest.approx(0.1)
    assert values[3] == pytest.approx(0.2)
    assert values[4] == pytest.approx(0.2)
    assert values[5] == pytest.approx(0.05)
    assert values[6] > values[5]
    assert values[7] > values[6]


def test_online_trainer_resolves_dynamic_kl_weight():
    model = MinimalGuide()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OnlineTrainer(model, optimizer, metric_keys=[AreaUnderTaskMetrics])
    schedule = StagedBetaSchedule(start_beta=0.0, target_beta=0.5, warmup_epochs=1, ramp_epochs=1)
    trainer.configure_kl_scheduler(schedule, reset_state=True)
    assert trainer._resolve_kl_weight(0.1) == pytest.approx(0.0)
    trainer._kl_global_epoch = 1
    assert trainer._resolve_kl_weight(0.1) == pytest.approx(0.5)
    trainer._kl_global_epoch = 5
    assert trainer._resolve_kl_weight(0.1) == pytest.approx(0.5)
    trainer.configure_kl_scheduler(schedule, reset_state=True)
    assert trainer._kl_global_epoch == 0


def test_online_trainer_resolves_kl_slice_bounds():
    model = MinimalGuide()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OnlineTrainer(model, optimizer, metric_keys=[AreaUnderTaskMetrics])
    trainer.kl_partial_slice_ratio = 0.5
    trainer.kl_partial_slice_start = 1
    assert trainer._resolve_kl_slice_bounds(6) == (1, 4)
    trainer.kl_partial_slice_dims = 2
    assert trainer._resolve_kl_slice_bounds(10) == (1, 3)
    trainer.kl_partial_slice_dims = 0
    assert trainer._resolve_kl_slice_bounds(10) == (1, 1)
    trainer.kl_partial_slice_start = 9
    assert trainer._resolve_kl_slice_bounds(9) is None
    trainer.kl_partial_slice_dims = -1
    trainer.kl_partial_slice_ratio = 0.25
    trainer.kl_partial_slice_start = 0
    assert trainer._resolve_kl_slice_bounds(8) == (0, 2)


def test_reduce_kl_loss_uses_configured_slice():
    model = MinimalGuide()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OnlineTrainer(model, optimizer, metric_keys=[AreaUnderTaskMetrics])
    trainer.kl_partial_slice_dims = 2
    trainer.kl_partial_slice_start = 1
    kl_per_dim = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]], dtype=torch.float, requires_grad=True)
    sliced = trainer._reduce_kl_loss(kl_per_dim)
    expected = torch.tensor([2.0 + 3.0, 3.0 + 4.0]).mean()
    assert sliced.item() == pytest.approx(float(expected))
    trainer.kl_partial_slice_start = 10  # invalid slice falls back to full latent
    full = trainer._reduce_kl_loss(kl_per_dim)
    assert full.item() == pytest.approx(float(kl_per_dim.sum(dim=1).mean()))
    trainer.kl_partial_slice_start = 0
    trainer.kl_partial_slice_dims = 0  # explicit disable
    disabled = trainer._reduce_kl_loss(kl_per_dim)
    assert disabled.item() == pytest.approx(0.0)


def _make_graph(node_count, edges):
    node_types = torch.zeros(node_count, dtype=torch.long)
    node_attributes = [{} for _ in range(node_count)]
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    return Data(node_types=node_types, edge_index=edge_index, node_attributes=node_attributes)


def test_wl_histograms_distinguish_graphs():
    g_chain = _make_graph(3, [(0, 1), (1, 2)])
    g_star = _make_graph(3, [(0, 1), (0, 2)])
    batch = Batch.from_data_list([g_chain, g_star])
    hist = _weisfeiler_lehman_histograms(
        batch.node_types,
        batch.edge_index,
        batch.batch,
        batch.num_graphs,
        iterations=2,
    )
    assert hist is not None
    assert hist.shape[0] == 2
    assert not torch.allclose(hist[0], hist[1])


def test_structural_alignment_loss_handles_present_batches():
    model = MinimalGuide()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OnlineTrainer(model, optimizer, metric_keys=[AreaUnderTaskMetrics])
    trainer.wl_loss_weight = 1.0
    trainer.wl_kernel_iterations = 1
    g1 = _make_graph(3, [(0, 1), (1, 2)])
    g2 = _make_graph(3, [(0, 2), (2, 1)])
    batch = Batch.from_data_list([g1, g2])
    latents = torch.randn(batch.num_graphs, 4)
    loss = trainer._structural_alignment_loss(batch, latents)
    assert loss >= 0
    # Single graph batches skip the loss entirely.
    single_batch = Batch.from_data_list([g1])
    single_loss = trainer._structural_alignment_loss(single_batch, latents[:1])
    assert single_loss.item() == pytest.approx(0.0)


def _three_node_chain_with_attributes(weight_log10_of_the_last_node):
    return Data(
        node_types=torch.tensor([0, 1, 2], dtype=torch.long),
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        node_attributes=[{"bias_sign": 1.0}, {}, {"weight_log10": weight_log10_of_the_last_node}],
    )


def _histograms_of(batch, node_attributes):
    return _weisfeiler_lehman_histograms(
        batch.node_types, batch.edge_index, batch.batch, batch.num_graphs, node_attributes=node_attributes
    )


def test_wl_histograms_of_a_collated_batch_equal_those_of_its_nodes_in_order():
    # The colours are numbered in the order they appear, so two graphs that differ only in their attributes
    # get the same histograms when their attribute lists are swapped; a third graph equal to the first shows
    # whether each graph is read with its own list.
    batch = Batch.from_data_list([_three_node_chain_with_attributes(value) for value in (-1.0, -1.0, -2.0)])
    assert len(batch.node_attributes) == 3  # Batch.from_data_list collates the lists into one list per graph
    attributes_in_node_order = [attributes for graph in batch.node_attributes for attributes in graph]
    histograms_of_the_collated_lists = _histograms_of(batch, batch.node_attributes)
    assert torch.equal(histograms_of_the_collated_lists, _histograms_of(batch, attributes_in_node_order))
    assert torch.equal(histograms_of_the_collated_lists[0], histograms_of_the_collated_lists[1])
    assert not torch.equal(histograms_of_the_collated_lists[0], histograms_of_the_collated_lists[2])


def test_structural_alignment_loss_is_zero_for_two_copies_of_a_graph_with_equal_latents():
    model = MinimalGuide()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OnlineTrainer(model, optimizer, metric_keys=[AreaUnderTaskMetrics])
    trainer.wl_loss_weight = 1.0
    batch = Batch.from_data_list([_three_node_chain_with_attributes(-1.0), _three_node_chain_with_attributes(-1.0)])
    equal_latents = torch.ones(2, 4)
    assert trainer._structural_alignment_loss(batch, equal_latents).item() == pytest.approx(0.0)


def test_structural_alignment_loss_of_a_collated_batch_reads_the_attributes_of_its_nodes():
    model = MinimalGuide()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OnlineTrainer(model, optimizer, metric_keys=[AreaUnderTaskMetrics])
    trainer.wl_loss_weight = 1.0
    batch = Batch.from_data_list([_three_node_chain_with_attributes(-1.0), _three_node_chain_with_attributes(-2.0)])
    # Both distances are divided by their largest value: the WL distance of the two graphs becomes 1 and the
    # distance of their equal latents 0, so the squared error is 1.
    assert trainer._structural_alignment_loss(batch, torch.ones(2, 4)).item() == pytest.approx(1.0)


def test_wl_histograms_tell_apart_two_graphs_that_differ_in_one_attribute_value():
    batch = Batch.from_data_list([_three_node_chain_with_attributes(-1.0), _three_node_chain_with_attributes(-2.0)])
    histograms = _histograms_of(batch, batch.node_attributes)
    assert not torch.equal(histograms[0], histograms[1])


def test_wl_histograms_refuse_attributes_that_match_neither_the_nodes_nor_the_graphs():
    batch = Batch.from_data_list([_three_node_chain_with_attributes(-1.0), _three_node_chain_with_attributes(-1.0)])
    with pytest.raises(ValueError):
        _histograms_of(batch, [{} for _ in range(5)])
    with pytest.raises(ValueError):  # one list per graph, but not one entry per node of the graph
        _histograms_of(batch, [[{}, {}], [{}, {}, {}]])


def test_reconstruction_loss_handles_none_attribute_values():
    model = MinimalGuide()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OnlineTrainer(model, optimizer, metric_keys=[AreaUnderTaskMetrics])
    graph = _make_graph(1, [])
    batch = Batch.from_data_list([graph])
    decoded_graphs = [
        {
            "edge_index": torch.empty((2, 0), dtype=torch.long),
            "node_attributes": [{"scale": None}],
        }
    ]
    target_graph_attrs = [[{"scale": torch.tensor([1.0])}]]

    loss_adj, loss_feat = trainer._compute_reconstruction_losses(
        batch=batch,
        decoded_graphs=decoded_graphs,
        decoder_aux=None,
        target_graph_attrs=target_graph_attrs,
        teacher_force_weight=1.0,
    )

    assert torch.isfinite(loss_adj)
    assert torch.isfinite(loss_feat)
    assert loss_feat.item() > 0.0


def test_reconstruction_loss_skips_type_mismatched_nodes():
    model = MinimalGuide()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OnlineTrainer(model, optimizer, metric_keys=[AreaUnderTaskMetrics])
    graph = _make_graph(1, [])
    batch = Batch.from_data_list([graph])
    decoded_common = {
        "edge_index": torch.empty((2, 0), dtype=torch.long),
        "node_attributes": [{"foo": torch.tensor([0.0])}],
    }
    target_graph_attrs = [[{"foo": torch.tensor([1.0])}]]
    teacher_node_types = [torch.tensor([0], dtype=torch.long)]

    decoded_match = [{**decoded_common, "node_types": torch.tensor([0], dtype=torch.long)}]
    _loss_adj, loss_feat_match = trainer._compute_reconstruction_losses(
        batch=batch,
        decoded_graphs=decoded_match,
        decoder_aux=None,
        target_graph_attrs=target_graph_attrs,
        teacher_node_types=teacher_node_types,
    )
    assert loss_feat_match.item() > 0.0

    decoded_mismatch = [{**decoded_common, "node_types": torch.tensor([1], dtype=torch.long)}]
    _loss_adj, loss_feat_skip = trainer._compute_reconstruction_losses(
        batch=batch,
        decoded_graphs=decoded_mismatch,
        decoder_aux=None,
        target_graph_attrs=target_graph_attrs,
        teacher_node_types=teacher_node_types,
    )
    assert loss_feat_skip.item() == pytest.approx(0.0)


def test_reconstruction_loss_only_skips_mismatched_nodes():
    model = MinimalGuide()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OnlineTrainer(model, optimizer, metric_keys=[AreaUnderTaskMetrics])
    graph = _make_graph(2, [])
    batch = Batch.from_data_list([graph])
    decoded_graphs = [
        {
            "edge_index": torch.empty((2, 0), dtype=torch.long),
            "node_attributes": [
                {"foo": torch.tensor([0.0])},
                {"foo": torch.tensor([0.0])},
            ],
            "node_types": torch.tensor([1, 0], dtype=torch.long),
        }
    ]
    target_graph_attrs = [
        [
            {"foo": torch.tensor([1.0])},
            {"foo": torch.tensor([1.0])},
        ]
    ]
    teacher_node_types = [torch.tensor([0, 0], dtype=torch.long)]

    _loss_adj, loss_feat = trainer._compute_reconstruction_losses(
        batch=batch,
        decoded_graphs=decoded_graphs,
        decoder_aux=None,
        target_graph_attrs=target_graph_attrs,
        teacher_node_types=teacher_node_types,
    )

    assert loss_feat.item() == pytest.approx(1.0)


def test_reconstruction_loss_includes_node_type_term():
    model = MinimalGuide()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OnlineTrainer(model, optimizer, metric_keys=[AreaUnderTaskMetrics])
    graph = _make_graph(1, [])
    batch = Batch.from_data_list([graph])
    decoded_graphs = [
        {
            "edge_index": torch.empty((2, 0), dtype=torch.long),
            "node_attributes": [{"foo": torch.tensor([0.0])}],
            "node_types": torch.tensor([0], dtype=torch.long),
        }
    ]
    target_graph_attrs = [[{"foo": torch.tensor([0.0])}]]
    decoder_aux = {
        "node_type_loss": torch.tensor(2.0),
        "node_type_tokens": 4,
    }
    teacher_node_types = [torch.tensor([0], dtype=torch.long)]

    _loss_adj, loss_feat = trainer._compute_reconstruction_losses(
        batch=batch,
        decoded_graphs=decoded_graphs,
        decoder_aux=decoder_aux,
        target_graph_attrs=target_graph_attrs,
        teacher_node_types=teacher_node_types,
    )

    assert loss_feat.item() == pytest.approx(0.5)


def test_graph_decoder_respects_node_budget(monkeypatch):
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(num_node_types=3, latent_dim=8, shared_attr_vocab=vocab, hidden_dim=4)
    decoder.max_nodes = 0  # Force the decoder to allow only a single node.
    decoder.max_edges_per_node = 1
    decoder.max_edges_per_graph = 1

    with torch.no_grad():
        decoder.stop_head.weight.zero_()
        decoder.stop_head.bias.fill_(-20.0)  # near-zero stop prob ⇒ continue forever without a budget.

    def _always_continue(prob):
        return torch.ones_like(prob)

    monkeypatch.setattr(torch, "bernoulli", _always_continue)

    latent = torch.zeros(1, decoder.latent_dim)
    graphs = decoder(latent)
    assert isinstance(graphs, list)
    assert len(graphs) == 1
    graph = graphs[0]
    assert graph["node_types"].shape[0] == 1  # budget enforces a single node even though sampling never stops.


def test_graph_decoder_marks_max_nodes_hit():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(num_node_types=3, latent_dim=8, shared_attr_vocab=vocab, hidden_dim=4)
    decoder.max_nodes = 0
    decoder.eval()

    latent = torch.zeros(1, decoder.latent_dim)
    graphs = decoder(latent)

    assert isinstance(graphs, list)
    assert graphs, "decoder returned no graphs"
    graph = graphs[0]
    assert graph.get("_max_nodes_hit") is True
    assert graph.get("_decoder_max_nodes") == 0


def test_graph_decoder_marks_max_edges_hit():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(num_node_types=3, latent_dim=8, shared_attr_vocab=vocab, hidden_dim=4)
    decoder.max_edges_per_graph = 0
    decoder.eval()

    latent = torch.zeros(1, decoder.latent_dim)
    graphs = decoder(latent)

    assert graphs, "decoder returned no graphs"
    graph = graphs[0]
    assert graph.get("_max_edges_hit") is True
    assert graph.get("_decoder_max_edges") == 0


def test_graph_decoder_soft_stop_reduces_continue_probability():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(num_node_types=3, latent_dim=8, shared_attr_vocab=vocab, hidden_dim=4)
    decoder.max_nodes = 10
    decoder.node_stop_decay_start_ratio = 0.6
    decoder.node_stop_decay_margin = 0
    decoder.node_stop_decay_min = 0.1

    baseline = torch.full((1, 1), 0.8)
    early = decoder._apply_node_continue_decay(baseline.clone(), emitted_nodes=2, minimum_required_nodes=1)
    assert torch.allclose(early, baseline)

    near_cap = decoder._apply_node_continue_decay(baseline.clone(), emitted_nodes=9, minimum_required_nodes=1)
    assert decoder.node_stop_decay_min <= near_cap.item() < baseline.item()


def test_graph_decoder_edge_soft_stop_reduces_probability():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(num_node_types=3, latent_dim=8, shared_attr_vocab=vocab, hidden_dim=4)
    decoder.max_edges_per_graph = 100
    decoder.edge_stop_decay_start_ratio = 0.5
    decoder.edge_stop_decay_margin = 0
    decoder.edge_stop_decay_min = 0.05

    baseline = torch.full((1,), 0.7)
    early = decoder._apply_edge_continue_decay(baseline.clone(), emitted_edges=10)
    assert torch.allclose(early, baseline)

    near_cap = decoder._apply_edge_continue_decay(baseline.clone(), emitted_edges=90)
    assert decoder.edge_stop_decay_min <= near_cap.item() < baseline.item()


def test_graph_decoder_enforces_min_pin_nodes():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(
        num_node_types=3,
        latent_dim=8,
        shared_attr_vocab=vocab,
        hidden_dim=4,
        min_pin_nodes=3,
    )
    decoder.eval()

    with torch.no_grad():
        decoder.stop_head.weight.zero_()
        decoder.stop_head.bias.fill_(20.0)  # would normally stop immediately

    latent = torch.zeros(1, decoder.latent_dim)
    graphs = decoder(latent)
    graph = graphs[0]
    assert len(graph["node_attributes"]) >= 3


def test_graph_decoder_seeds_input_pin_roles():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(
        num_node_types=3,
        latent_dim=8,
        shared_attr_vocab=vocab,
        hidden_dim=4,
        min_pin_nodes=4,
        required_input_count=2,
    )
    decoder.eval()

    with torch.no_grad():
        decoder.stop_head.weight.zero_()
        decoder.stop_head.bias.fill_(20.0)

    latent = torch.zeros(1, decoder.latent_dim)
    graphs = decoder(latent)
    graph = graphs[0]
    attrs = graph["node_attributes"]
    assert attrs[0]["pin_role"] == "input"
    assert attrs[0]["pin_slot_index"] == 0
    assert attrs[1]["pin_role"] == "input"
    assert attrs[1]["pin_slot_index"] == 1


def test_graph_decoder_seeds_output_pin_roles():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(
        num_node_types=3,
        latent_dim=8,
        shared_attr_vocab=vocab,
        hidden_dim=4,
        min_pin_nodes=5,
        required_input_count=2,
        required_output_slots=[0, 3],
    )
    decoder.eval()

    with torch.no_grad():
        decoder.stop_head.weight.zero_()
        decoder.stop_head.bias.fill_(20.0)

    latent = torch.zeros(1, decoder.latent_dim)
    graph = decoder(latent)[0]
    outputs = [attrs for attrs in graph["node_attributes"] if attrs.get("pin_role") == "output"]
    assert any(attr.get("pin_slot_index") == 0 for attr in outputs)
    assert any(attr.get("pin_slot_index") == 3 for attr in outputs)


def test_graph_decoder_fallbacks_to_min_pin_nodes_for_inputs():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(
        num_node_types=3,
        latent_dim=8,
        shared_attr_vocab=vocab,
        hidden_dim=4,
        min_pin_nodes=5,
        required_input_count=1,
        required_output_slots=[0],
    )
    decoder.eval()

    with torch.no_grad():
        decoder.stop_head.weight.zero_()
        decoder.stop_head.bias.fill_(20.0)

    graph = decoder(torch.zeros(1, decoder.latent_dim))[0]
    attrs = graph["node_attributes"]
    expected_inputs = 4  # min_pin_nodes (5) - len(output slots) (1)
    observed_inputs = [idx for idx, attr in enumerate(attrs) if attr.get("pin_role") == "input"]
    assert len(observed_inputs) >= expected_inputs
    for slot in range(expected_inputs):
        assert attrs[slot]["pin_role"] == "input"
        assert attrs[slot]["pin_slot_index"] == slot


def test_min_nodes_asks_for_nodes_without_counting_them_as_input_pins():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(
        num_node_types=3,
        latent_dim=8,
        shared_attr_vocab=vocab,
        hidden_dim=4,
        min_pin_nodes=2,
        required_input_count=2,
        min_nodes=5,
    )
    decoder.eval()
    with torch.no_grad():
        decoder.stop_head.weight.zero_()
        decoder.stop_head.bias.fill_(20.0)  # the decoder wants to stop at once

    graph = decoder(torch.zeros(1, decoder.latent_dim), sample=False)[0]
    attributes = graph["node_attributes"]
    assert decoder._resolved_required_input_slots() == 2
    assert len(attributes) == 5
    assert [attribute.get("pin_role") == "input" for attribute in attributes] == [True, True, False, False, False]


def test_graph_decoder_reserves_slot_for_outputs_when_inputs_disabled():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(
        num_node_types=3,
        latent_dim=8,
        shared_attr_vocab=vocab,
        hidden_dim=4,
        min_pin_nodes=0,
        required_input_count=0,
        required_output_slots=[0],
    )
    decoder.eval()

    with torch.no_grad():
        decoder.stop_head.weight.zero_()
        decoder.stop_head.bias.fill_(20.0)

    graph = decoder(torch.zeros(1, decoder.latent_dim))[0]
    attrs = graph["node_attributes"]
    inputs = [attr for attr in attrs if attr.get("pin_role") == "input"]
    outputs = [attr for attr in attrs if attr.get("pin_role") == "output"]

    assert inputs, "decoder should synthesize at least one input pin"
    assert outputs, "decoder must leave room for configured outputs"
    assert attrs[len(inputs)]["pin_role"] == "output"
    assert outputs[0]["pin_slot_index"] == 0


def test_graph_decoder_attaches_fallback_edge_when_output_unreferenced():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(
        num_node_types=3,
        latent_dim=8,
        shared_attr_vocab=vocab,
        hidden_dim=4,
        min_pin_nodes=2,
        required_input_count=1,
        required_output_slots=[0],
    )
    decoder.train()

    with torch.no_grad():
        decoder.stop_head.weight.zero_()
        decoder.stop_head.bias.fill_(20.0)
        decoder.edge_head.weight.zero_()
        decoder.edge_head.bias.fill_(-20.0)

    teacher_nodes = decoder._resolved_required_input_slots() + len(decoder.required_output_slots)
    eos = decoder.attr_eos_index
    teacher_attr_targets = [[[eos] for _ in range(teacher_nodes)]]

    graphs, _ = decoder(torch.zeros(1, decoder.latent_dim), teacher_attr_targets=teacher_attr_targets)
    graph = graphs[0]
    edge_index = graph["edge_index"]
    assert edge_index.numel() > 0
    outputs = [idx for idx, attr in enumerate(graph["node_attributes"]) if attr.get("pin_role") == "output"]
    referenced = set(edge_index[1].tolist())
    for node_idx in outputs:
        assert node_idx in referenced


def test_graph_decoder_teacher_forcing_extends_minimum_nodes():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(
        num_node_types=3,
        latent_dim=8,
        shared_attr_vocab=vocab,
        hidden_dim=4,
        min_pin_nodes=4,
        required_input_count=3,
        required_output_slots=[0],
    )
    decoder.train()

    with torch.no_grad():
        decoder.stop_head.weight.zero_()
        decoder.stop_head.bias.fill_(-20.0)

    teacher_nodes = 2  # deliberately less than min_pin_nodes to force decoder-generated extras
    eos = decoder.attr_eos_index
    teacher_attr_targets = [[[eos] for _ in range(teacher_nodes)]]

    graphs, _ = decoder(torch.zeros(1, decoder.latent_dim), teacher_attr_targets=teacher_attr_targets)
    graph = graphs[0]
    attrs = graph["node_attributes"]

    assert len(attrs) >= 4
    inputs = [attr for attr in attrs if attr.get("pin_role") == "input"]
    outputs = [attr for attr in attrs if attr.get("pin_role") == "output"]

    assert len(inputs) >= 3
    assert outputs, "decoder must reserve at least one output slot"


def test_graph_decoder_invokes_pin_enforcement_once(monkeypatch):
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(
        num_node_types=3,
        latent_dim=8,
        shared_attr_vocab=vocab,
        hidden_dim=4,
        min_pin_nodes=4,
        required_input_count=3,
        required_output_slots=[0],
    )
    decoder.eval()

    with torch.no_grad():
        decoder.stop_head.weight.zero_()
        decoder.stop_head.bias.fill_(20.0)

    call_counts: list[int] = []
    original = GraphDecoder._enforce_required_pin_metadata

    def tracker(self, node_attributes):
        call_counts.append(len(node_attributes))
        return original(self, node_attributes)

    monkeypatch.setattr(GraphDecoder, "_enforce_required_pin_metadata", tracker)

    graphs = decoder(torch.zeros(1, decoder.latent_dim))
    assert len(graphs) == 1

    expected_nodes = max(
        decoder._min_required_nodes,
        decoder._resolved_required_input_slots() + len(decoder.required_output_slots),
        1,
    )
    assert len(call_counts) == 1
    node_attrs_len = len(graphs[0]["node_attributes"])
    assert call_counts[0] == node_attrs_len
    assert node_attrs_len >= expected_nodes


# --------------------------------------------------------------------------------------------------
# Decoder defects found by training the decoder on single update rules
# --------------------------------------------------------------------------------------------------
def _decoder_with_one_attribute_type(attribute_names, hidden_dim=16, latent_dim=4):
    """A decoder whose node type 0 owns ``attribute_names`` and whose type head always predicts type 0.

    Call inside ``_AttrRegistryGuard``.
    """
    node_type = genes.NODE_TYPE_OPTIONS[0]
    for attribute_name in attribute_names:
        genes.register_attribute_name(node_type, attribute_name)
    vocab = SharedAttributeVocab([], embedding_dim=8)
    vocab.set_allowed_names(genes.ATTRIBUTE_NAMES)
    vocab.add_names(sorted(genes.ATTRIBUTE_NAMES))
    decoder = GraphDecoder(
        len(genes.NODE_TYPE_OPTIONS),
        latent_dim=latent_dim,
        shared_attr_vocab=vocab,
        hidden_dim=hidden_dim,
        min_pin_nodes=0,
    )
    with torch.no_grad():
        decoder.type_head.weight.zero_()
        decoder.type_head.bias.fill_(-10.0)
        decoder.type_head.bias[0] = 10.0
    return decoder, vocab


def test_graph_decoder_returns_one_graph_per_latent():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(num_node_types=3, latent_dim=8, shared_attr_vocab=vocab, hidden_dim=4)
    decoder.eval()
    torch.manual_seed(0)
    graphs = decoder(torch.randn(5, decoder.latent_dim))
    assert len(graphs) == 5
    for graph in graphs:
        assert graph["node_types"].numel() == len(graph["node_attributes"]) >= 1


def test_teacher_forcing_supervises_the_attributes_of_every_graph_in_a_batch():
    with _AttrRegistryGuard():
        decoder, vocab = _decoder_with_one_attribute_type(["foo"])
        decoder.train()
        foo_index = vocab.name_to_index["foo"]
        node_counts = [1, 2, 3]
        teacher_attr_targets = [[[foo_index, vocab.eos_index] for _ in range(count)] for count in node_counts]
        teacher_attr_value_targets = [[[torch.tensor([1.0])] for _ in range(count)] for count in node_counts]
        teacher_node_types = [torch.zeros(count, dtype=torch.long) for count in node_counts]
        graphs, decoder_aux = decoder(
            torch.zeros(len(node_counts), decoder.latent_dim),
            teacher_attr_targets=teacher_attr_targets,
            teacher_attr_value_targets=teacher_attr_value_targets,
            teacher_node_types=teacher_node_types,
        )
    assert [len(graph["node_attributes"]) for graph in graphs] == node_counts
    total_nodes = sum(node_counts)
    assert decoder_aux["node_type_tokens"] == total_nodes
    assert decoder_aux["attribute_tokens"] == 2 * total_nodes  # the name and the end-of-sequence token per node
    assert decoder_aux["attr_value_tokens"] == total_nodes
    assert all("foo" in attributes for graph in graphs for attributes in graph["node_attributes"])


def test_attribute_values_of_one_node_can_differ_by_attribute_name():
    with _AttrRegistryGuard():
        decoder, vocab = _decoder_with_one_attribute_type(["alpha", "beta"])
        decoder.train()
        target_values = {"alpha": 0.0, "beta": 3.0}
        names_in_order = ["alpha", "beta"]
        teacher_attr_targets = [[[vocab.name_to_index[name] for name in names_in_order] + [vocab.eos_index]]]
        teacher_attr_value_targets = [[[torch.tensor([target_values[name]]) for name in names_in_order]]]
        teacher_node_types = [torch.zeros(1, dtype=torch.long)]
        latent = torch.zeros(1, decoder.latent_dim)
        torch.manual_seed(0)
        optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-2)
        for _ in range(300):
            optimizer.zero_grad()
            _, decoder_aux = decoder(
                latent,
                teacher_attr_targets=teacher_attr_targets,
                teacher_attr_value_targets=teacher_attr_value_targets,
                teacher_node_types=teacher_node_types,
            )
            loss = decoder_aux["attr_value_loss"] / decoder_aux["attr_value_tokens"]
            loss = loss + decoder_aux["loss"] / decoder_aux["attribute_tokens"]
            loss = loss + decoder_aux["attr_dim_loss"] / decoder_aux["attr_dim_tokens"]
            loss.backward()
            optimizer.step()
        decoder.eval()
        with torch.no_grad():
            decoder.stop_head.weight.zero_()
            decoder.stop_head.bias.fill_(20.0)  # one node, as in the target
            graphs = decoder(latent, sample=False)
    attributes = graphs[0]["node_attributes"][0]
    for name, target_value in target_values.items():
        assert float(attributes[name].reshape(-1)[0]) == pytest.approx(target_value, abs=0.1)


def test_teacher_forcing_counts_the_attribute_values_of_each_name_apart():
    with _AttrRegistryGuard():
        decoder, vocab = _decoder_with_one_attribute_type(["alpha", "beta"])
        decoder.train()
        alpha_index, beta_index = vocab.name_to_index["alpha"], vocab.name_to_index["beta"]
        # Node 0 has type 0, which the decoder predicts; node 1 has type 1, so its two values are not scored.
        teacher_attr_targets = [[[alpha_index, beta_index, vocab.eos_index], [alpha_index, vocab.eos_index]]]
        teacher_attr_value_targets = [[[torch.tensor([0.0]), torch.tensor([100.0])], [torch.tensor([1.0, 2.0])]]]
        with torch.no_grad():
            _, decoder_aux = decoder(
                torch.zeros(1, decoder.latent_dim),
                teacher_attr_targets=teacher_attr_targets,
                teacher_attr_value_targets=teacher_attr_value_targets,
                teacher_node_types=[torch.tensor([0, 1])],
            )
    by_name = decoder_aux["attr_values_by_name"]
    assert set(by_name) == {"alpha", "beta"}
    assert by_name["alpha"]["scored"] == 1 and by_name["beta"]["scored"] == 1
    assert by_name["alpha"]["not_scored_for_type_mismatch"] == 2
    assert by_name["beta"]["not_scored_for_type_mismatch"] == 0
    assert decoder_aux["attr_type_mismatch_skips"] == 1
    assert sum(counts["scored"] for counts in by_name.values()) == decoder_aux["attr_value_tokens"] == 2
    assert sum(counts["close"] for counts in by_name.values()) == decoder_aux["attr_value_close"]
    total_error = sum(counts["abs_error"] for counts in by_name.values())
    assert total_error == pytest.approx(decoder_aux["attr_value_abs_error"])
    # An untrained value head gives values of a few units at most, so each error belongs to its own target.
    assert by_name["alpha"]["abs_error"] < 10.0 < 90.0 < by_name["beta"]["abs_error"]


def test_graph_deconvolution_keeps_each_node_own_embedding():
    from search_space_compression import GraphDeconvNet

    torch.manual_seed(0)
    layer = GraphDeconvNet(6, 6)
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)  # 0 -> 1 -> 2
    node_embeddings = torch.randn(3, 6)
    reference = layer(edge_index, node_embeddings)
    for changed_node in range(3):
        changed_embeddings = node_embeddings.clone()
        changed_embeddings[changed_node] += 1.0
        changed = layer(edge_index, changed_embeddings)
        assert not torch.allclose(changed[changed_node], reference[changed_node])
    # a message still reaches the target of an edge, also from a node without predecessors
    changed_embeddings = node_embeddings.clone()
    changed_embeddings[0] += 1.0
    assert not torch.allclose(layer(edge_index, changed_embeddings)[1], reference[1])
    # and the layer is the same function with and without edges for an isolated node
    without_edges = layer(torch.empty((2, 0), dtype=torch.long), node_embeddings)
    with_other_edges = layer(torch.tensor([[1], [2]], dtype=torch.long), node_embeddings)
    assert torch.allclose(without_edges[0], with_other_edges[0])


def test_graph_deconvolution_normalizes_messages_by_degree():
    from search_space_compression import GraphDeconvNet

    layer = GraphDeconvNet(1, 1)
    with torch.no_grad():
        layer.lin.weight.fill_(1.0)
        layer.lin.bias.zero_()
        layer.bias.zero_()
    # Nodes 0..3 all send to node 4, whose in-degree is 4; the senders have no predecessor, so their degree
    # is clamped at 1. Four unit messages add up to 4 / sqrt(4 * 1) = 2. The refinement of node 4 is
    # relu(own 1 + received 2) = 3 and the residual layer returns 1 + 3; a sender gets 1 + relu(1).
    edge_index = torch.tensor([[0, 1, 2, 3], [4, 4, 4, 4]], dtype=torch.long)
    refined = layer(edge_index, torch.ones(5, 1))
    assert refined[4].item() == pytest.approx(1.0 + 3.0)
    assert refined[0].item() == pytest.approx(1.0 + 1.0)
    # a layer that changes the embedding size cannot be residual and returns the refinement alone
    widening_layer = GraphDeconvNet(1, 2)
    with torch.no_grad():
        widening_layer.lin.weight.fill_(1.0)
        widening_layer.lin.bias.zero_()
    assert widening_layer(edge_index, torch.ones(5, 1))[4].tolist() == pytest.approx([3.0, 3.0])


def test_decoding_without_sampling_gives_the_same_graph_every_time():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(num_node_types=3, latent_dim=8, shared_attr_vocab=vocab, hidden_dim=8, min_pin_nodes=0)
    decoder.eval()
    decoder.max_nodes = 12
    with torch.no_grad():
        decoder.stop_head.weight.zero_()
        decoder.stop_head.bias.fill_(-0.2)  # stop probability 0.45: a sampled decode stops at a random node
        decoder.edge_head.weight.zero_()
        decoder.edge_head.bias.fill_(0.2)  # edge probability 0.55
    torch.manual_seed(0)
    latent = torch.randn(1, decoder.latent_dim)
    first = decoder(latent, sample=False)[0]
    second = decoder(latent, sample=False)[0]
    assert first["node_types"].tolist() == second["node_types"].tolist()
    assert first["edge_index"].tolist() == second["edge_index"].tolist()
    # every edge has probability above one half, so the thresholded decode holds all of them
    node_count = first["node_types"].numel()
    assert first["edge_index"].size(1) == node_count * (node_count - 1) // 2
    sampled_node_counts = {decoder(latent)[0]["node_types"].numel() for _ in range(20)}
    assert len(sampled_node_counts) > 1


def test_teacher_forced_refinement_reads_the_teacher_edges():
    """With a target adjacency the attribute heads must see the target graph, not the decoder's own guess."""
    with _AttrRegistryGuard():
        decoder, vocab = _decoder_with_one_attribute_type(["foo"])
        decoder.train()
        foo_index = vocab.name_to_index["foo"]
        with torch.no_grad():
            decoder.edge_head.weight.zero_()
            decoder.edge_head.bias.fill_(-20.0)  # the decoder itself predicts no edge
        teacher_arguments = dict(
            teacher_attr_targets=[[[foo_index, vocab.eos_index] for _ in range(2)]],
            teacher_attr_value_targets=[[[torch.tensor([1.0])] for _ in range(2)]],
            teacher_node_types=[torch.zeros(2, dtype=torch.long)],
        )
        latent = torch.zeros(1, decoder.latent_dim)
        with_edge = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
        without_edge = torch.zeros(2, 2)
        _, aux_with_edge = decoder(latent, teacher_adj_targets=[with_edge], **teacher_arguments)
        _, aux_without_edge = decoder(latent, teacher_adj_targets=[without_edge], **teacher_arguments)
    # the value loss of node 1 depends on whether the refinement saw the edge 0 -> 1
    assert aux_with_edge["attr_value_loss"].item() != pytest.approx(aux_without_edge["attr_value_loss"].item())


def test_teacher_structure_losses_are_not_divided_by_the_number_of_graphs():
    model = MinimalGuide()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OnlineTrainer(model, optimizer, metric_keys=[AreaUnderTaskMetrics])
    batch = Batch.from_data_list([_make_graph(1, []) for _ in range(4)])
    decoded_graphs = [
        {
            "edge_index": torch.empty((2, 0), dtype=torch.long),
            "node_attributes": [{}],
            "node_types": torch.tensor([0], dtype=torch.long),
        }
        for _ in range(4)
    ]
    target_graph_attrs = [[{}] for _ in range(4)]
    decoder_aux = {
        "node_loss": torch.tensor(8.0),
        "node_tokens": 8,  # mean stop loss 1.0
        "edge_loss": torch.tensor(6.0),
        "edge_tokens": 12,  # mean edge loss 0.5
    }
    loss_adj, _loss_feat = trainer._compute_reconstruction_losses(
        batch=batch, decoded_graphs=decoded_graphs, decoder_aux=decoder_aux, target_graph_attrs=target_graph_attrs
    )
    assert loss_adj.item() == pytest.approx(1.5)


def _decoder_that_never_stops():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(num_node_types=3, latent_dim=8, shared_attr_vocab=vocab, hidden_dim=4)
    with torch.no_grad():
        decoder.stop_head.weight.zero_()
        decoder.stop_head.bias.fill_(-20.0)
    decoder.eval()
    return decoder


def test_decoding_stops_at_the_node_budget_of_the_caller():
    decoder = _decoder_that_never_stops()
    graph = decoder(torch.zeros(1, decoder.latent_dim), sample=False, max_nodes=6)[0]
    assert graph["node_types"].numel() == 6
    assert graph["_max_nodes_hit"] is True
    assert graph["_decoder_max_nodes"] == 6


def _decoder_that_stops_only_at_its_limit(monkeypatch, node_limit):
    decoder = _decoder_that_never_stops()
    decoder.max_nodes = node_limit
    # The soft stop lowers the probability to continue near the limit; without it only the limit ends a graph.
    monkeypatch.setattr(decoder, "_apply_node_continue_decay", lambda continue_prob, **_: continue_prob)
    return decoder


def test_node_budget_of_the_caller_cannot_exceed_the_limit_of_the_decoder(monkeypatch):
    decoder = _decoder_that_stops_only_at_its_limit(monkeypatch, 3)
    graph = decoder(torch.zeros(1, decoder.latent_dim), sample=False, max_nodes=50)[0]
    assert graph["node_types"].numel() == 3
    assert graph["_max_nodes_hit"] is True
    assert graph["_decoder_max_nodes"] == 3


@pytest.mark.parametrize("node_limit", [1, 3, 5])
def test_a_decode_without_teacher_emits_at_most_the_node_limit_of_the_decoder(monkeypatch, node_limit):
    decoder = _decoder_that_stops_only_at_its_limit(monkeypatch, node_limit)
    graph = decoder(torch.zeros(1, decoder.latent_dim), sample=False)[0]
    assert graph["node_types"].numel() == node_limit
    assert graph["_max_nodes_hit"] is True
    assert graph["_decoder_max_nodes"] == node_limit


@pytest.mark.parametrize("edge_decoder", ["recurrent", "pairwise"])
@pytest.mark.parametrize("feed_node_types", [False, True])
@pytest.mark.parametrize("sample", [False, True])
def test_a_node_budget_below_the_required_minimum_still_decodes_every_required_node(
    edge_decoder, feed_node_types, sample
):
    """A caller's budget below the decoder's minimum (scripts/evaluate_latent_guidance.py with a small
    ``--max-decoded-nodes``) ends the node loop early; the decoder then decodes the missing nodes one by one.

    Padding would add nodes of type 0 without edges, so the type of every node and the edge into the output pin
    show that the nodes after the first were decoded."""
    vocabulary = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(
        num_node_types=3,
        latent_dim=8,
        shared_attr_vocab=vocabulary,
        hidden_dim=4,
        required_input_count=2,
        required_output_slots=[0],
        min_nodes=5,
        edge_decoder=edge_decoder,
        feed_node_types=feed_node_types,
    )
    with torch.no_grad():
        decoder.type_head.weight.zero_()
        # every decoded node gets type 2, also when types are drawn (another type has probability 2 / (2 + e^50))
        decoder.type_head.bias.copy_(torch.tensor([0.0, 0.0, 50.0]))
    decoder.eval()
    graph = decoder(torch.zeros(1, decoder.latent_dim), sample=sample, max_nodes=1)[0]
    assert graph["_max_nodes_hit"] is True
    assert graph["node_types"].tolist() == [2, 2, 2, 2, 2]
    pins = [(attributes.get("pin_role"), attributes.get("pin_slot_index")) for attributes in graph["node_attributes"]]
    assert pins == [("input", 0), ("input", 1), ("output", 0), (None, None), (None, None)]
    edge_targets = graph["edge_index"][1].tolist()
    assert 2 in edge_targets  # an edge into the output pin
    assert all(source < target for source, target in graph["edge_index"].t().tolist())


def _teacher_forced_chain_decode(decoder, node_count):
    chain = torch.zeros(node_count, node_count)
    for node in range(1, node_count):
        chain[node - 1, node] = 1.0
    graphs, decoder_aux = decoder(
        torch.zeros(1, decoder.latent_dim),
        teacher_attr_targets=[[[decoder.shared_attr_vocab.eos_index] for _ in range(node_count)]],
        teacher_adj_targets=[chain],
        teacher_node_types=[torch.zeros(node_count, dtype=torch.long)],
    )
    return graphs[0], decoder_aux


def test_teacher_forcing_trains_the_stop_after_the_last_node_of_a_target_at_the_node_limit(monkeypatch):
    decoder = _decoder_that_stops_only_at_its_limit(monkeypatch, 3)
    decoder.train()
    graph, decoder_aux = _teacher_forced_chain_decode(decoder, 3)
    assert graph["node_types"].numel() == 3
    assert not graph.get("_max_nodes_hit")
    # four stop decisions: to go on before each of the three nodes and to stop after the last; the decoder that
    # never stops gets only the last one wrong, and the loss of that one decision is log(1 + e^20), about 20
    assert decoder_aux["node_tokens"] == 4
    assert decoder_aux["stop_correct"] == 3
    assert float(decoder_aux["node_loss"]) > 19.0
    # a target larger than the limit is cut at the limit
    graph, _ = _teacher_forced_chain_decode(decoder, 5)
    assert graph["node_types"].numel() == 3
    assert graph["_max_nodes_hit"] is True


def test_decoder_can_drop_latent_dimensions():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(num_node_types=3, latent_dim=8, shared_attr_vocab=vocab, hidden_dim=4)
    weight_before = decoder.node_hidden_state_init.weight.detach().clone()
    bias_before = decoder.node_hidden_state_init.bias.detach().clone()
    kept_dimensions = torch.tensor([0, 2, 5])
    decoder.prune_latent_dims(kept_dimensions)
    assert decoder.latent_dim == 3
    assert torch.equal(decoder.node_hidden_state_init.weight, weight_before[:, kept_dimensions])
    assert torch.equal(decoder.node_hidden_state_init.bias, bias_before)
    decoder.eval()
    assert len(decoder(torch.zeros(2, 3), sample=False, max_nodes=3)) == 2


def test_pin_debug_snapshot_is_written_only_on_request(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(num_node_types=3, latent_dim=8, shared_attr_vocab=vocab, hidden_dim=4)
    decoder._emit_pin_debug_snapshot([{"pin_role": "input"}])
    assert not (tmp_path / "debug_guided_offspring").exists()
    monkeypatch.setattr(search_space_compression, "DEBUG_DECODER", True)
    decoder._emit_pin_debug_snapshot([{"pin_role": "input"}])
    assert len(list((tmp_path / "debug_guided_offspring" / "pin_debug").glob("pin_debug_*.json"))) == 1


def test_optimizer_follows_the_embedding_when_the_vocabulary_grows():
    model = MinimalGuide()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OnlineTrainer(model, optimizer, metric_keys=[AreaUnderTaskMetrics])
    first_weight = model.shared_attr_vocab.embedding.weight
    optimizer_parameters = lambda: [parameter for group in optimizer.param_groups for parameter in group["params"]]
    assert any(parameter is first_weight for parameter in optimizer_parameters())
    first_weight.sum().backward()
    optimizer.step()  # the optimizer now keeps a state for the first embedding
    assert first_weight in optimizer.state

    model.shared_attr_vocab.add_names(["foo", "bar"])
    grown_weight = model.shared_attr_vocab.embedding.weight
    assert grown_weight is not first_weight
    trainer._follow_replaced_vocabulary_embedding()

    assert any(parameter is grown_weight for parameter in optimizer_parameters())
    assert not any(parameter is first_weight for parameter in optimizer_parameters())
    assert first_weight not in optimizer.state
    assert len(optimizer_parameters()) == len(list(model.parameters()))
    rows_before = grown_weight.detach().clone()
    optimizer.zero_grad()
    grown_weight.sum().backward()
    optimizer.step()
    assert not torch.equal(grown_weight.detach(), rows_before)  # the embedding in use is trained


def test_teacher_forced_decision_rates_from_counts():
    rates = teacher_forced_decision_rates(
        {
            "node_tokens": 4,
            "stop_correct": 3,
            "node_type_tokens": 3,
            "node_type_correct": 3,
            "edge_tokens": 10,
            "edge_correct": 9,
            "edge_positive_targets": 2,
            "edge_positive_found": 1,
            "attribute_tokens": 0,
            "attr_value_tokens": 5,
            "attr_value_close": 4,
            "attr_value_abs_error": 1.0,
            "attr_type_mismatch_skips": 2,
        }
    )
    assert rates["stop_accuracy"] == pytest.approx(0.75)
    assert rates["node_type_accuracy"] == pytest.approx(1.0)
    assert rates["edge_accuracy"] == pytest.approx(0.9)
    assert rates["edge_recall"] == pytest.approx(0.5)
    assert np.isnan(rates["attribute_name_accuracy"])  # no decision was made
    assert rates["attribute_value_close"] == pytest.approx(0.8)
    assert rates["attribute_value_mean_abs_error"] == pytest.approx(0.2)
    assert rates["nodes_skipped_for_type_mismatch"] == 2
    assert all(np.isnan(value) or value == 0 for value in teacher_forced_decision_rates(None).values())


def test_decoder_counts_its_right_teacher_forced_decisions():
    with _AttrRegistryGuard():
        decoder, vocab = _decoder_with_one_attribute_type(["foo"])
        decoder.train()
        with torch.no_grad():
            decoder.stop_head.weight.zero_()
            decoder.stop_head.bias.fill_(-20.0)  # the decoder never wants to stop
        foo_index = vocab.name_to_index["foo"]
        node_count = 3
        adjacency = torch.zeros(node_count, node_count)
        adjacency[0, 1] = 1.0
        graphs, decoder_aux = decoder(
            torch.zeros(1, decoder.latent_dim),
            teacher_attr_targets=[[[foo_index, vocab.eos_index] for _ in range(node_count)]],
            teacher_attr_value_targets=[[[torch.tensor([1.0])] for _ in range(node_count)]],
            teacher_adj_targets=[adjacency],
            teacher_node_types=[torch.zeros(node_count, dtype=torch.long)],
        )
    rates = teacher_forced_decision_rates(decoder_aux)
    # three decisions to continue are right, the decision to stop after the third node is wrong
    assert decoder_aux["node_tokens"] == node_count + 1
    assert rates["stop_accuracy"] == pytest.approx(node_count / (node_count + 1))
    assert rates["node_type_accuracy"] == pytest.approx(1.0)  # the type head always predicts type 0
    assert decoder_aux["edge_tokens"] == 3  # one decision for every pair of nodes
    assert decoder_aux["edge_positive_targets"] == 1
    assert 0.0 <= rates["edge_recall"] <= 1.0
    assert rates["nodes_skipped_for_type_mismatch"] == 0


def _pairwise_decoder(**decoder_arguments):
    vocab = SharedAttributeVocab([], embedding_dim=4)
    settings = dict(num_node_types=3, latent_dim=8, shared_attr_vocab=vocab, hidden_dim=8, min_pin_nodes=0)
    settings.update(decoder_arguments)
    return GraphDecoder(edge_decoder="pairwise", **settings)


def _set_pairwise_edge_logit(decoder, logit):
    with torch.no_grad():
        decoder.edge_scorer[-1].weight.zero_()
        decoder.edge_scorer[-1].bias.fill_(logit)


def test_unknown_edge_decoder_is_refused():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    with pytest.raises(ValueError, match="edge_decoder"):
        GraphDecoder(num_node_types=3, latent_dim=8, shared_attr_vocab=vocab, edge_decoder="attention")


def test_pairwise_edge_scores_follow_the_earlier_nodes_and_their_distance():
    torch.manual_seed(0)
    decoder = _pairwise_decoder()
    earlier_nodes = [torch.randn(8) for _ in range(4)]
    new_node = torch.randn(8)
    logits = decoder._pairwise_edge_logits(earlier_nodes, new_node)
    assert logits.shape == (4,)
    assert len({round(value, 6) for value in logits.tolist()}) == 4
    # another new node gives other scores
    assert decoder._pairwise_edge_logits(earlier_nodes, torch.randn(8)).tolist() != pytest.approx(logits.tolist())
    # the same earlier node at another distance gets another score
    same_node_twice = decoder._pairwise_edge_logits([earlier_nodes[0], earlier_nodes[0]], new_node)
    assert same_node_twice[0].item() != pytest.approx(same_node_twice[1].item(), abs=1e-6)
    # without the distance each score belongs to one earlier node: reordering the nodes reorders the scores
    with torch.no_grad():
        decoder.edge_distance_embedding.weight.zero_()
    logits = decoder._pairwise_edge_logits(earlier_nodes, new_node)
    reversed_logits = decoder._pairwise_edge_logits(earlier_nodes[::-1], new_node)
    assert reversed_logits.tolist() == pytest.approx(logits.flip(0).tolist(), abs=1e-6)


def test_distances_beyond_the_last_bucket_share_one_embedding():
    decoder = _pairwise_decoder()
    bucket_count = decoder.edge_distance_embedding.num_embeddings
    same_node = torch.ones(8)
    logits = decoder._pairwise_edge_logits([same_node] * (bucket_count + 3), torch.zeros(8))
    # the four nodes farthest from the new one are in the last bucket
    assert logits[:4].tolist() == pytest.approx([logits[0].item()] * 4, abs=1e-6)
    assert logits[4].item() != pytest.approx(logits[3].item(), abs=1e-6)


def test_pairwise_edge_decoder_supervises_every_pair_of_nodes():
    torch.manual_seed(0)
    decoder = _pairwise_decoder()
    decoder.train()
    _set_pairwise_edge_logit(decoder, -2.0)  # the decoder predicts no edge
    node_count = 5
    target_adjacency = torch.zeros(node_count, node_count)
    target_adjacency[0, 3] = 1.0
    target_adjacency[2, 4] = 1.0
    _, decoder_aux = decoder(
        torch.randn(1, decoder.latent_dim),
        teacher_adj_targets=[target_adjacency],
        teacher_attr_targets=[[[decoder.attr_eos_index] for _ in range(node_count)]],
        teacher_node_types=[torch.zeros(node_count, dtype=torch.long)],
    )
    pair_count = node_count * (node_count - 1) // 2
    assert decoder_aux["edge_tokens"] == pair_count
    assert decoder_aux["edge_positive_targets"] == 2
    assert decoder_aux["edge_positive_found"] == 0
    assert decoder_aux["edge_correct"] == pair_count - 2
    # the summed loss is that of eight absent edges scored at logit -2 and two present ones
    expected_loss = (pair_count - 2) * math.log1p(math.exp(-2.0)) + 2 * math.log1p(math.exp(2.0))
    assert decoder_aux["edge_loss"].item() == pytest.approx(expected_loss, rel=1e-5)


def _decoder_that_wants_every_edge(edge_decoder):
    vocab = SharedAttributeVocab([], embedding_dim=4)
    decoder = GraphDecoder(
        num_node_types=3,
        latent_dim=8,
        shared_attr_vocab=vocab,
        hidden_dim=8,
        min_pin_nodes=0,
        edge_decoder=edge_decoder,
    )
    decoder.eval()
    with torch.no_grad():
        decoder.stop_head.weight.zero_()
        decoder.stop_head.bias.fill_(-20.0)  # never stops by itself
        decoder.edge_head.weight.zero_()
        decoder.edge_head.bias.fill_(20.0)
    if edge_decoder == "pairwise":
        _set_pairwise_edge_logit(decoder, 20.0)
    return decoder


def test_pairwise_edge_decoder_keeps_the_edge_caps_of_the_recurrent_one():
    """With every edge wanted, both edge decoders return the same edges under the same caps."""
    latent = torch.zeros(1, 8)
    for max_edges_per_node, max_edges_per_graph in ((256, 1000), (2, 1000), (256, 7)):
        decoded = {}
        for edge_decoder in ("recurrent", "pairwise"):
            decoder = _decoder_that_wants_every_edge(edge_decoder)
            decoder.max_edges_per_node = max_edges_per_node
            decoder.max_edges_per_graph = max_edges_per_graph
            first = decoder(latent, sample=False, max_nodes=6)[0]
            second = decoder(latent, sample=False, max_nodes=6)[0]
            assert first["edge_index"].tolist() == second["edge_index"].tolist()
            decoded[edge_decoder] = first["edge_index"].tolist()
        assert decoded["pairwise"] == decoded["recurrent"]
        sources, targets = decoded["pairwise"]
        assert all(source < target for source, target in zip(sources, targets))
        incoming_counts = torch.bincount(torch.tensor(targets), minlength=6).tolist()
        assert max(incoming_counts) <= max_edges_per_node
        assert len(sources) <= max_edges_per_graph
        if (max_edges_per_node, max_edges_per_graph) == (256, 1000):
            assert len(sources) == 6 * 5 // 2
        if max_edges_per_node == 2:
            assert incoming_counts == [0, 1, 2, 2, 2, 2]


def test_pairwise_edge_decoder_samples_edges_from_their_probabilities():
    torch.manual_seed(0)
    decoder = _decoder_that_wants_every_edge("pairwise")
    _set_pairwise_edge_logit(decoder, 0.0)  # probability one half
    latent = torch.randn(1, decoder.latent_dim)
    edge_counts = [decoder(latent, sample=True, max_nodes=8)[0]["edge_index"].size(1) for _ in range(30)]
    assert len(set(edge_counts)) > 1
    # 28 pairs at probability one half: the mean is 14, and the mean of 30 draws stays well inside [10, 18]
    assert 10 < sum(edge_counts) / len(edge_counts) < 18
    assert decoder(latent, sample=False, max_nodes=8)[0]["edge_index"].size(1) == 0  # 0.5 is not above the threshold


def test_edge_decay_of_one_probability_matches_the_tensor_version():
    decoder = _pairwise_decoder()
    decoder.max_edges_per_graph = 100
    for emitted_edges in (0, 10, 20, 21, 22, 40, 60, 99, 100, 150):
        for edge_probability in (0.0, 0.3, 0.9, 1.0):
            as_tensor = decoder._apply_edge_continue_decay(torch.tensor([edge_probability]), emitted_edges).item()
            as_float = decoder._edge_probability_after_decay(edge_probability, emitted_edges)
            assert as_float == pytest.approx(as_tensor, abs=1e-6), (emitted_edges, edge_probability)


def test_edge_loss_of_the_pairwise_decoder_trains_the_scorer_and_not_the_edge_gru():
    torch.manual_seed(0)
    decoder = _pairwise_decoder()
    decoder.train()
    node_count = 4
    target_adjacency = torch.zeros(node_count, node_count)
    target_adjacency[1, 3] = 1.0
    _, decoder_aux = decoder(
        torch.randn(1, decoder.latent_dim),
        teacher_adj_targets=[target_adjacency],
        teacher_attr_targets=[[[decoder.attr_eos_index] for _ in range(node_count)]],
        teacher_node_types=[torch.zeros(node_count, dtype=torch.long)],
    )
    decoder_aux["edge_loss"].backward()
    assert decoder.edge_scorer[0].weight.grad.abs().sum().item() > 0
    assert decoder.node_rnn.weight_hh.grad.abs().sum().item() > 0  # the scores read the node states
    assert decoder.edge_rnn.weight_hh.grad is None
    assert decoder.edge_head.weight.grad is None


def _decoder_that_feeds_node_types(**decoder_arguments):
    vocab = SharedAttributeVocab([], embedding_dim=4)
    settings = dict(num_node_types=3, latent_dim=8, shared_attr_vocab=vocab, hidden_dim=8, min_pin_nodes=0)
    settings.update(decoder_arguments)
    return GraphDecoder(edge_decoder="pairwise", feed_node_types=True, **settings)


def _teacher_arguments(decoder, node_types):
    node_count = len(node_types)
    return dict(
        teacher_adj_targets=[torch.zeros(node_count, node_count)],
        teacher_attr_targets=[[[decoder.attr_eos_index] for _ in range(node_count)]],
        teacher_node_types=[torch.tensor(node_types, dtype=torch.long)],
    )


def test_node_gru_without_type_feedback_reads_no_input():
    decoder = _pairwise_decoder()
    assert decoder.node_rnn.input_size == 0
    assert not hasattr(decoder, "emitted_type_embedding")
    assert decoder._node_rnn_input(0, torch.zeros(1, 8)).shape == (1, 0)


def test_node_gru_with_type_feedback_reads_the_type_before_and_the_latent():
    decoder = _decoder_that_feeds_node_types()
    assert decoder.node_rnn.input_size == 16
    assert decoder.emitted_type_embedding.num_embeddings == 4  # three types and "no node yet"
    latent_state = torch.arange(8.0).reshape(1, 8)
    node_input = decoder._node_rnn_input(2, latent_state)
    assert node_input[0, :8].tolist() == decoder.emitted_type_embedding.weight[2].tolist()
    assert node_input[0, 8:].tolist() == latent_state[0].tolist()


def test_teacher_types_reach_the_next_type_decision():
    """Under teacher forcing the type of node 1 depends on the teacher's type for node 0."""
    torch.manual_seed(0)
    decoder = _decoder_that_feeds_node_types()
    decoder.train()
    latent = torch.randn(1, decoder.latent_dim)
    losses = {}
    for first_type in (0, 2):
        _, decoder_aux = decoder(latent, **_teacher_arguments(decoder, [first_type, 1, 1]))
        losses[first_type] = decoder_aux
    # the loss of node 0 differs because its target differs; compare a decoder that does not feed types back
    without_feedback = _pairwise_decoder()
    without_feedback.train()
    type_logits = {}
    for name, candidate in (("with", decoder), ("without", without_feedback)):
        type_logits[name] = []
        for first_type in (0, 2):
            recorded = []
            hook = candidate.type_head.register_forward_hook(lambda module, inputs, output: recorded.append(output))
            candidate(latent, **_teacher_arguments(candidate, [first_type, 1, 1]))
            hook.remove()
            type_logits[name].append(recorded[1].detach().reshape(-1))  # the logits of node 1
    assert not torch.allclose(type_logits["with"][0], type_logits["with"][1])
    assert torch.allclose(type_logits["without"][0], type_logits["without"][1])


def test_type_feedback_adds_the_type_to_the_node_embedding():
    torch.manual_seed(0)
    decoder = _decoder_that_feeds_node_types()
    decoder.train()
    latent = torch.randn(1, decoder.latent_dim)
    edge_inputs = {}
    for second_type in (0, 2):
        recorded = []
        hook = decoder.edge_scorer.register_forward_hook(lambda module, inputs, output: recorded.append(inputs[0]))
        decoder(latent, **_teacher_arguments(decoder, [1, second_type]))
        hook.remove()
        edge_inputs[second_type] = recorded[0].detach()  # the edge decision of node 1: [node 0, node 1, distance]
    difference = edge_inputs[2][0, 8:16] - edge_inputs[0][0, 8:16]
    expected = decoder.emitted_type_embedding.weight[2] - decoder.emitted_type_embedding.weight[0]
    assert difference.tolist() == pytest.approx(expected.tolist(), abs=1e-5)
    assert edge_inputs[2][0, :8].tolist() == pytest.approx(edge_inputs[0][0, :8].tolist(), abs=1e-6)  # node 0


def test_decoder_with_type_feedback_decodes_without_a_teacher():
    torch.manual_seed(0)
    decoder = _decoder_that_feeds_node_types()
    decoder.eval()
    with torch.no_grad():
        decoder.stop_head.weight.zero_()
        decoder.stop_head.bias.fill_(-20.0)  # never stops by itself
    latent = torch.randn(1, decoder.latent_dim)
    first = decoder(latent, sample=False, max_nodes=7)[0]
    second = decoder(latent, sample=False, max_nodes=7)[0]
    assert first["node_types"].numel() == 7
    assert first["node_types"].tolist() == second["node_types"].tolist()
    assert first["edge_index"].tolist() == second["edge_index"].tolist()
    with torch.no_grad():
        decoder.type_head.weight.zero_()
        decoder.type_head.bias.zero_()  # every type is equally probable
    sampled_type_sequences = {
        tuple(decoder(latent, sample=True, max_nodes=7)[0]["node_types"].tolist()) for _ in range(20)
    }
    assert len(sampled_type_sequences) > 1
    assert decoder(latent, sample=False, max_nodes=7)[0]["node_types"].tolist() == [0] * 7


def test_type_feedback_trains_the_type_embedding():
    torch.manual_seed(0)
    decoder = _decoder_that_feeds_node_types()
    decoder.train()
    _, decoder_aux = decoder(torch.randn(1, decoder.latent_dim), **_teacher_arguments(decoder, [0, 1, 2]))
    (decoder_aux["node_type_loss"] + decoder_aux["edge_loss"]).backward()
    gradient = decoder.emitted_type_embedding.weight.grad
    # "no node yet" and the types of nodes 0 and 1 were read by the node GRU before a later type decision
    assert gradient[3].abs().sum().item() > 0
    assert gradient[0].abs().sum().item() > 0
    assert gradient[1].abs().sum().item() > 0


def _chain_edges(node_count):
    return torch.tensor([list(range(node_count - 1)), list(range(1, node_count))], dtype=torch.long)


def test_node_depths_are_the_longest_paths_into_the_nodes():
    edge_index = torch.tensor([[0, 1, 2, 0, 3], [2, 2, 3, 3, 4]])
    assert node_depths(edge_index, 6).tolist() == [0, 0, 1, 2, 3, 0]
    assert node_depths(torch.empty((2, 0), dtype=torch.long), 3).tolist() == [0, 0, 0]
    assert node_depths(_chain_edges(5), 5).tolist() == [0, 1, 2, 3, 4]  # the longest path visits every node
    with pytest.raises(ValueError, match="without cycles"):
        node_depths(torch.tensor([[0, 1], [1, 0]]), 2)
    with pytest.raises(ValueError, match="without cycles"):
        node_depths(torch.tensor([[1], [1]]), 2)  # a self-loop


# Node 0 feeds a diamond (0 -> 1 -> 3, 0 -> 2 -> 3); node 4 waits for node 3 (depth 2) and node 0 (depth 0);
# node 5 has no edge. Nodes 4 and 5 have no successors and feed the ending node.
DIAMOND_EDGES = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (0, 4)]
NODES_UPSTREAM_OF = {0: {0}, 1: {0, 1}, 2: {0, 2}, 3: {0, 1, 2, 3}, 4: {0, 1, 2, 3, 4}, 5: {5}}


def _gru_cell_written_out(cell, input_vector, hidden_vector):
    """torch.nn.GRUCell from its weight tensors; its gates are stored in the order reset, update, new."""
    size = cell.hidden_size
    from_input = cell.weight_ih @ input_vector + cell.bias_ih
    from_hidden = cell.weight_hh @ hidden_vector + cell.bias_hh
    reset = torch.sigmoid(from_input[:size] + from_hidden[:size])
    update = torch.sigmoid(from_input[size : 2 * size] + from_hidden[size : 2 * size])
    new = torch.tanh(from_input[2 * size :] + reset * from_hidden[2 * size :])
    return (1 - update) * new + update * hidden_vector


def _gated_message_written_out(encoding, state):
    """g(h_u) * m(h_u) of D-VAE Eq. (4): g a linear layer and a sigmoid, m a linear map."""
    return torch.sigmoid(encoding.gate.weight @ state + encoding.gate.bias) * (encoding.message.weight @ state)


def _d_vae_one_node_at_a_time(encoding, node_features, edges):
    """D-VAE Eqs. (2) to (5) node by node in Kahn's order, then the ending node fed by the nodes without
    successors; returns the node states and the graph state."""
    node_count = node_features.size(0)
    predecessors = {node: [source for source, target in edges if target == node] for node in range(node_count)}
    successors = {node: [target for source, target in edges if source == node] for node in range(node_count)}
    predecessors_to_wait_for = {node: len(predecessors[node]) for node in range(node_count)}
    queue = [node for node in range(node_count) if not predecessors[node]]
    states = {}
    while queue:
        node = queue.pop(0)
        incoming = torch.zeros(encoding.hidden_dim, dtype=node_features.dtype)  # A of an empty set is zero
        for source in predecessors[node]:
            incoming = incoming + _gated_message_written_out(encoding, states[source])
        states[node] = _gru_cell_written_out(encoding.update, node_features[node], incoming)
        for target in successors[node]:
            predecessors_to_wait_for[target] -= 1
            if predecessors_to_wait_for[target] == 0:
                queue.append(target)
    assert len(states) == node_count
    into_ending_node = torch.zeros(encoding.hidden_dim, dtype=node_features.dtype)
    for node in range(node_count):
        if not successors[node]:
            into_ending_node = into_ending_node + _gated_message_written_out(encoding, states[node])
    graph_state = _gru_cell_written_out(encoding.update, encoding.ending_node_features, into_ending_node)
    return torch.stack([states[node] for node in range(node_count)]), graph_state


# A chain has a single node without successors, to which section 3.1 of D-VAE adds no ending node; this
# encoding adds one all the same.
SINGLE_SINK_CHAIN_EDGES = [(0, 1), (1, 2), (2, 3)]


@pytest.mark.parametrize(
    "edges, node_count", [(DIAMOND_EDGES, 6), (SINGLE_SINK_CHAIN_EDGES, 4)], ids=["diamond", "chain_with_one_sink"]
)
def test_asynchronous_encoding_equals_d_vae_computed_one_node_at_a_time(edges, node_count):
    torch.manual_seed(5)
    encoding = AsynchronousDAGEncoding(input_dim=3, hidden_dim=6).double()
    # a parameter, so that the optimizer trains it and .double() and .to() convert it with the other weights
    assert isinstance(encoding.ending_node_features, torch.nn.Parameter)
    assert any(parameter is encoding.ending_node_features for parameter in encoding.parameters())
    edge_index = torch.tensor(edges).t()
    with torch.no_grad():
        encoding.ending_node_features.normal_()  # not zero, so that a wrong use of it shows
        node_features = torch.randn(node_count, 3, dtype=torch.float64)
        expected_node_states, expected_graph_state = _d_vae_one_node_at_a_time(encoding, node_features, edges)
        node_states = encoding.node_states(node_features, edge_index)
        graph_state = encoding(node_features, edge_index, torch.zeros(node_count, dtype=torch.long), 1)
    assert torch.allclose(node_states, expected_node_states, atol=1e-12)
    assert graph_state.shape == (1, 6)
    assert torch.allclose(graph_state[0], expected_graph_state, atol=1e-12)


def test_a_node_state_reads_only_its_own_node_and_the_nodes_upstream_of_it():
    torch.manual_seed(0)
    encoding = AsynchronousDAGEncoding(input_dim=4, hidden_dim=8).double()
    edge_index = torch.tensor(DIAMOND_EDGES).t()
    node_features = torch.randn(6, 4, dtype=torch.float64)
    with torch.no_grad():
        node_states = encoding.node_states(node_features, edge_index)
        for changed_node in range(6):
            changed_features = node_features.clone()
            changed_features[changed_node] += 1.0
            changed_states = encoding.node_states(changed_features, edge_index)
            for node in range(6):
                state_moved = not torch.allclose(node_states[node], changed_states[node], rtol=0.0, atol=1e-12)
                assert state_moved == (changed_node in NODES_UPSTREAM_OF[node]), (changed_node, node)


def test_a_change_one_or_two_hops_from_the_ending_node_reaches_the_graph_state_and_shrinks_with_distance():
    node_count = 6
    batch = torch.zeros(node_count, dtype=torch.long)
    change_by_seed_and_hops = []
    for seed in range(20):
        torch.manual_seed(seed)
        encoding = AsynchronousDAGEncoding(input_dim=4, hidden_dim=8).double()
        node_features = torch.randn(node_count, 4, dtype=torch.float64)
        with torch.no_grad():
            graph_state = encoding(node_features, _chain_edges(node_count), batch, 1)
            change_by_hops = []
            for hops in range(1, node_count + 1):  # the last node of the chain is one hop from the ending node
                changed_features = node_features.clone()
                changed_features[node_count - hops] += 1.0
                changed_state = encoding(changed_features, _chain_edges(node_count), batch, 1)
                change_by_hops.append(float((changed_state - graph_state).norm()))
        change_by_seed_and_hops.append(change_by_hops)
    change_by_seed_and_hops = np.array(change_by_seed_and_hops)
    # measured over these 20 seeds: at least 3.2e-2 at one hop and 3.9e-3 at two hops
    assert (change_by_seed_and_hops[:, 0] > 1e-2).all() and (change_by_seed_and_hops[:, 1] > 1e-3).all()
    # One encoder can have a hop where the change grows (4 of the seeds 0 to 199 have one); the median over
    # these 20 encoders shrinks at every hop, by a factor between 0.12 and 0.21.
    median_change_by_hops = np.median(change_by_seed_and_hops, axis=0)
    assert all(
        nearer > farther for nearer, farther in zip(median_change_by_hops, median_change_by_hops[1:])
    ), median_change_by_hops


def test_asynchronous_encoding_does_not_depend_on_how_the_nodes_are_numbered():
    torch.manual_seed(1)
    encoding = AsynchronousDAGEncoding(input_dim=3, hidden_dim=6)
    edge_index = torch.tensor([[0, 1, 2, 0, 3], [2, 2, 3, 3, 4]])
    node_features = torch.randn(5, 3)
    batch = torch.zeros(5, dtype=torch.long)
    new_position = torch.tensor([3, 0, 4, 1, 2])  # node i moves to position new_position[i]
    renumbered_features = torch.empty_like(node_features)
    renumbered_features[new_position] = node_features
    graph_state = encoding(node_features, edge_index, batch, 1)
    renumbered_state = encoding(renumbered_features, new_position[edge_index], batch, 1)
    assert torch.allclose(graph_state, renumbered_state, atol=1e-6)


def test_asynchronous_encoding_of_a_batch_equals_the_graphs_one_by_one():
    torch.manual_seed(2)
    encoding = AsynchronousDAGEncoding(input_dim=3, hidden_dim=6)
    first_edges = torch.tensor([[0, 1], [2, 2]])  # two nodes feed a third
    second_edges = torch.tensor([[0, 0], [1, 2]])  # one node feeds two nodes without successors
    first_features, second_features = torch.randn(3, 3), torch.randn(4, 3)  # the second graph has a lone node
    one_by_one = torch.cat(
        [
            encoding(first_features, first_edges, torch.zeros(3, dtype=torch.long), 1),
            encoding(second_features, second_edges, torch.zeros(4, dtype=torch.long), 1),
        ]
    )
    together = encoding(
        torch.cat([first_features, second_features]),
        torch.cat([first_edges, second_edges + 3], dim=1),
        torch.tensor([0, 0, 0, 1, 1, 1, 1]),
        3,
    )
    assert torch.allclose(together[:2], one_by_one, atol=1e-6)
    # the third graph has no node: its state is the ending node's state without any message
    without_nodes = encoding(
        torch.empty(0, 3), torch.empty((2, 0), dtype=torch.long), torch.empty(0, dtype=torch.long), 1
    )
    assert torch.allclose(together[2:], without_nodes, atol=1e-6)


def _graph_encoder(message_passing):
    vocab = SharedAttributeVocab([], embedding_dim=4)
    attribute_encoder = NodeAttributeDeepSetEncoder(vocab, encoder_hdim=6, aggregator_hdim=6, out_dim=5)
    return GraphEncoder(3, attribute_encoder, latent_dim=4, hidden_dims=[7, 7], message_passing=message_passing)


def _two_chains_that_differ_in_the_types_of_some_nodes(node_count, differing_nodes):
    """Two chains of ``node_count`` nodes as one batch; the types of the nodes ``differing_nodes`` of the
    second chain differ."""
    node_types = torch.zeros(2 * node_count, dtype=torch.long)
    for node in differing_nodes:
        node_types[node_count + node] = 1
    edges = _chain_edges(node_count)
    edge_index = torch.cat([edges, edges + node_count], dim=1)
    batch = torch.arange(2).repeat_interleave(node_count)
    node_attributes = [{} for _ in range(2 * node_count)]
    return node_types, edge_index, node_attributes, batch


@pytest.mark.parametrize("message_passing", search_space_compression.MESSAGE_PASSING_SCHEMES)
def test_graph_encoder_gives_one_latent_per_graph(message_passing):
    torch.manual_seed(3)
    encoder = _graph_encoder(message_passing)
    # The chains differ in their first node and in their last node, which is next to the ending node of the
    # asynchronous scheme. With the last node alone, the attention scheme gave the two chains equal latents
    # at 2 of the seeds 0 to 199.
    graphs = _two_chains_that_differ_in_the_types_of_some_nodes(6, differing_nodes=(0, 5))
    latent_mean, latent_log_variance = encoder(*graphs, num_graphs=2)
    assert latent_mean.shape == (2, 4) and latent_log_variance.shape == (2, 4)
    # over the seeds 0 to 19 the largest difference was at least 6e-3 for either scheme (3.2e-2 with
    # attention, 6.6e-3 asynchronous), and over the seeds 0 to 199 at least 1.4e-3
    assert float((latent_mean[0] - latent_mean[1]).detach().abs().max()) > 1e-3
    latent_mean.sum().backward()
    layers_of_the_scheme = encoder.asynchronous_encoding if message_passing == "asynchronous" else encoder.convs
    parameters = list(layers_of_the_scheme.parameters())
    assert parameters
    assert all(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0 for parameter in parameters)


def test_graph_encoder_refuses_an_unknown_message_passing_scheme():
    with pytest.raises(ValueError, match="message_passing"):
        _graph_encoder("synchronous")


def test_asynchronous_graph_encoder_takes_the_inputs_that_the_attention_encoder_takes():
    torch.manual_seed(6)
    encoder = _graph_encoder("asynchronous")
    node_types = torch.tensor([0, 1, 2, 1])
    node_attributes = [{} for _ in range(4)]
    with torch.no_grad():
        with_batch, _ = encoder(node_types, _chain_edges(4), node_attributes, torch.zeros(4, dtype=torch.long))
        without_batch, _ = encoder(node_types, _chain_edges(4), node_attributes, None)  # one graph
        assert torch.allclose(with_batch, without_batch)
        no_edges, _ = encoder(node_types, torch.empty((2, 0), dtype=torch.long), node_attributes, None)
        no_edges_in_one_dimension, _ = encoder(node_types, torch.empty(0, dtype=torch.long), node_attributes, None)
        assert torch.allclose(no_edges, no_edges_in_one_dimension)
        assert not torch.allclose(no_edges, with_batch)


def test_asynchronous_graph_encoder_refuses_cycles_and_fewer_graphs_than_the_batch_holds():
    encoder = _graph_encoder("asynchronous")
    node_types = torch.zeros(3, dtype=torch.long)
    node_attributes = [{} for _ in range(3)]
    one_graph = torch.zeros(3, dtype=torch.long)
    for cyclic_edges in ([[1], [1]], [[1, 2], [2, 1]]):  # a self-loop, and a cycle through two nodes
        with pytest.raises(ValueError, match="acyclic"):
            encoder(node_types, torch.tensor(cyclic_edges), node_attributes, one_graph)
    with pytest.raises(ValueError, match="num_graphs"):
        encoder(node_types, torch.empty((2, 0), dtype=torch.long), node_attributes, torch.tensor([0, 1, 1]), 1)


@pytest.mark.parametrize(
    "edges",
    [
        torch.tensor([[0, 1], [1, 2], [2, 3]]),  # one row per edge
        torch.tensor([[0, 1, 2], [1, 2, 3], [0, 0, 0]]),  # a third row
        torch.tensor([0, 1, 1, 2, 2, 3]),  # one dimension
    ],
    ids=["one_row_per_edge", "three_rows", "flat"],
)
def test_asynchronous_graph_encoder_refuses_an_edge_index_that_is_not_two_rows(edges):
    # the attention layers raise on these layouts too; the asynchronous scheme would otherwise read edges
    # that the graph does not have
    encoder = _graph_encoder("asynchronous")
    with pytest.raises(ValueError, match="shape"):
        encoder(torch.tensor([0, 1, 2, 1]), edges, [{} for _ in range(4)], None)


def test_asynchronous_graph_encoder_has_as_many_units_as_the_last_entry_of_hidden_dims():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    attribute_encoder = NodeAttributeDeepSetEncoder(vocab, encoder_hdim=6, aggregator_hdim=6, out_dim=5)
    encoder = GraphEncoder(3, attribute_encoder, latent_dim=4, hidden_dims=[9, 7], message_passing="asynchronous")
    assert encoder.asynchronous_encoding.hidden_dim == 7
    assert encoder.lin_mu.in_features == 7 and encoder.lin_logvar.in_features == 7


def test_asynchronous_graph_encoder_gives_a_graph_without_nodes_the_state_of_the_ending_node_alone():
    torch.manual_seed(0)
    encoder = _graph_encoder("asynchronous")
    with torch.no_grad():
        encoder.asynchronous_encoding.ending_node_features.normal_()
        # num_graphs counts one graph more than the batch holds nodes of
        latent_mean, _ = encoder(
            torch.tensor([0, 1, 2]), _chain_edges(3), [{} for _ in range(3)], torch.zeros(3, dtype=torch.long), 2
        )
        encoding = encoder.asynchronous_encoding
        state_of_the_ending_node_alone = encoding.update(
            encoding.ending_node_features.unsqueeze(0), torch.zeros(1, encoding.hidden_dim)
        )
        assert torch.allclose(latent_mean[1:], encoder.lin_mu(state_of_the_ending_node_alone), atol=1e-6)
        assert not torch.allclose(latent_mean[1:], encoder.lin_mu(torch.zeros(1, encoding.hidden_dim)), atol=1e-3)


def test_graph_encoder_reads_graphs_with_attention_unless_told_otherwise():
    vocab = SharedAttributeVocab([], embedding_dim=4)
    attribute_encoder = NodeAttributeDeepSetEncoder(vocab, encoder_hdim=6, aggregator_hdim=6, out_dim=5)
    encoder = GraphEncoder(3, attribute_encoder, latent_dim=4, hidden_dims=[7])
    assert encoder.message_passing == "attention" and len(encoder.convs) == 1


def test_the_mean_over_nodes_shrinks_a_difference_in_one_node_as_the_graphs_grow():
    """With attention layers and a mean over nodes, two graphs that differ in one node move together as
    the graphs grow: the node and the few nodes that read it are averaged with ever more equal nodes."""
    torch.manual_seed(4)
    attention_encoder = _graph_encoder("attention")
    with torch.no_grad():
        distances = []
        for node_count in (4, 40):
            graphs = _two_chains_that_differ_in_the_types_of_some_nodes(node_count, differing_nodes=(0,))
            latent_mean, _ = attention_encoder(*graphs, num_graphs=2)
            distances.append(float((latent_mean[0] - latent_mean[1]).norm()))
    assert distances[1] < 0.2 * distances[0]


def test_online_trainer_deduplicates_graphs():
    model = MinimalGuide()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OnlineTrainer(model, optimizer, metric_keys=[AreaUnderTaskMetrics])

    base_attrs = [
        {"alpha": torch.tensor([1.0])},
        {"beta": torch.tensor([-0.5, 0.25])},
    ]
    edge_index = torch.tensor([[0], [1]], dtype=torch.long)
    graph = Data(node_types=torch.tensor([0, 1], dtype=torch.long), edge_index=edge_index, node_attributes=base_attrs)

    trainer.add_data([graph], [{AreaUnderTaskMetrics: 0.1}])
    trainer.add_data([graph.clone()], [{AreaUnderTaskMetrics: 0.2}])
    assert len(trainer.dataset) == 1

    variant_attrs = [
        {"alpha": torch.tensor([1.0])},
        {"beta": torch.tensor([-0.25, 0.5])},
    ]
    variant_graph = Data(
        node_types=torch.tensor([0, 1], dtype=torch.long),
        edge_index=edge_index,
        node_attributes=variant_attrs,
    )
    trainer.add_data([variant_graph], [{AreaUnderTaskMetrics: 0.3}])
    assert len(trainer.dataset) == 2

    invalid_graph = Data(
        node_types=torch.tensor([0, 1], dtype=torch.long),
        edge_index=torch.tensor([[1], [0]], dtype=torch.long),
        node_attributes=base_attrs,
    )
    trainer.add_data([invalid_graph], [{AreaUnderTaskMetrics: 0.0}], invalid_flags=[True])
    assert len(trainer.invalid_dataset) == 1

    trainer.add_data([invalid_graph.clone()], [{AreaUnderTaskMetrics: 0.0}], invalid_flags=[True])
    assert len(trainer.invalid_dataset) == 1


def _make_linear_graph(value: float) -> Data:
    node_attrs = [{"alpha": torch.tensor([value])}]
    edge_index = torch.zeros((2, 0), dtype=torch.long)
    return Data(node_types=torch.tensor([0], dtype=torch.long), edge_index=edge_index, node_attributes=node_attrs)


def test_online_trainer_sampling_respects_max_and_ratio():
    model = MinimalGuide()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OnlineTrainer(model, optimizer, metric_keys=[AreaUnderTaskMetrics])
    trainer.configure_dataset_sampling(max_samples=4, valid_ratio=0.5, seed_generations=0)

    valid_graphs = [_make_linear_graph(float(idx)) for idx in range(6)]
    trainer.add_data(valid_graphs, [{AreaUnderTaskMetrics: float(idx)} for idx in range(6)])

    invalid_graphs = [_make_linear_graph(float(idx) + 100.0) for idx in range(6)]
    trainer.add_data(
        invalid_graphs,
        [{AreaUnderTaskMetrics: float(idx)} for idx in range(6)],
        invalid_flags=[True] * len(invalid_graphs),
    )

    sampled = trainer._build_training_samples(generation=5)
    assert len(sampled) == 4
    valid_count = sum(1 for sample in sampled if not getattr(sample, "_trainer_invalid", False))
    invalid_count = sum(1 for sample in sampled if getattr(sample, "_trainer_invalid", False))
    assert valid_count == 2
    assert invalid_count == 2


def test_online_trainer_seed_lock_keeps_seed_graphs_temporarily():
    model = MinimalGuide()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = OnlineTrainer(model, optimizer, metric_keys=[AreaUnderTaskMetrics])
    trainer.configure_dataset_sampling(max_samples=1, valid_ratio=1.0, seed_generations=2)

    seed_graphs = [_make_linear_graph(float(idx)) for idx in range(2)]
    trainer.add_data(seed_graphs, [{AreaUnderTaskMetrics: 0.0} for _ in seed_graphs], mark_seed=True)

    extra_graphs = [_make_linear_graph(float(idx) + 10.0) for idx in range(3)]
    trainer.add_data(extra_graphs, [{AreaUnderTaskMetrics: 1.0} for _ in extra_graphs])

    with_seed_lock = trainer._build_training_samples(generation=0)
    seed_samples = [sample for sample in with_seed_lock if getattr(sample, "_trainer_seed", False)]
    assert len(seed_samples) == len(seed_graphs)

    without_seed_lock = trainer._build_training_samples(generation=2)
    assert len(without_seed_lock) == 1


THREE_METRICS = [MSELoss, AreaUnderTaskMetrics, TimeCost]


def _trainer_of_three_metrics():
    model = MinimalGuide()
    return OnlineTrainer(model, torch.optim.Adam(model.parameters(), lr=1e-3), metric_keys=THREE_METRICS)


def _fitness_of(value: float):
    return {MSELoss: value, AreaUnderTaskMetrics: 2.0 * value, TimeCost: value + 1.0}


def test_online_trainer_adds_graphs_without_a_fitness_target_as_exact_copies():
    trainer = _trainer_of_three_metrics()
    scored_graph = _make_linear_graph(1.0)
    trainer.add_data([scored_graph], [_fitness_of(0.5)])
    trainer.add_unscored_graphs([scored_graph, scored_graph])
    # add_data drops a graph whose signature the trainer holds; a graph without a target enters all the same
    assert len(trainer.dataset) == 3
    scored_item, *copies = trainer.dataset
    assert float(scored_item.fitness_mask) == 1.0
    assert copies[0] is not copies[1]
    for copy_item in copies:
        assert torch.equal(copy_item.node_types, scored_item.node_types)
        assert torch.equal(copy_item.edge_index, scored_item.edge_index)
        assert repr(copy_item.node_attributes) == repr(scored_item.node_attributes)
        assert copy_item._trainer_signature == scored_item._trainer_signature
        assert float(copy_item.fitness_mask) == 0.0
        assert torch.equal(copy_item.y, torch.zeros(len(THREE_METRICS)))
        assert not copy_item._trainer_seed and not copy_item._trainer_invalid
    # the copies add no signature of their own: add_data still drops the scored graph and takes a graph that
    # entered without a target before
    trainer.add_data([scored_graph.clone()], [_fitness_of(0.75)])
    assert len(trainer.dataset) == 3
    other_graph = _make_linear_graph(2.0)
    trainer.add_unscored_graphs([other_graph])
    trainer.add_data([other_graph], [_fitness_of(0.25)])
    assert [float(item.fitness_mask) for item in trainer.dataset] == [1.0, 0.0, 0.0, 0.0, 1.0]


def _fitness_loss_before_graphs_without_a_target(trainer, target_y, fitness_pred, metric_log_scales):
    """The fitness loss of OnlineTrainer.train before graphs without a fitness target existed, written out."""
    target = target_y.view(-1, trainer.num_metrics)
    best = trainer.task_metric_best_values
    squared_error = (canonical_log_distance(fitness_pred, best) - canonical_log_distance(target, best)).pow(2)
    weights = trainer.task_metric_guidance_weights.unsqueeze(0).expand_as(squared_error)
    weighted_error = (squared_error * torch.exp(-metric_log_scales) + metric_log_scales) * weights
    return weighted_error.sum() / weights.sum().clamp_min(1.0), torch.nan_to_num(squared_error * weights, nan=0.0)


def _predictions(graph_count):
    generator = torch.Generator().manual_seed(graph_count)
    fitness_pred = torch.randn(graph_count, len(THREE_METRICS), generator=generator).requires_grad_()
    metric_log_scales = (0.1 * torch.randn(graph_count, len(THREE_METRICS), generator=generator)).requires_grad_()
    return fitness_pred, metric_log_scales


def test_the_fitness_loss_of_a_batch_leaves_out_its_graphs_without_a_fitness_target():
    trainer = _trainer_of_three_metrics()
    trainer.add_data(
        [_make_linear_graph(float(index)) for index in range(3)], [_fitness_of(0.5), _fitness_of(1.5), _fitness_of(3.0)]
    )
    trainer.add_unscored_graphs([_make_linear_graph(10.0), _make_linear_graph(0.0)])
    scored_items, unscored_items = trainer.dataset[:3], trainer.dataset[3:]

    # graphs that all have a target: the loss as before, to the last bit
    batch = Batch.from_data_list(scored_items)
    fitness_pred, metric_log_scales = _predictions(3)
    loss, weighted_errors, weights, graphs_in_the_loss = trainer._fitness_loss(
        batch, batch.y, fitness_pred, metric_log_scales
    )
    expected_loss, expected_weighted_errors = _fitness_loss_before_graphs_without_a_target(
        trainer, batch.y, fitness_pred, metric_log_scales
    )
    assert torch.equal(loss, expected_loss) and torch.equal(weighted_errors, expected_weighted_errors)
    assert graphs_in_the_loss == 3 and weights.shape == (3, len(THREE_METRICS))

    # graphs without a target only: a loss of 0, no term of the per-metric sums and no gradient
    batch = Batch.from_data_list(unscored_items)
    fitness_pred, metric_log_scales = _predictions(2)
    loss, weighted_errors, weights, graphs_in_the_loss = trainer._fitness_loss(
        batch, batch.y, fitness_pred, metric_log_scales
    )
    assert torch.equal(loss.detach(), torch.tensor(0.0)) and graphs_in_the_loss == 0
    assert weighted_errors.shape == weights.shape == (0, len(THREE_METRICS))
    loss.backward()
    assert torch.equal(fitness_pred.grad, torch.zeros_like(fitness_pred))
    assert torch.equal(metric_log_scales.grad, torch.zeros_like(metric_log_scales))

    # a mixed batch: the loss of its graphs with a target, its denominator and per-metric sums theirs alone
    mixed_items = [scored_items[0], unscored_items[0], scored_items[1], unscored_items[1], scored_items[2]]
    batch = Batch.from_data_list(mixed_items)
    fitness_pred, metric_log_scales = _predictions(5)
    loss, weighted_errors, weights, graphs_in_the_loss = trainer._fitness_loss(
        batch, batch.y, fitness_pred, metric_log_scales
    )
    scored_rows = [0, 2, 4]
    expected_loss, expected_weighted_errors = _fitness_loss_before_graphs_without_a_target(
        trainer,
        Batch.from_data_list(scored_items).y,
        fitness_pred[scored_rows],
        metric_log_scales[scored_rows],
    )
    assert torch.equal(loss, expected_loss) and torch.equal(weighted_errors, expected_weighted_errors)
    assert graphs_in_the_loss == 3 and torch.equal(weights.sum(dim=0), torch.full((len(THREE_METRICS),), 3.0))
    loss.backward()
    assert torch.equal(fitness_pred.grad[[1, 3]], torch.zeros(2, len(THREE_METRICS)))
    assert bool((fitness_pred.grad[scored_rows] != 0).all())


def test_a_batch_of_graphs_without_a_fitness_mask_takes_the_fitness_loss_as_before():
    trainer = _trainer_of_three_metrics()
    graphs = [_make_linear_graph(float(index)) for index in range(3)]
    for graph, value in zip(graphs, (0.5, 1.5, 3.0)):
        graph.y = torch.tensor([float(_fitness_of(value)[metric]) for metric in trainer.sorted_metrics])
    batch = Batch.from_data_list(graphs)
    assert not hasattr(batch, "fitness_mask")
    fitness_pred, metric_log_scales = _predictions(3)
    loss, weighted_errors, _, graphs_in_the_loss = trainer._fitness_loss(
        batch, batch.y, fitness_pred, metric_log_scales
    )
    expected_loss, expected_weighted_errors = _fitness_loss_before_graphs_without_a_target(
        trainer, batch.y, fitness_pred, metric_log_scales
    )
    assert torch.equal(loss, expected_loss) and torch.equal(weighted_errors, expected_weighted_errors)
    assert graphs_in_the_loss == 3


def test_node_attribute_encoder_accepts_tensor_values():
    shared_vocab = SharedAttributeVocab([], embedding_dim=6)
    attr_encoder = NodeAttributeDeepSetEncoder(shared_vocab, encoder_hdim=4, aggregator_hdim=4, out_dim=3)

    tensor_value = torch.arange(6.0).reshape(3, 2)

    flattened = attr_encoder.get_value_tensor(tensor_value.clone())
    assert flattened.shape[0] == attr_encoder.max_value_dim
    assert torch.allclose(flattened[: tensor_value.numel()], tensor_value.reshape(-1))

    encoded = attr_encoder({"tensor": tensor_value})
    assert encoded.shape == (attr_encoder.out_dim,)
