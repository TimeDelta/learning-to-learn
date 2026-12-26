"""Verifier's own helpers (independent of the auditor's common.py / harness.py).

Nothing here writes inside the repository: bytecode writing is disabled by the caller (python -B), the
decoder's debug snapshot writer is replaced by a no-op and all outputs go to this scratch directory.
"""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import json
import logging
import math
import os
import random
import sys
import time
import types
import warnings
from collections import Counter

REPO = "/home/user/learning-to-learn"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as TF  # noqa: E402

torch.set_num_threads(1)
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

import neat  # noqa: E402

import genes  # noqa: E402
import search_space_compression as ssc  # noqa: E402
import update_rule_vae_bridge as bridge  # noqa: E402
from update_rule_graph import (  # noqa: E402
    INPUT_NAMES,
    OUTPUT_NAMES,
    UpdateRuleGenome,
    build_seed_genomes,
    describe_update_rule,
    rule_complexity,
)

_spec = importlib.util.spec_from_file_location("elg_verify", os.path.join(REPO, "scripts", "evaluate_latent_guidance.py"))
elg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(elg)
logging.disable(logging.CRITICAL)

# never write debug snapshots into the repository
ssc.GraphDecoder._emit_pin_debug_snapshot = lambda self, node_attributes: None

SSC_SOURCE_PATH = os.path.join(REPO, "search_space_compression.py")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def neat_cfg():
    return neat.Config(
        UpdateRuleGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        os.path.join(REPO, "neat-config-update-rules"),
    )


# --------------------------------------------------------------------------------------------------
# In-memory variants of search_space_compression.py (the file on disk is only read)
# --------------------------------------------------------------------------------------------------
P1_INIT_OLD = "        self.attr_val_head = nn.Linear(hidden_dim, 1)  # extract value per attr dimension\n"
P1_INIT_NEW = (
    P1_INIT_OLD
    + "        self.attr_value_name_proj = nn.Linear(self.shared_attr_vocab.embedding.embedding_dim, hidden_dim)\n"
)
P1_USE_OLD = "value_hidden = embedding.unsqueeze(0).unsqueeze(1)"
P1_USE_NEW = (
    "value_hidden = (embedding + self.attr_value_name_proj("
    "self.shared_attr_vocab.embedding.weight[name_index])).view(1, 1, -1)"
)
P2_OLD = (
    "        row, col = edge_index\n"
    "        deg = degree(col, x.size(0), dtype=x.dtype)\n"
    "        out = self.propagate(\n"
    "            edge_index, x=x, norm=deg.pow(0.5)[col] * deg.pow(0.5)[row]\n"
    "        )  # each node collects from neighbors\n"
    "        return out + self.bias\n"
)
P2_NEW = (
    "        row, col = edge_index\n"
    "        deg = degree(col, x.size(0), dtype=x.dtype)\n"
    "        d = deg.clamp(min=1).pow(-0.5)\n"
    "        return F.relu(x + self.propagate(edge_index, x=x, norm=d[col] * d[row]) + self.bias)\n"
)
# finding 3: lines (1-indexed, inclusive) of GraphDecoder.forward that sit outside "for l in range(latent.size(0))"
P3_FIRST_LINE, P3_LAST_LINE = 1736, 2174
P3_AUDITOR_LAST_LINE = 2144

_variant_cache = {}


def ssc_variant(*patches: str, p3_last_line: int = P3_LAST_LINE):
    """Return a module object compiled from the repository source with the named in-memory patches.

    patches: "p1" (attribute-name-conditioned value RNN, as proposed in finding 1),
             "p2" (GraphDeconvNet with self term and deg^-0.5, as proposed in finding 2),
             "p3" (padding / GDN / attribute decoding / append moved into the per-graph loop, finding 3).
    """
    key = (tuple(sorted(patches)), p3_last_line)
    if not patches:
        return ssc
    if key in _variant_cache:
        return _variant_cache[key]
    with open(SSC_SOURCE_PATH) as handle:
        lines = handle.read().split("\n")
    if "p3" in patches:
        assert lines[1500].strip().startswith("for l in range(latent.size(0))"), lines[1500]
        assert lines[P3_FIRST_LINE - 1].startswith("            while len(node_embeddings) < minimum_required_nodes:")
        assert lines[2174].startswith("            decoder_aux = {}"), lines[2174]
        for index in range(P3_FIRST_LINE - 1, p3_last_line):
            if lines[index].strip():
                lines[index] = "        " + lines[index]
    source = "\n".join(lines)
    if "p1" in patches:
        assert source.count(P1_INIT_OLD) == 1 and source.count(P1_USE_OLD) == 1
        source = source.replace(P1_INIT_OLD, P1_INIT_NEW).replace(P1_USE_OLD, P1_USE_NEW)
    if "p2" in patches:
        assert source.count(P2_OLD) == 1
        source = source.replace(P2_OLD, P2_NEW)
    if "p4" in patches:
        # second half of finding 2's proposal: under teacher forcing give the GDN the teacher adjacency
        old = "edge_active = bool((p_edge > self.edge_threshold).item())\n"
        assert source.count(old) == 1
        start = source.index(old)
        indent = " " * (start - source.rfind("\n", 0, start) - 1)
        new = (
            old
            + indent + "if graph_adj_target is not None and i < graph_adj_target.size(0) and node_index < graph_adj_target.size(1):\n"
            + indent + "    edge_active = bool(graph_adj_target[i, node_index].item() > 0.5)\n"
        )
        source = source.replace(old, new)
    name = "ssc_variant_" + "_".join(key[0]) + f"_{p3_last_line}"
    module = types.ModuleType(name)
    module.__file__ = SSC_SOURCE_PATH + "#" + name
    sys.modules[name] = module
    exec(compile(source, f"<{name}>", "exec"), module.__dict__)
    module.GraphDecoder._emit_pin_debug_snapshot = lambda self, node_attributes: None
    logging.disable(logging.CRITICAL)
    _variant_cache[key] = module
    return module


_SWAPPED = (
    "FitnessPredictor",
    "GraphDecoder",
    "GraphEncoder",
    "NodeAttributeDeepSetEncoder",
    "OnlineTrainer",
    "SelfCompressingFitnessRegularizedDAGVAE",
    "SharedAttributeVocab",
)


def build_vae(module=None, latent: int = 16, learning_rate: float = 1e-3, gdn_layers: int | None = None):
    """scripts/evaluate_latent_guidance.build_vae, with the classes taken from ``module`` (default: the repo's)."""
    module = module or ssc
    saved = {name: getattr(elg, name) for name in _SWAPPED}
    try:
        for name in _SWAPPED:
            setattr(elg, name, getattr(module, name))
        if gdn_layers is not None:
            decoder_class = module.GraphDecoder

            def decoder_factory(*args, **kwargs):
                return decoder_class(*args, gdn_layers=gdn_layers, **kwargs)

            elg.GraphDecoder = decoder_factory
        model, trainer = elg.build_vae(latent, learning_rate)
    finally:
        for name, value in saved.items():
            setattr(elg, name, value)
    return model, trainer


# --------------------------------------------------------------------------------------------------
# Seed rules, their graphs and real scores
# --------------------------------------------------------------------------------------------------
SCORE_CACHE = os.path.join(HERE, "seed_scores_verify.json")


def seed_data(names=None):
    cfg = neat_cfg()
    seeds = build_seed_genomes(cfg.genome_config)
    if os.path.exists(SCORE_CACHE):
        with open(SCORE_CACHE) as handle:
            scores = json.load(handle)
    else:
        problems = elg.make_problems(8, random_seed=0)
        scores = {}
        for name, genome in seeds.items():
            score = elg.score_rule(genome, cfg.genome_config, problems, 30)
            scores[name] = {
                "valid": bool(score.valid),
                "final": float(score.final_validation_log_ratio),
                "area": float(score.training_area_log_ratio),
            }
        with open(SCORE_CACHE, "w") as handle:
            json.dump(scores, handle, indent=1)
    names = list(names or seeds)
    genomes = [seeds[name] for name in names]
    graphs = [bridge.genome_to_graph_data(genome) for genome in genomes]
    fitness = [
        {
            elg.FinalValidationLoss: math.exp(scores[name]["final"]),
            elg.TrainingLossArea: math.exp(scores[name]["area"]),
            elg.RuleComplexity: float(rule_complexity(seeds[name])),
        }
        for name in names
    ]
    return cfg, seeds, names, genomes, graphs, fitness


def short_type(index: int) -> str:
    index = int(index)
    if 0 <= index < len(genes.NODE_TYPE_OPTIONS):
        return genes.NODE_TYPE_OPTIONS[index].replace(bridge.NODE_TYPE_PREFIX, "")
    return f"?{index}"


def edge_set(edge_index) -> set:
    edge_index = torch.as_tensor(edge_index)
    if edge_index.numel() == 0:
        return set()
    return {tuple(pair) for pair in edge_index.t().tolist()}


def scalar(value) -> float:
    return bridge._scalar(value, float("nan"))


# --------------------------------------------------------------------------------------------------
# My own replica of the structural part of GraphDecoder.forward (stop, type and edge logits of a latent)
# --------------------------------------------------------------------------------------------------
@torch.no_grad()
def structural_pass(decoder, latent_row: torch.Tensor, node_count: int):
    """Logits the decoder assigns to every structural decision of a graph with ``node_count`` nodes.

    Stop/continue and edge probabilities do not depend on sampled or teacher values (the node GRU has no
    input, the edge GRU is fed the previous edge PROBABILITY), so one pass gives them for both modes.
    Returns stop_logits [node_count + 1], type_logits [node_count, T], edge_logits {(i, j): float}, raw [n, H].
    """
    hidden = TF.relu(decoder.node_hidden_state_init(latent_row)).unsqueeze(0)
    stop_logits, type_logits, raw, edge_logits = [], [], [], {}
    for node_index in range(node_count + 1):
        hidden = decoder.node_rnn(torch.zeros(1, 0), hidden)
        stop_logits.append(float(decoder.stop_head(hidden)))
        if node_index == node_count:
            break
        new_node = decoder.node_head(hidden).squeeze(0)
        raw.append(new_node)
        type_logits.append(decoder.type_head(new_node))
        hidden_edge = hidden
        edge_in = torch.zeros(1, 1)
        for source in range(node_index):
            hidden_edge = decoder.edge_rnn(edge_in, hidden_edge)
            logit = decoder.edge_head(hidden_edge).view(-1)
            edge_logits[(source, node_index)] = float(logit)
            edge_in = torch.sigmoid(logit).unsqueeze(0)
    return stop_logits, torch.stack(type_logits), edge_logits, torch.stack(raw)


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def structural_report(decoder, latent_row, graph):
    """Per-decision correctness of the structural decisions for one target graph and one latent."""
    node_count = int(graph.node_types.numel())
    minimum_nodes = int(decoder._min_required_nodes)
    stop_logits, type_logits, edge_logits, _ = structural_pass(decoder, latent_row, node_count)
    target_types = graph.node_types.tolist()
    predicted_types = type_logits.argmax(dim=1).tolist()
    true_edges = edge_set(graph.edge_index)
    stop_targets = [0.0] * node_count + [1.0]
    stop_right = [(logit > 0.0) == (target > 0.5) for logit, target in zip(stop_logits, stop_targets)]
    edge_right, true_edge_found = 0, 0
    log_probability_edges = 0.0
    for pair, logit in edge_logits.items():
        is_edge = pair in true_edges
        probability = sigmoid(logit)
        right = (logit > 0.0) == is_edge
        edge_right += int(right)
        true_edge_found += int(right and is_edge)
        log_probability_edges += math.log(max(probability if is_edge else 1.0 - probability, 1e-300))
    log_probability_count = 0.0
    for step in range(minimum_nodes, node_count + 1):
        probability_stop = sigmoid(stop_logits[step])
        log_probability_count += math.log(max(probability_stop if step == node_count else 1.0 - probability_stop, 1e-300))
    return {
        "nodes": node_count,
        "stop_right": sum(stop_right),
        "stop_total": node_count + 1,
        "true_stop_found": bool(stop_right[-1]),
        "stops_all_right_after_minimum": all(stop_right[minimum_nodes:]),
        "type_right": sum(int(p == t) for p, t in zip(predicted_types, target_types)),
        "predicted_types": predicted_types,
        "edge_right": edge_right,
        "edge_total": len(edge_logits),
        "true_edges": len(true_edges),
        "true_edges_found": true_edge_found,
        "p_count": math.exp(log_probability_count),
        "p_count_and_edges": math.exp(log_probability_count + log_probability_edges),
        "stop_bce_sum": sum(
            float(TF.binary_cross_entropy_with_logits(torch.tensor([l]), torch.tensor([t])))
            for l, t in zip(stop_logits, stop_targets)
        ),
        "edge_bce_sum": sum(
            float(TF.binary_cross_entropy_with_logits(torch.tensor([l]), torch.tensor([1.0 if pair in true_edges else 0.0])))
            for pair, l in edge_logits.items()
        ),
        "type_ce_sum": float(TF.cross_entropy(type_logits, graph.node_types, reduction="sum")),
    }


# --------------------------------------------------------------------------------------------------
# The decoder itself, one graph at a time
# --------------------------------------------------------------------------------------------------
@torch.no_grad()
def latent_mean(model, graph):
    model.eval()
    batch_vector = torch.zeros(graph.node_types.numel(), dtype=torch.long)
    mean, logvar = model.encode(graph.node_types, graph.edge_index, [graph.node_attributes], batch_vector, num_graphs=1)
    return mean * model.graph_latent_mask, logvar


def teacher_targets(module, model, graph):
    vocabulary = model.shared_attr_vocab
    attributes = [graph.node_attributes]
    return dict(
        teacher_attr_targets=module.build_teacher_attr_targets(attributes, None, vocabulary),
        teacher_attr_value_targets=module.build_teacher_attr_value_targets(
            attributes, None, vocabulary, max_value_dim=model.max_value_dim
        ),
        teacher_adj_targets=module.build_teacher_adj_targets(
            graph.edge_index, torch.zeros(graph.node_types.numel(), dtype=torch.long), [graph.node_types.numel()]
        ),
        teacher_node_types=[graph.node_types],
    )


class NameLogitTap:
    """Records the masked attribute-name logits of a decoder call, tagged with the node being decoded."""

    def __init__(self, decoder):
        self.decoder = decoder
        self.rows = []
        self.current_node = None

    def __enter__(self):
        decoder = self.decoder
        self._real_mask = decoder._mask_logits_for_type
        self._real_index = decoder._node_type_index_for

        def node_type_index_for(node_types, node_idx):
            self.current_node = node_idx
            return self._real_index(node_types, node_idx)

        def mask_logits_for_type(node_type_idx, logits):
            masked = self._real_mask(node_type_idx, logits)
            self.rows.append((self.current_node, masked.detach().clone()))
            return masked

        decoder._node_type_index_for = node_type_index_for
        decoder._mask_logits_for_type = mask_logits_for_type
        return self

    def __exit__(self, *exc):
        del self.decoder._node_type_index_for
        del self.decoder._mask_logits_for_type
        return False


@torch.no_grad()
def teacher_forced(module, model, graph, latent):
    """Decoder in training mode on one graph from a fixed latent. Returns graph dict, aux and attribute stats."""
    targets = teacher_targets(module, model, graph)
    decoder = model.decoder
    model.train()
    with NameLogitTap(decoder) as tap:
        decoded = model.decode(latent, **targets)
    model.eval()
    graphs, aux = decoded if isinstance(decoded, tuple) else (decoded, {})
    out = graphs[0]
    predicted_types = torch.as_tensor(out["node_types"]).reshape(-1).tolist()
    target_types = graph.node_types.tolist()
    name_tokens = targets["teacher_attr_targets"][0]
    eos = decoder.attr_eos_index
    name_right = name_total = 0
    rows_by_node = {}
    for node_index, logits in tap.rows:
        rows_by_node.setdefault(node_index, []).append(logits)
    value_errors, value_squares = [], []
    supervised_nodes = 0
    for node_index, tokens in enumerate(name_tokens):
        if node_index >= len(predicted_types) or predicted_types[node_index] != target_types[node_index]:
            continue  # the decoder's type gate withholds attribute supervision here
        supervised_nodes += 1
        rows = rows_by_node.get(node_index, [])
        for position, token in enumerate(tokens):
            if position >= len(rows):
                break
            logits = rows[position].clone()
            logits[eos] = logits[eos] + decoder.attr_eos_bias_base + decoder.attr_eos_bias_slope * position
            name_total += 1
            name_right += int(int(logits.argmax()) == token)
        for name, target_value in graph.node_attributes[node_index].items():
            if name in out["node_attributes"][node_index]:
                predicted = scalar(out["node_attributes"][node_index][name])
                value_errors.append(abs(predicted - target_value))
                value_squares.append((predicted - target_value) ** 2)
    stats = {
        "attr_tokens_expected": sum(len(tokens) for tokens in name_tokens),
        "attr_tokens_supervised": int(aux.get("attribute_tokens", 0)),
        "type_mismatch_skips": int(aux.get("attr_type_mismatch_skips", 0)),
        "name_right": name_right,
        "name_total": name_total,
        "value_abs_errors": value_errors,
        "value_sq_errors": value_squares,
        "aux_value_mse": (float(aux["attr_value_loss"]) / aux["attr_value_tokens"]) if aux.get("attr_value_tokens") else None,
        "aux_node_loss": float(aux.get("node_loss", 0.0)),
        "aux_edge_loss": float(aux.get("edge_loss", 0.0)),
        "aux_type_loss": float(aux.get("node_type_loss", 0.0)),
    }
    return out, aux, stats


@torch.no_grad()
def free_decode(model, latent):
    model.eval()
    decoded = model.decode(latent)
    graphs = decoded[0] if isinstance(decoded, tuple) else decoded
    return graphs[0]


@contextlib.contextmanager
def thresholded_bernoulli():
    """Every Bernoulli draw becomes probability > 0.5 (greedy decoding) inside this context."""
    real = torch.bernoulli
    torch.bernoulli = lambda probability, *args, **kwargs: (probability > 0.5).to(probability.dtype)
    try:
        yield
    finally:
        torch.bernoulli = real


def to_genome(decoded, genome_config, key=0, first_hidden_key=None):
    try:
        return bridge.graph_to_genome(
            decoded["node_types"], decoded["edge_index"], decoded["node_attributes"], genome_config,
            genome_key=key, first_hidden_key=first_hidden_key,
        )
    except (bridge.UndecodableGraphError, ValueError, KeyError) as error:
        return None, str(error)


def compare(graph, decoded) -> dict:
    target_types = graph.node_types.tolist()
    decoded_types = torch.as_tensor(decoded["node_types"]).reshape(-1).tolist()
    common = min(len(target_types), len(decoded_types))
    first_type_difference = next((i for i in range(common) if target_types[i] != decoded_types[i]), None)
    target_edges, decoded_edges = edge_set(graph.edge_index), edge_set(decoded["edge_index"])
    values_checked = values_close = slots_checked = slots_right = names_equal = attribute_nodes = 0
    for index in range(common):
        target_attributes = graph.node_attributes[index]
        if not target_attributes:
            continue
        attribute_nodes += 1
        decoded_attributes = {k: v for k, v in decoded["node_attributes"][index].items() if not k.startswith("pin_")}
        names_equal += int(set(decoded_attributes) == set(target_attributes))
        if target_types[index] != decoded_types[index]:
            continue
        for name, target_value in target_attributes.items():
            if name not in decoded_attributes:
                continue
            value = scalar(decoded_attributes[name])
            values_checked += 1
            values_close += int(abs(value - target_value) <= 0.05)
            if name == "output_slot":
                slots_checked += 1
                slots_right += int(round(value) == round(target_value))
    identical_nodes = multi_nodes = 0
    for attributes in decoded["node_attributes"]:
        values = [scalar(v) for k, v in attributes.items() if not k.startswith("pin_")]
        if len(values) >= 2:
            multi_nodes += 1
            identical_nodes += int(max(values) - min(values) < 1e-6)
    return {
        "target_nodes": len(target_types),
        "decoded_nodes": len(decoded_types),
        "first_type_difference": first_type_difference,
        "types_right_on_common": sum(int(target_types[i] == decoded_types[i]) for i in range(common)),
        "target_edges": len(target_edges),
        "decoded_edges": len(decoded_edges),
        "missing_edges": len(target_edges - decoded_edges),
        "extra_edges": len(decoded_edges - target_edges),
        "attr_name_sets_equal": f"{names_equal}/{attribute_nodes}",
        "values_within_0.05": f"{values_close}/{values_checked}",
        "output_slots_right": f"{slots_right}/{slots_checked}",
        "nodes_with_identical_values": f"{identical_nodes}/{multi_nodes}",
        "exact_types_and_edges": len(target_types) == len(decoded_types)
        and first_type_difference is None
        and target_edges == decoded_edges,
    }


def evaluate(module, model, names, graphs, genomes, genome_config, samples=10, posterior_samples=5, greedy=True):
    """Teacher-forced per-decision accuracy from the latent mean versus free-running decoding, per graph and pooled."""
    decoder = model.decoder
    rng_state = (random.getstate(), np.random.get_state(), torch.random.get_rng_state())
    pooled = Counter()
    posterior = Counter()
    repairs_total = Counter()
    per_graph = {}
    means, stds = [], []
    replica_gap = 0.0
    for name, graph, genome in zip(names, graphs, genomes):
        latent, logvar = latent_mean(model, graph)
        means.append(latent[0])
        stds.append(torch.exp(0.5 * logvar[0]) * model.graph_latent_mask)
        report = structural_report(decoder, latent[0], graph)
        out, aux, stats = teacher_forced(module, model, graph, latent)
        # consistency of my replica with the decoder's own teacher-forced losses
        replica_gap = max(
            replica_gap,
            abs(report["stop_bce_sum"] - stats["aux_node_loss"]),
            abs(report["edge_bce_sum"] - stats["aux_edge_loss"]),
            abs(report["type_ce_sum"] - stats["aux_type_loss"]),
        )
        pooled.update(
            stop_right=report["stop_right"], stop_total=report["stop_total"], true_stops_found=int(report["true_stop_found"]),
            type_right=report["type_right"], type_total=report["nodes"],
            edge_right=report["edge_right"], edge_total=report["edge_total"],
            true_edges=report["true_edges"], true_edges_found=report["true_edges_found"],
            name_right=stats["name_right"], name_total=stats["name_total"],
            attr_tokens_expected=stats["attr_tokens_expected"], attr_tokens_supervised=stats["attr_tokens_supervised"],
            graphs_types_all_right=int(report["type_right"] == report["nodes"]),
            graphs_edges_all_right=int(report["edge_right"] == report["edge_total"]),
            graphs_stops_all_right=int(report["stops_all_right_after_minimum"]),
        )
        pooled["value_n"] += len(stats["value_abs_errors"])
        pooled["value_abs_sum"] += sum(stats["value_abs_errors"])
        pooled["value_sq_sum"] += sum(stats["value_sq_errors"])
        for _ in range(posterior_samples):
            noisy = (latent + torch.randn_like(latent) * torch.exp(0.5 * logvar)) * model.graph_latent_mask
            noisy_report = structural_report(decoder, noisy[0], graph)
            posterior.update(
                stop_right=noisy_report["stop_right"], stop_total=noisy_report["stop_total"],
                type_right=noisy_report["type_right"], type_total=noisy_report["nodes"],
                edge_right=noisy_report["edge_right"], edge_total=noisy_report["edge_total"],
            )
        target_structure = elg._structure_only(genome)
        sampled = Counter()
        signatures, node_counts = set(), []
        for _ in range(samples):
            decoded = free_decode(model, latent)
            comparison = compare(graph, decoded)
            node_counts.append(comparison["decoded_nodes"])
            signatures.add((tuple(torch.as_tensor(decoded["node_types"]).reshape(-1).tolist()), tuple(sorted(edge_set(decoded["edge_index"])))))
            sampled["node_count_right"] += int(comparison["decoded_nodes"] == comparison["target_nodes"])
            sampled["exact"] += int(comparison["exact_types_and_edges"])
            decoded_genome, decode_report = to_genome(decoded, genome_config)
            if decoded_genome is None:
                continue
            sampled["readable"] += 1
            sampled["repairs"] += sum(decode_report.repairs.values())
            repairs_total.update(decode_report.repairs)
            try:
                sampled["same_structure"] += int(
                    bridge.canonical_form(decoded_genome, weight_decimals=0)[0] is not None
                    and elg._structure_only(decoded_genome) == target_structure
                )
                sampled["same_rule_3_decimals"] += int(bridge.canonical_form(decoded_genome) == bridge.canonical_form(genome))
                sampled["same_rule_1_decimal"] += int(
                    bridge.canonical_form(decoded_genome, weight_decimals=1) == bridge.canonical_form(genome, weight_decimals=1)
                )
            except Exception:
                pass
        entry = {
            "tf": {k: report[k] for k in ("nodes", "stop_right", "stop_total", "true_stop_found", "type_right", "edge_right", "edge_total", "true_edges", "true_edges_found")},
            "tf_attr": {k: stats[k] for k in ("attr_tokens_expected", "attr_tokens_supervised", "type_mismatch_skips", "name_right", "name_total", "aux_value_mse")},
            "p_count": report["p_count"],
            "p_count_and_edges": report["p_count_and_edges"],
            "sampled": dict(sampled),
            "sampled_distinct": len(signatures),
            "sampled_node_counts": [min(node_counts), float(np.median(node_counts)), max(node_counts)] if node_counts else None,
        }
        if greedy:
            with thresholded_bernoulli():
                first = free_decode(model, latent)
                second = free_decode(model, latent)
            comparison = compare(graph, first)
            greedy_genome, greedy_report = to_genome(first, genome_config)
            entry["greedy"] = comparison
            entry["greedy_deterministic"] = compare(graph, second) == comparison and edge_set(first["edge_index"]) == edge_set(second["edge_index"])
            entry["greedy_readable"] = greedy_genome is not None
            if greedy_genome is not None:
                entry["greedy_repairs"] = dict(greedy_report.repairs)
                try:
                    entry["greedy_same_structure"] = bool(
                        bridge.canonical_form(greedy_genome, weight_decimals=0)[0] is not None
                        and elg._structure_only(greedy_genome) == target_structure
                    )
                    entry["greedy_same_rule_3_decimals"] = bool(bridge.canonical_form(greedy_genome) == bridge.canonical_form(genome))
                    entry["greedy_same_rule_1_decimal"] = bool(
                        bridge.canonical_form(greedy_genome, weight_decimals=1) == bridge.canonical_form(genome, weight_decimals=1)
                    )
                except Exception as error:
                    entry["greedy_error"] = repr(error)
        per_graph[name] = entry
    means = torch.stack(means)
    stds = torch.stack(stds)
    if len(graphs) > 1:
        distances = torch.cdist(means, means)[~torch.eye(len(graphs), dtype=torch.bool)]
        mean_distance, min_distance = float(distances.mean()), float(distances.min())
    else:
        mean_distance = min_distance = None
    totals = {
        "graphs": len(graphs),
        "tf_stop_acc": pooled["stop_right"] / pooled["stop_total"],
        "tf_true_stops_found": f"{pooled['true_stops_found']}/{len(graphs)}",
        "tf_type_acc": pooled["type_right"] / pooled["type_total"],
        "tf_type": f"{pooled['type_right']}/{pooled['type_total']}",
        "tf_edge_acc": pooled["edge_right"] / pooled["edge_total"],
        "tf_true_edge_recall": f"{pooled['true_edges_found']}/{pooled['true_edges']}",
        "tf_name_acc": (pooled["name_right"] / pooled["name_total"]) if pooled["name_total"] else None,
        "tf_name": f"{pooled['name_right']}/{pooled['name_total']}",
        "tf_attr_tokens_supervised": f"{pooled['attr_tokens_supervised']}/{pooled['attr_tokens_expected']}",
        "tf_value_mae": (pooled["value_abs_sum"] / pooled["value_n"]) if pooled["value_n"] else None,
        "tf_value_mse": (pooled["value_sq_sum"] / pooled["value_n"]) if pooled["value_n"] else None,
        "tf_value_n": pooled["value_n"],
        "tf_graphs_all_right": {"types": pooled["graphs_types_all_right"], "edges": pooled["graphs_edges_all_right"], "stops": pooled["graphs_stops_all_right"]},
        "posterior_tf": {
            "stop_acc": posterior["stop_right"] / max(1, posterior["stop_total"]),
            "type_acc": posterior["type_right"] / max(1, posterior["type_total"]),
            "edge_acc": posterior["edge_right"] / max(1, posterior["edge_total"]),
        },
        "sampled_decodes": len(graphs) * samples,
        "sampled_exact": sum(v["sampled"].get("exact", 0) for v in per_graph.values()),
        "sampled_node_count_right": sum(v["sampled"].get("node_count_right", 0) for v in per_graph.values()),
        "sampled_readable": sum(v["sampled"].get("readable", 0) for v in per_graph.values()),
        "sampled_same_structure": sum(v["sampled"].get("same_structure", 0) for v in per_graph.values()),
        "sampled_same_rule_3_decimals": sum(v["sampled"].get("same_rule_3_decimals", 0) for v in per_graph.values()),
        "sampled_same_rule_1_decimal": sum(v["sampled"].get("same_rule_1_decimal", 0) for v in per_graph.values()),
        "sampled_repairs_total": dict(repairs_total),
        "greedy_exact": sum(int(v.get("greedy", {}).get("exact_types_and_edges", False)) for v in per_graph.values()),
        "greedy_same_structure": sum(int(bool(v.get("greedy_same_structure"))) for v in per_graph.values()),
        "greedy_deterministic": all(v.get("greedy_deterministic", True) for v in per_graph.values()),
        "active_dims": int(model.graph_latent_mask.sum()),
        "latent_mean_distance_mean": mean_distance,
        "latent_mean_distance_min": min_distance,
        "posterior_std_norm_mean": float(stds.norm(dim=1).mean()),
        "replica_vs_decoder_loss_gap": replica_gap,
    }
    random.setstate(rng_state[0])
    np.random.set_state(rng_state[1])
    torch.random.set_rng_state(rng_state[2])
    return totals, per_graph


def train_run(
    label,
    names,
    epochs=200,
    batch_size=16,
    kl_weight=0.01,
    latent=16,
    fitness_weight=1.5,
    min_active_dims=5,
    recon_scale=1.0,
    learning_rate=1e-3,
    seed=0,
    patches=(),
    gdn_layers=None,
    samples=10,
    checkpoints=(),
    cheap_every=0,
    log_epochs=(1, 2, 5, 10, 25, 50, 100, 150, 200, 300, 400, 500, 600, 800, 1000),
    final_eval=True,
):
    seed_all(seed)
    cfg, seeds, names, genomes, graphs, fitness = seed_data(names)
    module = ssc_variant(*patches)
    seed_all(seed)
    model, trainer = build_vae(module, latent, learning_rate, gdn_layers=gdn_layers)
    trainer.add_data(graphs, fitness)
    if recon_scale != 1.0:
        real = trainer._compute_reconstruction_losses

        def scaled(*args, **kwargs):
            loss_adj, loss_feat = real(*args, **kwargs)
            return recon_scale * loss_adj, recon_scale * loss_feat

        trainer._compute_reconstruction_losses = scaled
    history, prune_events, checkpoint_results, cheap = [], [], {}, {}

    def cheap_structural():
        right = Counter()
        for graph in graphs:
            latent_row, _ = latent_mean(model, graph)
            report = structural_report(model.decoder, latent_row[0], graph)
            right.update(type_right=report["type_right"], type_total=report["nodes"], edges_found=report["true_edges_found"],
                         true_edges=report["true_edges"], stops_found=int(report["true_stop_found"]),
                         edge_right=report["edge_right"], edge_total=report["edge_total"])
        model.train()
        return {"type_acc": right["type_right"] / right["type_total"], "edge_recall": right["edges_found"] / max(1, right["true_edges"]),
                "edge_acc": right["edge_right"] / right["edge_total"], "stops_found": right["stops_found"]}

    def progress(**kwargs):
        epoch = kwargs["epoch"]
        entry = {"epoch": epoch, "terms": [round(v, 4) for v in kwargs["loss_terms"].values()][:4],
                 "skips": kwargs.get("attr_type_mismatch_skips"), "active": int(model.graph_latent_mask.sum())}
        if cheap_every and (epoch % cheap_every == 0 or epoch <= 30):
            cheap[epoch] = cheap_structural()
            entry["cheap"] = cheap[epoch]
        history.append(entry)
        if epoch in checkpoints and epoch != epochs:
            checkpoint_results[epoch] = evaluate(module, model, names, graphs, genomes, cfg.genome_config, samples=samples)
            model.train()

    trainer.set_progress_callback(progress)
    trainer.set_prune_callback(lambda event: prune_events.append(dict(event)))
    start = time.perf_counter()
    trainer.train(epochs=epochs, batch_size=batch_size, kl_weight=kl_weight, fitness_weight=fitness_weight,
                  min_active_dims=min_active_dims, verbose=False)
    seconds = time.perf_counter() - start
    result = {
        "label": label,
        "settings": dict(names=list(names), epochs=epochs, batch_size=batch_size, kl_weight=kl_weight, latent=latent,
                         fitness_weight=fitness_weight, min_active_dims=min_active_dims, recon_scale=recon_scale,
                         learning_rate=learning_rate, seed=seed, patches=list(patches), gdn_layers=gdn_layers),
        "seconds": round(seconds, 1),
        "steps": epochs * math.ceil(len(graphs) / batch_size),
        "prune_events": [(e["epoch"], e["active_after"]) for e in prune_events if e.get("pruned_dims")],
        "history": [h for h in history if h["epoch"] in log_epochs or h["epoch"] == epochs],
        "full_history": history,
        "checkpoints": {str(k): v[0] for k, v in checkpoint_results.items()},
        "checkpoints_per_graph": {str(k): v[1] for k, v in checkpoint_results.items()},
    }
    if final_eval:
        totals, per_graph = evaluate(module, model, names, graphs, genomes, cfg.genome_config, samples=samples)
        result["totals"], result["per_graph"] = totals, per_graph
    with open(os.path.join(HERE, f"vresult_{label}.json"), "w") as handle:
        json.dump(result, handle, indent=1, default=str)
    return result, model, (module, cfg, seeds, names, genomes, graphs)


def show_totals(totals, title):
    print(f"  [{title}]")
    print(f"    teacher-forced from latent mean: stop acc {totals['tf_stop_acc']:.4f} (true stops found {totals['tf_true_stops_found']}),"
          f" type acc {totals['tf_type_acc']:.4f} ({totals['tf_type']}), edge acc {totals['tf_edge_acc']:.4f} (true-edge recall {totals['tf_true_edge_recall']}),"
          f" attr-name acc {totals['tf_name_acc']} ({totals['tf_name']}; tokens supervised {totals['tf_attr_tokens_supervised']}),"
          f" value MAE {totals['tf_value_mae']} MSE {totals['tf_value_mse']} (n={totals['tf_value_n']})")
    print(f"    graphs with every teacher-forced decision right: {totals['tf_graphs_all_right']}; posterior-sample TF acc: {totals['posterior_tf']}")
    print(f"    sampled decodes: exact types+edges {totals['sampled_exact']}/{totals['sampled_decodes']}, node count right {totals['sampled_node_count_right']}/{totals['sampled_decodes']},"
          f" readable {totals['sampled_readable']}/{totals['sampled_decodes']}, same structure {totals['sampled_same_structure']}/{totals['sampled_decodes']},"
          f" same rule 3 decimals {totals['sampled_same_rule_3_decimals']}, 1 decimal {totals['sampled_same_rule_1_decimal']}")
    print(f"    greedy: exact {totals['greedy_exact']}/{totals['graphs']}, same structure {totals['greedy_same_structure']}/{totals['graphs']}, deterministic {totals['greedy_deterministic']}")
    print(f"    latent: active dims {totals['active_dims']}, mean distance between means {totals['latent_mean_distance_mean']}, min {totals['latent_mean_distance_min']},"
          f" |posterior std| {totals['posterior_std_norm_mean']:.3f}; replica-vs-decoder loss gap {totals['replica_vs_decoder_loss_gap']:.2e}")
    print(f"    repairs over readable sampled decodes: {totals['sampled_repairs_total']}")


def show(result, per_graph=True):
    print(f"\n=== {result['label']} {result['settings']} | {result['seconds']} s, {result['steps']} steps, prunes (epoch, active after) {result['prune_events']}")
    for entry in result["history"]:
        print(f"  epoch {entry['epoch']:4d} terms [adj, attr, kl*w, fit*w] {entry['terms']} skips {entry['skips']} active {entry['active']} {entry.get('cheap', '')}")
    for epoch, totals in result["checkpoints"].items():
        show_totals(totals, f"after {epoch} epochs")
        if per_graph:
            show_per_graph(result["checkpoints_per_graph"][epoch])
    if "totals" in result:
        show_totals(result["totals"], f"final, after {result['settings']['epochs']} epochs")
        if per_graph:
            show_per_graph(result["per_graph"])


def show_per_graph(per_graph):
    for name, entry in per_graph.items():
        print(f"    -- {name}: TF {entry['tf']} attr {entry['tf_attr']}")
        print(f"       P(count right)={entry['p_count']:.3g} P(count and edges right)={entry['p_count_and_edges']:.3g}; sampled {entry['sampled']} distinct {entry['sampled_distinct']} node counts {entry['sampled_node_counts']}")
        if "greedy" in entry:
            print(f"       greedy {entry['greedy']} readable={entry['greedy_readable']} repairs={entry.get('greedy_repairs')} same_structure={entry.get('greedy_same_structure')}"
                  f" same_rule_3dec={entry.get('greedy_same_rule_3_decimals')} same_rule_1dec={entry.get('greedy_same_rule_1_decimal')} deterministic={entry['greedy_deterministic']}")
