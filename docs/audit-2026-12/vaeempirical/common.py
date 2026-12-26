"""Shared helpers for the vaeempirical audit. Nothing here writes inside the repository."""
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
import warnings
from collections import Counter, defaultdict

REPO = "/home/user/learning-to-learn"
SCRATCH = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
warnings.filterwarnings("ignore")
logging.getLogger("search_space_compression").setLevel(logging.ERROR)

import neat  # noqa: E402

import genes  # noqa: E402
import search_space_compression as ssc  # noqa: E402
import update_rule_vae_bridge as bridge  # noqa: E402
from update_rule_graph import (  # noqa: E402
    INPUT_NAMES,
    OUTPUT_NAMES,
    SEED_RULES,
    UpdateRuleGenome,
    build_seed_genomes,
    rule_complexity,
)

_spec = importlib.util.spec_from_file_location(
    "evaluate_latent_guidance", os.path.join(REPO, "scripts", "evaluate_latent_guidance.py")
)
elg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(elg)

logging.getLogger().setLevel(logging.ERROR)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def neat_config():
    return neat.Config(
        UpdateRuleGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        os.path.join(REPO, "neat-config-update-rules"),
    )


def seed_genomes(config):
    return build_seed_genomes(config.genome_config)


# ------------------------------------------------------------------------------------------------
# Recording proxy for torch.nn.functional inside search_space_compression: labels every teacher-forced
# loss call of GraphDecoder.forward by the line it was called from and stores (prediction, target).
# ------------------------------------------------------------------------------------------------
class FunctionalRecorder:
    """Stand-in for ``search_space_compression.F`` that records decoder teacher-forcing decisions."""

    # (first line, last line) of each teacher-forcing loss call in GraphDecoder.forward at this commit
    SITE_RANGES = {
        (1621, 1623): "stop",
        (1663, 1665): "node_type",
        (1697, 1699): "edge",
        (2011, 2013): "attr_name",
        (1917, 1917): "attr_dim",
        (1927, 1927): "attr_value",
    }

    def __init__(self, real):
        self._real = real
        self.enabled = False
        self.records = defaultdict(list)
        self.unlabelled_lines = Counter()

    def reset(self):
        self.records = defaultdict(list)
        self.unlabelled_lines = Counter()

    def __getattr__(self, name):
        return getattr(self._real, name)

    def _site(self):
        frame = sys._getframe(2)
        if not frame.f_code.co_filename.endswith("search_space_compression.py"):
            return None
        line = frame.f_lineno
        for (first, last), site in self.SITE_RANGES.items():
            if first <= line <= last:
                return site
        self.unlabelled_lines[line] += 1
        return None

    def binary_cross_entropy_with_logits(self, logit, target, *args, **kwargs):
        out = self._real.binary_cross_entropy_with_logits(logit, target, *args, **kwargs)
        if self.enabled:
            site = self._site()
            if site is not None:
                self.records[site].append(
                    (float(logit.detach().reshape(-1)[0]), float(target.detach().reshape(-1)[0]), float(out.detach()))
                )
        return out

    def cross_entropy(self, logits, target, *args, **kwargs):
        out = self._real.cross_entropy(logits, target, *args, **kwargs)
        if self.enabled:
            site = self._site()
            if site is not None:
                self.records[site].append(
                    (int(logits.detach().reshape(-1).argmax()), int(target.detach().reshape(-1)[0]), float(out.detach()))
                )
        return out

    def mse_loss(self, prediction, target, *args, **kwargs):
        out = self._real.mse_loss(prediction, target, *args, **kwargs)
        if self.enabled:
            site = self._site()
            if site is not None:
                self.records[site].append(
                    (float(prediction.detach().reshape(-1)[0]), float(target.detach().reshape(-1)[0]), float(out.detach()))
                )
        return out

    def summary(self):
        """Per-site count, mean loss and accuracy (classification) or mean absolute error (regression)."""
        result = {}
        for site, rows in self.records.items():
            count = len(rows)
            mean_loss = sum(row[2] for row in rows) / max(1, count)
            entry = {"n": count, "mean_loss": round(mean_loss, 5)}
            if site in ("stop", "edge"):
                correct = sum(1 for logit, target, _ in rows if (logit > 0.0) == (target > 0.5))
                entry["accuracy"] = round(correct / max(1, count), 5)
                positives = [row for row in rows if row[1] > 0.5]
                negatives = [row for row in rows if row[1] <= 0.5]
                entry["n_positive"] = len(positives)
                if positives:
                    entry["recall_positive"] = round(sum(1 for row in positives if row[0] > 0.0) / len(positives), 5)
                    entry["mean_p_on_positive"] = round(
                        float(np.mean([1.0 / (1.0 + math.exp(-row[0])) for row in positives])), 5
                    )
                if negatives:
                    entry["mean_p_on_negative"] = round(
                        float(np.mean([1.0 / (1.0 + math.exp(-row[0])) for row in negatives])), 5
                    )
            elif site in ("node_type", "attr_name"):
                correct = sum(1 for predicted, target, _ in rows if predicted == target)
                entry["accuracy"] = round(correct / max(1, count), 5)
            else:
                entry["mean_abs_error"] = round(float(np.mean([abs(p - t) for p, t, _ in rows])), 5)
            result[site] = entry
        return result


RECORDER = FunctionalRecorder(ssc.F)
ssc.F = RECORDER  # only this process; the repository file is untouched


@contextlib.contextmanager
def recording():
    RECORDER.reset()
    RECORDER.enabled = True
    try:
        yield RECORDER
    finally:
        RECORDER.enabled = False


@contextlib.contextmanager
def greedy_bernoulli():
    """Replace Bernoulli sampling by thresholding at 0.5 (argmax of each binary decision)."""
    real = torch.bernoulli
    torch.bernoulli = lambda probability, *args, **kwargs: (probability > 0.5).to(probability.dtype)
    try:
        yield
    finally:
        torch.bernoulli = real


# ------------------------------------------------------------------------------------------------
# Graph comparison
# ------------------------------------------------------------------------------------------------
def type_name(index: int) -> str:
    index = int(index)
    if 0 <= index < len(genes.NODE_TYPE_OPTIONS):
        return genes.NODE_TYPE_OPTIONS[index].replace(bridge.NODE_TYPE_PREFIX, "")
    return f"?{index}"


def edge_set(edge_index) -> set:
    edge_index = torch.as_tensor(edge_index)
    if edge_index.numel() == 0:
        return set()
    return {tuple(pair) for pair in edge_index.t().tolist()}


def attr_float(value):
    return bridge._scalar(value, float("nan"))


def compare_graphs(target, decoded) -> dict:
    """Where does ``decoded`` (decoder output dict) first differ from ``target`` (torch_geometric Data)?"""
    target_types = target.node_types.tolist()
    decoded_types = torch.as_tensor(decoded["node_types"]).reshape(-1).tolist()
    common = min(len(target_types), len(decoded_types))
    first_type_difference = next((i for i in range(common) if target_types[i] != decoded_types[i]), None)
    type_matches = sum(1 for i in range(common) if target_types[i] == decoded_types[i])
    target_edges, decoded_edges = edge_set(target.edge_index), edge_set(decoded["edge_index"])
    names_equal = values_checked = values_close = 0
    sign_checked = sign_right = 0
    log_errors, slot_checked, slot_right = [], 0, 0
    nodes_with_attributes = 0
    empty_attribute_nodes = 0
    for index in range(common):
        target_attributes = target.node_attributes[index]
        decoded_attributes = {
            key: value for key, value in decoded["node_attributes"][index].items() if not key.startswith("pin_")
        }
        if not target_attributes:
            continue
        nodes_with_attributes += 1
        if not decoded_attributes:
            empty_attribute_nodes += 1
        if set(target_attributes) == set(decoded_attributes):
            names_equal += 1
        if target_types[index] != decoded_types[index]:
            continue
        for name, target_value in target_attributes.items():
            if name not in decoded_attributes:
                continue
            decoded_value = attr_float(decoded_attributes[name])
            values_checked += 1
            if abs(decoded_value - target_value) <= 0.05:
                values_close += 1
            if name.endswith("_sign"):
                sign_checked += 1
                sign_right += int(round(decoded_value) == round(target_value))
            elif name.endswith("_log10"):
                log_errors.append(abs(decoded_value - target_value))
            elif name == "output_slot":
                slot_checked += 1
                slot_right += int(round(decoded_value) == round(target_value))
    return {
        "target_nodes": len(target_types),
        "decoded_nodes": len(decoded_types),
        "first_type_difference": first_type_difference,
        "type_matches_on_common_prefix": f"{type_matches}/{common}",
        "target_edges": len(target_edges),
        "decoded_edges": len(decoded_edges),
        "missing_edges": len(target_edges - decoded_edges),
        "extra_edges": len(decoded_edges - target_edges),
        "attribute_name_sets_equal": f"{names_equal}/{nodes_with_attributes}",
        "nodes_decoded_without_attributes": f"{empty_attribute_nodes}/{nodes_with_attributes}",
        "values_within_0.05": f"{values_close}/{values_checked}",
        "signs_right": f"{sign_right}/{sign_checked}",
        "output_slots_right": f"{slot_right}/{slot_checked}",
        "mean_abs_log10_error": round(float(np.mean(log_errors)), 3) if log_errors else None,
        "exact_types_and_edges": len(target_types) == len(decoded_types)
        and first_type_difference is None
        and target_edges == decoded_edges,
    }


def to_genome(decoded, genome_config, key=0):
    try:
        genome, report = bridge.graph_to_genome(
            decoded["node_types"], decoded["edge_index"], decoded["node_attributes"], genome_config, genome_key=key
        )
    except (bridge.UndecodableGraphError, ValueError, KeyError) as error:
        return None, str(error)
    return genome, report


def encode_mean(model, graph):
    model.eval()
    with torch.no_grad():
        batch_vector = torch.zeros(graph.node_types.numel(), dtype=torch.long)
        mean, logvar = model.encode(graph.node_types, graph.edge_index, [graph.node_attributes], batch_vector, num_graphs=1)
    return mean * model.graph_latent_mask, logvar


def free_decode(model, latent):
    model.eval()
    with torch.no_grad():
        decoded = model.decode(latent)
    graphs = decoded[0] if isinstance(decoded, tuple) else decoded
    return graphs[0]


def teacher_forced_pass(model, graph, latent):
    """Run the decoder in training (teacher-forced) mode on one graph from a fixed latent; record decisions."""
    vocabulary = model.shared_attr_vocab
    attributes = [graph.node_attributes]
    targets = dict(
        teacher_attr_targets=ssc.build_teacher_attr_targets(attributes, None, vocabulary),
        teacher_attr_value_targets=ssc.build_teacher_attr_value_targets(
            attributes, None, vocabulary, max_value_dim=model.max_value_dim
        ),
        teacher_adj_targets=ssc.build_teacher_adj_targets(
            graph.edge_index, torch.zeros(graph.node_types.numel(), dtype=torch.long), [graph.node_types.numel()]
        ),
        teacher_node_types=[graph.node_types],
    )
    model.train()
    with torch.no_grad():
        decoded = model.decode(latent, **targets)
    model.eval()
    graphs, aux = decoded if isinstance(decoded, tuple) else (decoded, {})
    return graphs[0], aux
