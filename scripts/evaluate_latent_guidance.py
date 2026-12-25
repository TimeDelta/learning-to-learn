"""Measure what the graph VAE adds to the update-rule search, against mutation as the baseline.

The script does not change the search. On one data set of scored rules it answers five questions:

1. Training. How many of the decoder's teacher-forced decisions (stop, node type, edge, attribute name,
   attribute value) are right? The other rows cannot be read without this one: a decoder that has not
   learned the training graphs cannot propose rules.
2. Reconstruction. Decoded from its own latent mean, how often does a rule come back as a graph that can
   be read as an update rule without repairs, with the same structure, and as a valid optimizer?
3. Prediction. Trained on 80% of the rules, how well does the latent fitness head rank the other 20%
   (Spearman correlation)? The reference is a ridge regression on six hand-counted graph features.
4. Proposal. How often is a rule decoded from (a) the latent of a good rule, (b) a perturbed latent of a
   good rule, (c) a latent moved downhill on the predicted value and (d) a sample around the training
   latents a valid optimizer, how often does it have a structure that no scored rule has, and how often is
   it better than the best parent? The baseline is the same number of one-mutation children of the same
   parents. Parents are chosen on the scoring problems; proposals and parents are then compared on
   problems drawn from another seed, so that the choice of the parents does not favour them.
5. Cost. Seconds spent training the VAE against seconds spent scoring rules.

Rules are scored as in evolve_update_rules.py: on problems of the training families, by the standardized
value of the selection objective (0 is the average tuned seed rule, lower is better).

Run from the repository root:

    python scripts/evaluate_latent_guidance.py --rules 120 --epochs 300 --output-dir artifacts/latent_guidance

``--memorize N`` runs a check instead: train on the first N seed rules alone and report whether thresholded
decoding returns them.

    python scripts/evaluate_latent_guidance.py --memorize 3 --epochs 400 --output-dir artifacts/memorization
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import random
import sys
import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import neat
import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import genes  # noqa: E402
from evolve_update_rules import (  # noqa: E402
    DEFAULT_TRAINING_FAMILIES,
    META_TRAIN_SEED_BASE,
    OBJECTIVES,
    SCORE_FIELD_BY_SELECTION_OBJECTIVE,
    SELECTION_SEED_BASE,
    FinalValidationLoss,
    RuleComplexity,
    TrainingLossArea,
    make_problem_suite,
    selection_value,
    tune_seeds,
)
from search_space_compression import (  # noqa: E402
    EDGE_DECODERS,
    FitnessPredictor,
    GraphDecoder,
    GraphEncoder,
    NodeAttributeDeepSetEncoder,
    OnlineTrainer,
    SelfCompressingFitnessRegularizedDAGVAE,
    SharedAttributeVocab,
    build_teacher_adj_targets,
    build_teacher_attr_targets,
    build_teacher_attr_value_targets,
    teacher_forced_decision_rates,
)
from update_rule_evaluation import LOG_RATIO_CAP, FamilyStandardization, RuleEvaluator, RuleScore  # noqa: E402
from update_rule_graph import (  # noqa: E402
    INPUT_NAMES,
    SEED_RULES,
    UpdateRuleGenome,
    build_seed_genomes,
    describe_update_rule,
    enabled_connections,
    required_node_keys,
    rule_complexity,
)
from update_rule_problems import PROBLEM_FAMILIES  # noqa: E402
from update_rule_vae_bridge import (  # noqa: E402
    COMPUTING_ATTRIBUTE_NAMES,
    SMALLEST_NODE_COUNT,
    WEIGHT_ATTRIBUTE_NAMES,
    UndecodableGraphError,
    canonical_form,
    genome_to_graph_data,
    graph_to_genome,
    register_update_rule_vocabulary,
    structure_form,
)
from utility import repository_file  # noqa: E402

logger = logging.getLogger("evaluate_latent_guidance")

# The fitness head of the VAE has one output per metric; these are the ones a rule can be ranked by here.
METRIC_BY_OBJECTIVE = {"final_validation": FinalValidationLoss, "training_area": TrainingLossArea}
# Rules of the reconstruction rows; decoding and scoring a rule takes about as long as scoring ten.
LARGEST_RECONSTRUCTION_SAMPLE = 100
RIDGE_SPLIT_COUNT = 20
BOOTSTRAP_RESAMPLES = 2000


def standardized_objective(score: RuleScore, selection_objective: str, standardization: FamilyStandardization) -> float:
    """Standardized value of ``selection_objective``, no larger than that of a rule that diverges everywhere.

    A rule that cannot be run at all has no family means and would otherwise get a value in the millions.
    """
    field_name = SCORE_FIELD_BY_SELECTION_OBJECTIVE[selection_objective]
    value_of_divergence = float(
        np.mean(
            [
                standardization.standardized_family_value(LOG_RATIO_CAP, family, field_name)
                for family in standardization.families
            ]
        )
    )
    return float(min(selection_value(score, selection_objective, standardization), value_of_divergence))


def build_rules(config, tuned_seeds: Dict, rule_count: int, max_mutations: int) -> List:
    """Return distinct rules: every tuned seed, then mutated descendants of seeds up to ``rule_count`` rules."""
    rules, seen_forms = [], set()
    next_key = 10_000

    def add(genome) -> None:
        form = canonical_form(genome)
        if form not in seen_forms:
            seen_forms.add(form)
            rules.append(genome)

    for seed_genome in tuned_seeds.values():
        add(seed_genome)
    seed_list = list(tuned_seeds.values())
    attempts = 0
    while len(rules) < rule_count and attempts < rule_count * 20:
        attempts += 1
        child = copy.deepcopy(random.choice(seed_list))
        child.key = next_key
        next_key += 1
        for _ in range(random.randint(1, max_mutations)):
            child.mutate(config.genome_config)
        add(child)
    return rules


def fitness_dictionary(genome, score: RuleScore, standardization: FamilyStandardization) -> Dict:
    """Targets for the VAE's fitness head: the standardized objectives and the complexity of the rule."""
    return {
        FinalValidationLoss: standardized_objective(score, "final_validation", standardization),
        TrainingLossArea: standardized_objective(score, "training_area", standardization),
        RuleComplexity: float(rule_complexity(genome)),
    }


def build_vae(
    latent_dimension: int,
    learning_rate: float,
    gdn_layers: int = 2,
    edge_decoder: str = "pairwise",
    feed_node_types: bool = True,
):
    """Build the VAE with the layer sizes population.GuidedPopulation uses."""
    register_update_rule_vocabulary()
    attribute_names = sorted(set(WEIGHT_ATTRIBUTE_NAMES) | set(COMPUTING_ATTRIBUTE_NAMES))
    shared_attribute_vocabulary = SharedAttributeVocab([], 50)
    shared_attribute_vocabulary.set_allowed_names(set(attribute_names))
    # Registered here, before the optimizer exists: the vocabulary replaces its embedding when it grows.
    shared_attribute_vocabulary.add_names(attribute_names)
    attribute_encoder = NodeAttributeDeepSetEncoder(
        shared_attribute_vocabulary, encoder_hdim=10, aggregator_hdim=20, out_dim=20, max_value_dim=4
    )
    node_type_count = len(genes.NODE_TYPE_OPTIONS)
    graph_encoder = GraphEncoder(node_type_count, attribute_encoder, latent_dim=latent_dimension, hidden_dims=[32, 32])
    # Output pins are nodes of their own type (see update_rule_vae_bridge), so the decoder is told about the
    # input pins only; its own output-pin rule would put the outputs before the hidden nodes.
    decoder = GraphDecoder(
        node_type_count,
        latent_dimension,
        shared_attribute_vocabulary,
        min_pin_nodes=len(INPUT_NAMES),
        required_input_count=len(INPUT_NAMES),
        required_output_slots=None,
        min_nodes=SMALLEST_NODE_COUNT,
        max_attr_value_dim=4,
        gdn_layers=gdn_layers,
        edge_decoder=edge_decoder,
        feed_node_types=feed_node_types,
    )
    fitness_predictor = FitnessPredictor(
        latent_dim=latent_dimension, hidden_dim=64, fitness_dim=len(OBJECTIVES), icnn_hidden_dims=(64, 32)
    )
    model = SelfCompressingFitnessRegularizedDAGVAE(graph_encoder, decoder, fitness_predictor)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    trainer = OnlineTrainer(model, optimizer, metric_keys=list(OBJECTIVES))
    return model, trainer


def train_vae(trainer, rule_count: int, epochs: int, batch_size: int, kl_weight: float, prune: bool) -> int:
    """Train for ``epochs`` passes over the rules and return the number of optimizer steps taken.

    Unless ``prune`` is set, no latent dimension is removed: the trainer prunes when the total loss has
    fallen by a tenth, which the fitness term brings about long before any graph is reconstructed.
    """
    active_dimensions = int(trainer.model.graph_latent_mask.sum().item())
    trainer.train(
        epochs=epochs,
        batch_size=batch_size,
        kl_weight=kl_weight,
        min_active_dims=5 if prune else active_dimensions,
        verbose=False,
    )
    return epochs * math.ceil(rule_count / batch_size)


@torch.no_grad()
def encode_rules(model, rules: Sequence) -> torch.Tensor:
    """Latent mean of every rule, one row per rule."""
    model.eval()
    latent_means = []
    for genome in rules:
        graph = genome_to_graph_data(genome)
        batch_vector = torch.zeros(graph.node_types.numel(), dtype=torch.long)
        mean, _ = model.encode(graph.node_types, graph.edge_index, [graph.node_attributes], batch_vector, num_graphs=1)
        latent_means.append(mean[0] * model.graph_latent_mask)
    return torch.stack(latent_means)


@torch.no_grad()
def teacher_forced_summary(model, rules: Sequence) -> Dict:
    """Share of teacher-forced decisions that are right when every rule is decoded from its latent mean.

    ``rules_with_every_structure_decision_right`` counts the rules whose stop, node type and edge decisions
    are all right; thresholded decoding returns the nodes and edges of exactly those rules.
    """
    latents = encode_rules(model, rules)
    total_counts: Dict[str, float] = {}
    rules_with_every_structure_decision_right = 0
    model.decoder.train()  # the decoder reads its targets in training mode only
    try:
        for genome, latent in zip(rules, latents):
            graph = genome_to_graph_data(genome)
            batch_vector = torch.zeros(graph.node_types.numel(), dtype=torch.long)
            node_attributes = [graph.node_attributes]
            decoded = model.decode(
                latent.unsqueeze(0),
                teacher_attr_targets=build_teacher_attr_targets(node_attributes, None, model.shared_attr_vocab),
                teacher_attr_value_targets=build_teacher_attr_value_targets(
                    node_attributes, None, model.shared_attr_vocab, max_value_dim=model.max_value_dim
                ),
                teacher_adj_targets=build_teacher_adj_targets(
                    graph.edge_index, batch_vector, [len(graph.node_attributes)]
                ),
                teacher_node_types=[graph.node_types],
                sample=False,  # thresholds, as teacher forcing decides by them; draws would move torch's generator
            )
            counts = decoded[1] if isinstance(decoded, tuple) else {}
            for key, value in counts.items():
                if isinstance(value, (int, float)):
                    total_counts[key] = total_counts.get(key, 0.0) + float(value)
            rules_with_every_structure_decision_right += int(
                counts.get("stop_correct", 0) == counts.get("node_tokens", -1)
                and counts.get("node_type_correct", 0) == counts.get("node_type_tokens", -1)
                and counts.get("edge_correct", 0) == counts.get("edge_tokens", -1)
            )
    finally:
        model.decoder.eval()
    summary: Dict = {
        "rules": len(rules),
        "rules_with_every_structure_decision_right": rules_with_every_structure_decision_right,
    }
    for name, rate in teacher_forced_decision_rates(total_counts).items():
        summary[name] = None if math.isnan(rate) else rate
    return summary


@torch.no_grad()
def decode_latents(
    model,
    latents: torch.Tensor,
    genome_config,
    first_genome_key: int,
    sample: bool = False,
    max_nodes: Optional[int] = None,
) -> Tuple[List, List[Optional[int]]]:
    """Decode each latent row to a genome, or ``None`` when the graph cannot be read as an update rule.

    Returns the genomes and, for each, the number of repairs the reading needed (``None`` when unreadable).
    With ``sample`` False the decoder takes every stop and edge decision by its probability, so a latent
    always gives the same rule.
    """
    model.eval()
    genomes, repair_counts = [], []
    for row_index in range(latents.size(0)):
        decoded = model.decode(latents[row_index : row_index + 1], sample=sample, max_nodes=max_nodes)
        decoded_graphs = decoded[0] if isinstance(decoded, tuple) else decoded
        graph = decoded_graphs[0]
        try:
            genome, report = graph_to_genome(
                graph["node_types"],
                graph["edge_index"],
                graph["node_attributes"],
                genome_config,
                genome_key=first_genome_key + row_index,
                first_hidden_key=1_000_000 + 1_000 * row_index,
            )
        except (UndecodableGraphError, ValueError, KeyError):
            genomes.append(None)
            repair_counts.append(None)
            continue
        genomes.append(genome)
        repair_counts.append(sum(report.repairs.values()))
    return genomes, repair_counts


def _score_readable(genomes: Sequence, evaluator: RuleEvaluator) -> List[Optional[RuleScore]]:
    readable = [genome for genome in genomes if genome is not None]
    scores = iter(evaluator.score_many(readable))
    return [None if genome is None else next(scores) for genome in genomes]


def reconstruction_summary(
    originals: Sequence,
    decoded: Sequence,
    repair_counts: Sequence[Optional[int]],
    evaluator: RuleEvaluator,
    selection_objective: str,
    standardization: FamilyStandardization,
) -> Dict:
    """Compare rules with what was decoded from their own latent means."""
    original_scores = evaluator.score_many(list(originals))
    decoded_scores = _score_readable(decoded, evaluator)
    readable = same_structure = same_structure_without_repairs = same_constants = 0
    decoded_valid = original_valid = 0
    value_differences = []
    for original, genome, repairs, original_score, decoded_score in zip(
        originals, decoded, repair_counts, original_scores, decoded_scores
    ):
        original_valid += int(original_score.valid)
        if genome is None:
            continue
        readable += 1
        has_same_structure = structure_form(genome) == structure_form(original)
        same_structure += int(has_same_structure)
        same_structure_without_repairs += int(has_same_structure and repairs == 0)
        same_constants += int(canonical_form(genome, 1) == canonical_form(original, 1))
        decoded_valid += int(decoded_score.valid)
        if original_score.valid and decoded_score.valid:
            value_differences.append(
                abs(
                    standardized_objective(decoded_score, selection_objective, standardization)
                    - standardized_objective(original_score, selection_objective, standardization)
                )
            )
    readable_repairs = [count for count in repair_counts if count is not None]
    return {
        "rules": len(originals),
        "readable_as_update_rule": readable,
        "same_structure_ignoring_constants": same_structure,
        "same_structure_without_repairs": same_structure_without_repairs,
        "same_constants_to_one_decimal": same_constants,
        "mean_repairs_per_readable_graph": float(np.mean(readable_repairs)) if readable_repairs else None,
        "valid_originals": original_valid,
        "valid_decoded_rules": decoded_valid,
        "median_absolute_difference_of_the_objective": (
            float(np.median(value_differences)) if value_differences else None
        ),
    }


def summarize_proposals(
    name: str,
    genomes: Sequence,
    evaluator: RuleEvaluator,
    selection_objective: str,
    standardization: FamilyStandardization,
    known_structures: set,
    best_parent_value: float,
) -> Dict:
    """Score proposals and count how many are valid, have a new structure and beat the best parent.

    ``evaluator`` holds the comparison problems, on which ``best_parent_value`` was measured too.
    """
    scores = _score_readable(genomes, evaluator)
    valid_values, new_valid_structures, better_than_best_parent = [], set(), 0
    for genome, score in zip(genomes, scores):
        if genome is None or not score.valid:
            continue
        value = standardized_objective(score, selection_objective, standardization)
        valid_values.append(value)
        structure = structure_form(genome)
        if structure not in known_structures:
            new_valid_structures.add(structure)
        better_than_best_parent += int(value < best_parent_value)
    summary = {
        "proposed": len(genomes),
        "readable_as_update_rule": sum(genome is not None for genome in genomes),
        "valid_optimizers": len(valid_values),
        "distinct_new_valid_structures": len(new_valid_structures),
        "better_than_best_parent": better_than_best_parent,
        "best_value": min(valid_values) if valid_values else None,
        "median_value": float(np.median(valid_values)) if valid_values else None,
    }
    logger.info("%s: %s", name, summary)
    return summary


def mutation_children_by_change(parents: Sequence, children: Sequence, child_scores: Sequence[RuleScore]) -> Dict:
    """Split one-mutation children by what the mutation changed, with the valid count of each part.

    A child that computes what its parent computes is valid whenever the parent is; the split shows how much
    of the mutation baseline's valid count is of that kind.
    """
    split = {
        change: {"children": 0, "valid": 0}
        for change in ("identical_to_parent", "constants_changed", "structure_changed")
    }
    for parent, child, score in zip(parents, children, child_scores):
        if canonical_form(child) == canonical_form(parent):
            change = "identical_to_parent"
        elif structure_form(child) == structure_form(parent):
            change = "constants_changed"
        else:
            change = "structure_changed"
        split[change]["children"] += 1
        split[change]["valid"] += int(score.valid)
    return split


def hand_counted_features(genome) -> List[float]:
    """Six graph statistics for the reference regression."""
    required = required_node_keys(genome)
    connections = [key for key in enabled_connections(genome) if key[1] in required]
    weights = [abs(genome.connections[key].weight) for key in connections] or [1.0]
    into_update = [abs(genome.connections[key].weight) for key in connections if key[1] == 0] or [1e-12]
    return [
        float(len(required)),
        float(len(connections)),
        float(np.mean(np.log10(np.clip(weights, 1e-12, None)))),
        float(np.log10(max(max(into_update), 1e-12))),
        float(sum(1 for key in required if genome.nodes[key].activation in ("sqrt", "reciprocal"))),
        float(sum(1 for key in connections if key[0] == -1)),  # edges that read the gradient
    ]


def _rank_correlation(predicted: Sequence[float], actual: Sequence[float]) -> Optional[float]:
    if len(predicted) < 3 or len(set(predicted)) < 2 or len(set(actual)) < 2:
        return None
    return float(spearmanr(predicted, actual).statistic)


def rank_correlation_with_interval(predicted: Sequence[float], actual: Sequence[float], random_seed: int) -> Dict:
    """Spearman correlation with a 95% percentile bootstrap interval over the rules."""
    predicted_array, actual_array = np.asarray(predicted, dtype=float), np.asarray(actual, dtype=float)
    generator = np.random.default_rng(random_seed)
    resampled = []
    for _ in range(BOOTSTRAP_RESAMPLES if len(predicted_array) >= 3 else 0):
        indices = generator.integers(0, len(predicted_array), len(predicted_array))
        correlation = _rank_correlation(predicted_array[indices].tolist(), actual_array[indices].tolist())
        if correlation is not None:
            resampled.append(correlation)
    return {
        "rules": int(len(predicted_array)),
        "spearman": _rank_correlation(predicted_array.tolist(), actual_array.tolist()),
        "interval_95": [float(value) for value in np.percentile(resampled, [2.5, 97.5])] if resampled else None,
    }


def ridge_predictions(train_rules, train_targets, test_rules) -> List[float]:
    """Predictions for ``test_rules`` of a ridge regression on ``hand_counted_features``."""
    train_matrix = np.array([hand_counted_features(genome) for genome in train_rules])
    test_matrix = np.array([hand_counted_features(genome) for genome in test_rules])
    mean, scale = train_matrix.mean(axis=0), train_matrix.std(axis=0) + 1e-9
    train_matrix, test_matrix = (train_matrix - mean) / scale, (test_matrix - mean) / scale
    target_mean = float(np.mean(train_targets))
    coefficients = np.linalg.solve(
        train_matrix.T @ train_matrix + 1.0 * np.eye(train_matrix.shape[1]),
        train_matrix.T @ (np.array(train_targets) - target_mean),
    )
    return (test_matrix @ coefficients + target_mean).tolist()


def ridge_over_random_splits(rules: Sequence, targets: Sequence[float], test_size: int, random_seed: int) -> Dict:
    """Spearman correlation of the ridge reference over ``RIDGE_SPLIT_COUNT`` random splits of the rules.

    The VAE is trained once, on one split; this shows how much a single split moves the reference.
    """
    generator = random.Random(random_seed)
    correlations = []
    for _ in range(RIDGE_SPLIT_COUNT):
        order = list(range(len(rules)))
        generator.shuffle(order)
        test_indices, train_indices = order[:test_size], order[test_size:]
        correlation = _rank_correlation(
            ridge_predictions(
                [rules[index] for index in train_indices],
                [targets[index] for index in train_indices],
                [rules[index] for index in test_indices],
            ),
            [targets[index] for index in test_indices],
        )
        if correlation is not None:
            correlations.append(correlation)
    if not correlations:
        return {"splits": 0, "mean": None, "smallest": None, "largest": None}
    return {
        "splits": len(correlations),
        "mean": float(np.mean(correlations)),
        "smallest": float(min(correlations)),
        "largest": float(max(correlations)),
    }


def latent_separation(latents: torch.Tensor, names: Sequence[str]) -> Dict:
    """How far the latent of each rule lies from the latent of the rule nearest to it.

    The decoder reads nothing but the latent, so it can return two rules as two rules only if their latents
    differ. Distances are given as a fraction of the median distance between two rules: a value near zero
    means that the encoder gives two rules almost the same latent, and the decoder then returns one rule for
    both.
    """
    rule_count = int(latents.size(0))
    if rule_count < 2:
        return {"rules": rule_count}
    distances = torch.cdist(latents.double(), latents.double())
    is_another_rule = ~torch.eye(rule_count, dtype=torch.bool)
    median_distance = float(distances[is_another_rule].median())
    unit = median_distance if median_distance > 0.0 else 1.0
    distances = distances.masked_fill(~is_another_rule, float("inf"))
    nearest_distances, nearest_indices = distances.min(dim=1)
    relative_distances = (nearest_distances / unit).tolist()
    rule_with_nearest_neighbour = int(nearest_distances.argmin())
    return {
        "rules": rule_count,
        "median_distance_between_two_rules": median_distance,
        "smallest_distance_relative_to_median": min(relative_distances),
        "median_nearest_distance_relative_to_median": float(np.median(relative_distances)),
        "closest_pair": [names[rule_with_nearest_neighbour], names[int(nearest_indices[rule_with_nearest_neighbour])]],
        "nearest_rule": {
            names[rule_index]: {
                "rule": names[int(nearest_indices[rule_index])],
                "distance_relative_to_median": relative_distances[rule_index],
            }
            for rule_index in range(rule_count)
        },
    }


def node_budget(rules: Sequence) -> int:
    """Largest number of nodes to decode: twice the node count of the largest of ``rules``."""
    return 2 * max(int(genome_to_graph_data(genome).node_types.numel()) for genome in rules)


def run_memorization_check(args, config) -> Dict:
    """Train on the first ``args.memorize`` seed rules alone and report whether decoding returns them."""
    seed_genomes = build_seed_genomes(config.genome_config)
    names = list(SEED_RULES)[: args.memorize]
    rules = [seed_genomes[name] for name in names]
    problems = make_problem_suite(args.task_families, args.meta_train_tasks, META_TRAIN_SEED_BASE + args.random_seed)
    with RuleEvaluator(problems, args.steps, args.workers) as evaluator:
        standardization = tune_seeds(config.genome_config, evaluator, args.selection_objective).standardization
        scores = evaluator.score_many(rules)
        model, trainer = build_vae(
            args.latent_dimension, args.learning_rate, args.gdn_layers, args.edge_decoder, args.feed_node_types
        )
        trainer.add_data(
            [genome_to_graph_data(genome) for genome in rules],
            [fitness_dictionary(genome, score, standardization) for genome, score in zip(rules, scores)],
            invalid_flags=[not score.valid for score in scores],
        )
        history, epochs_done, optimizer_steps = [], 0, 0
        training_start = time.perf_counter()
        while epochs_done < args.epochs:
            epochs_now = min(args.check_every, args.epochs - epochs_done)
            optimizer_steps += train_vae(
                trainer, len(rules), epochs_now, args.batch_size, args.kl_weight, args.prune_latent_dimensions
            )
            epochs_done += epochs_now
            entry = {
                "epochs": epochs_done,
                "optimizer_steps": optimizer_steps,
                "seconds": time.perf_counter() - training_start,
                **teacher_forced_summary(model, rules),
            }
            history.append(entry)
            logger.info("memorization: %s", entry)
            values_are_close = (entry["attribute_value_close"] or 0.0) >= 1.0
            if entry["rules_with_every_structure_decision_right"] == len(rules) and values_are_close:
                break
        latents = encode_rules(model, rules)
        decoded, repair_counts = decode_latents(
            model,
            latents,
            config.genome_config,
            first_genome_key=500_000,
            max_nodes=node_budget(rules),
        )
        reconstruction = reconstruction_summary(
            rules, decoded, repair_counts, evaluator, args.selection_objective, standardization
        )
    summary = {
        "arguments": vars(args),
        "rules": names,
        "optimizer_steps": optimizer_steps,
        "seconds_training_the_vae": time.perf_counter() - training_start,
        "history": history,
        "reconstruction": reconstruction,
        "rules_with_the_same_structure_after_decoding": [
            name
            for name, original, genome in zip(names, rules, decoded)
            if genome is not None and structure_form(genome) == structure_form(original)
        ],
        "latent_separation": latent_separation(latents, names),
        "decoded_rules": {
            name: None if genome is None else describe_update_rule(genome) for name, genome in zip(names, decoded)
        },
        "every_rule_came_back_without_repairs": reconstruction["same_structure_without_repairs"] == len(rules),
    }
    return summary


def run_evaluation(args, config) -> Dict:
    """Score rules, train the VAE on 80% of them and measure training, reconstruction, prediction and proposals."""
    objective = args.selection_objective
    scoring_problems = make_problem_suite(
        args.task_families, args.meta_train_tasks, META_TRAIN_SEED_BASE + args.random_seed
    )
    comparison_problems = make_problem_suite(
        args.task_families, args.meta_train_tasks, SELECTION_SEED_BASE + args.random_seed
    )
    with RuleEvaluator(scoring_problems, args.steps, args.workers) as evaluator, RuleEvaluator(
        comparison_problems, args.steps, args.workers
    ) as comparison_evaluator:
        seed_tuning = tune_seeds(config.genome_config, evaluator, objective)
        standardization = seed_tuning.standardization

        scoring_start = time.perf_counter()
        rules = build_rules(config, seed_tuning.tuned_seeds, args.rules, args.max_mutations)
        scores = evaluator.score_many(rules)
        scoring_seconds = time.perf_counter() - scoring_start
        values = [standardized_objective(score, objective, standardization) for score in scores]
        valid_count = sum(score.valid for score in scores)
        logger.info("scored %d distinct rules in %.0f s (%d valid)", len(rules), scoring_seconds, valid_count)

        order = list(range(len(rules)))
        random.shuffle(order)
        test_size = max(1, len(order) // 5)
        test_indices, train_indices = order[:test_size], order[test_size:]
        train_rules = [rules[index] for index in train_indices]
        test_rules = [rules[index] for index in test_indices]
        train_scores = [scores[index] for index in train_indices]
        test_scores = [scores[index] for index in test_indices]
        train_values = [values[index] for index in train_indices]
        test_values = [values[index] for index in test_indices]

        model, trainer = build_vae(
            args.latent_dimension, args.learning_rate, args.gdn_layers, args.edge_decoder, args.feed_node_types
        )
        trainer.add_data(
            [genome_to_graph_data(genome) for genome in train_rules],
            [fitness_dictionary(genome, score, standardization) for genome, score in zip(train_rules, train_scores)],
            invalid_flags=[not score.valid for score in train_scores],
        )
        training_start = time.perf_counter()
        optimizer_steps = train_vae(
            trainer, len(train_rules), args.epochs, args.batch_size, args.kl_weight, args.prune_latent_dimensions
        )
        training_seconds = time.perf_counter() - training_start
        final_loss_terms = [float(value) for value in trainer.loss_history[-1]] if trainer.loss_history else []
        logger.info(
            "trained the VAE for %d epochs (%d optimizer steps) in %.0f s; last loss terms %s",
            args.epochs,
            optimizer_steps,
            training_seconds,
            final_loss_terms,
        )

        # 1. Training
        reconstruction_train_rules = train_rules[:LARGEST_RECONSTRUCTION_SAMPLE]
        teacher_forced = {
            "train": teacher_forced_summary(model, reconstruction_train_rules),
            "test": teacher_forced_summary(model, test_rules),
        }
        logger.info("teacher-forced decisions: %s", teacher_forced)

        # 2. Reconstruction
        train_latents = encode_rules(model, train_rules)
        test_latents = encode_rules(model, test_rules)
        largest_decoded_graph = args.max_decoded_nodes or node_budget(train_rules)
        reconstruction = {}
        for split_name, split_rules, split_latents in (
            ("train", reconstruction_train_rules, train_latents[:LARGEST_RECONSTRUCTION_SAMPLE]),
            ("test", test_rules, test_latents),
        ):
            decoded, repair_counts = decode_latents(
                model, split_latents, config.genome_config, first_genome_key=500_000, max_nodes=largest_decoded_graph
            )
            reconstruction[split_name] = reconstruction_summary(
                split_rules, decoded, repair_counts, evaluator, objective, standardization
            )
        logger.info("reconstruction: %s", reconstruction)

        # 3. Prediction
        metric_index = trainer.sorted_metrics.index(METRIC_BY_OBJECTIVE[objective])
        with torch.no_grad():
            predicted_test_values = model.fitness_predictor(test_latents)[0][:, metric_index].tolist()
            predicted_train_values = model.fitness_predictor(train_latents)[0][:, metric_index].tolist()
        ridge_test_values = ridge_predictions(train_rules, train_values, test_rules)
        valid_test = [index for index, score in enumerate(test_scores) if score.valid]

        def on_valid_test_rules(predictions: Sequence[float]) -> Dict:
            return rank_correlation_with_interval(
                [predictions[index] for index in valid_test],
                [test_values[index] for index in valid_test],
                args.random_seed,
            )

        prediction = {
            "latent_fitness_head": {
                "train_rules": _rank_correlation(predicted_train_values, train_values),
                "test_rules": rank_correlation_with_interval(predicted_test_values, test_values, args.random_seed),
                "valid_test_rules": on_valid_test_rules(predicted_test_values),
            },
            "ridge_on_six_graph_features": {
                "test_rules": rank_correlation_with_interval(ridge_test_values, test_values, args.random_seed),
                "valid_test_rules": on_valid_test_rules(ridge_test_values),
                "test_rules_over_random_splits": ridge_over_random_splits(rules, values, test_size, args.random_seed),
            },
        }
        logger.info("prediction: %s", prediction)

        # 4. Proposal
        known_structures = {structure_form(genome) for genome in rules}
        valid_train = [index for index, score in enumerate(train_scores) if score.valid]
        valid_train.sort(key=lambda index: train_values[index])
        parent_indices = valid_train[: args.parents]
        proposal: Dict = {"parents": len(parent_indices)}
        if parent_indices:
            parents = [train_rules[index] for index in parent_indices]
            parent_comparison_scores = comparison_evaluator.score_many(parents)
            parent_comparison_values = [
                standardized_objective(score, objective, standardization)
                for score in parent_comparison_scores
                if score.valid
            ]
            best_parent_value = min(parent_comparison_values) if parent_comparison_values else float("-inf")
            proposal["parents_valid_on_comparison_problems"] = len(parent_comparison_values)
            proposal["best_parent_value_on_comparison_problems"] = (
                best_parent_value if parent_comparison_values else None
            )
            parent_latents = train_latents[parent_indices]
            latent_scale = train_latents.std(dim=0).clamp_min(1e-6) if len(train_rules) > 1 else torch.ones(1)
            proposals_per_parent = max(1, args.proposals // len(parent_indices))
            proposal_count = proposals_per_parent * len(parent_indices)

            perturbed_latents = parent_latents.repeat_interleave(proposals_per_parent, dim=0)
            perturbed_latents = perturbed_latents + 0.5 * latent_scale * torch.randn_like(perturbed_latents)

            descended_latents = parent_latents.repeat_interleave(proposals_per_parent, dim=0).clone()
            descended_latents = descended_latents + 0.25 * latent_scale * torch.randn_like(descended_latents)
            descended_latents.requires_grad_(True)
            for _ in range(20):
                predicted_value = model.fitness_predictor(descended_latents)[0][:, metric_index].sum()
                (latent_gradient,) = torch.autograd.grad(predicted_value, descended_latents)
                with torch.no_grad():
                    step_direction = latent_gradient / latent_gradient.norm(dim=1, keepdim=True).clamp_min(1e-12)
                    descended_latents -= 0.05 * latent_scale.norm() * step_direction
            descended_latents = descended_latents.detach() * model.graph_latent_mask

            sampled_latents = torch.randn(proposal_count, train_latents.size(1)) * latent_scale + train_latents.mean(
                dim=0
            )

            mutation_parents, mutation_children = [], []
            for parent in parents:
                for _ in range(proposals_per_parent):
                    child = copy.deepcopy(parent)
                    child.key = 900_000 + len(mutation_children)
                    child.mutate(config.genome_config)
                    mutation_parents.append(parent)
                    mutation_children.append(child)

            for name, latents, sample in (
                ("decoded_from_parent_latents", parent_latents, False),
                ("decoded_from_perturbed_parent_latents", perturbed_latents, args.sample_decoding),
                ("decoded_after_descent_on_predicted_value", descended_latents, args.sample_decoding),
                ("decoded_from_samples_around_the_training_latents", sampled_latents, args.sample_decoding),
            ):
                decoded, _ = decode_latents(
                    model,
                    latents,
                    config.genome_config,
                    first_genome_key=600_000,
                    sample=sample,
                    max_nodes=largest_decoded_graph,
                )
                proposal[name] = summarize_proposals(
                    name, decoded, comparison_evaluator, objective, standardization, known_structures, best_parent_value
                )
            mutation_name = "one_mutation_children_of_the_same_parents"
            proposal[mutation_name] = summarize_proposals(
                mutation_name,
                mutation_children,
                comparison_evaluator,
                objective,
                standardization,
                known_structures,
                best_parent_value,
            )
            proposal[mutation_name]["by_change"] = mutation_children_by_change(
                mutation_parents, mutation_children, comparison_evaluator.score_many(mutation_children)
            )

    return {
        "arguments": vars(args),
        "rules": {"total": len(rules), "valid": valid_count, "train": len(train_rules), "test": len(test_rules)},
        "optimizer_steps": optimizer_steps,
        "seconds": {"scoring_all_rules": scoring_seconds, "training_the_vae": training_seconds},
        "active_latent_dimensions": int(model.graph_latent_mask.sum().item()),
        "final_loss_terms": final_loss_terms,
        "teacher_forced_decisions": teacher_forced,
        "reconstruction": reconstruction,
        "latent_separation_of_training_rules": {
            name: value
            for name, value in latent_separation(
                train_latents, [f"training rule {rule_index}" for rule_index in range(len(train_rules))]
            ).items()
            if name != "nearest_rule"
        },
        "prediction": prediction,
        "proposal": proposal,
    }


def main(argv: Optional[Sequence[str]] = None) -> Dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", default="neat-config-update-rules")
    parser.add_argument("--rules", type=int, default=120, help="Scored rules; a fifth of them is held out.")
    parser.add_argument("--max-mutations", type=int, default=4)
    parser.add_argument("--steps", type=int, default=30, help="Training steps per problem when a rule is scored.")
    parser.add_argument(
        "--task-families", nargs="+", choices=sorted(PROBLEM_FAMILIES), default=list(DEFAULT_TRAINING_FAMILIES)
    )
    parser.add_argument("--meta-train-tasks", type=int, default=8, help="Problems per family.")
    parser.add_argument("--selection-objective", choices=sorted(METRIC_BY_OBJECTIVE), default="final_validation")
    parser.add_argument("--epochs", type=int, default=300, help="Passes of the VAE over its training rules.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Graphs per optimizer step. The decoder handles one graph at a time, so a small batch gives more"
        " optimizer steps in the same time.",
    )
    parser.add_argument("--latent-dimension", type=int, default=16)
    parser.add_argument("--kl-weight", type=float, default=0.01)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--gdn-layers", type=int, default=2, help="Refinement layers of the decoder.")
    parser.add_argument(
        "--edge-decoder",
        choices=EDGE_DECODERS,
        default="pairwise",
        help="How the decoder decides the edges into a new node (see GraphDecoder).",
    )
    parser.add_argument(
        "--feed-node-types",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Give the decoder's node GRU the type of the node before and the latent (see GraphDecoder).",
    )
    parser.add_argument("--prune-latent-dimensions", action="store_true", help="Let the trainer remove dimensions.")
    parser.add_argument("--proposals", type=int, default=100)
    parser.add_argument("--parents", type=int, default=20)
    parser.add_argument(
        "--sample-decoding",
        action="store_true",
        help="Draw the stop and edge decisions of proposals instead of taking them by their probability.",
    )
    parser.add_argument(
        "--max-decoded-nodes",
        type=int,
        default=None,
        help="Largest decoded graph; default: twice the node count of the largest training graph.",
    )
    parser.add_argument(
        "--memorize",
        type=int,
        default=0,
        help="Only train on the first N seed rules and report whether decoding returns them.",
    )
    parser.add_argument("--check-every", type=int, default=50, help="With --memorize: epochs between two checks.")
    parser.add_argument("--workers", type=int, default=1, help="Worker processes that score rules.")
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--output-dir", default="artifacts/latent_guidance")
    args = parser.parse_args(argv)
    if not 0 <= args.memorize <= len(SEED_RULES):
        parser.error(f"--memorize takes a number of seed rules between 0 and {len(SEED_RULES)}")
    if args.batch_size < 1 or args.epochs < 1 or args.check_every < 1:
        parser.error("--batch-size, --epochs and --check-every must be at least 1")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    os.makedirs(args.output_dir, exist_ok=True)

    config = neat.Config(
        UpdateRuleGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        repository_file(args.config_file),
    )
    if args.memorize:
        summary, file_name = run_memorization_check(args, config), "memorization.json"
    else:
        summary, file_name = run_evaluation(args, config), "summary.json"
    with open(os.path.join(args.output_dir, file_name), "w") as summary_file:
        json.dump(summary, summary_file, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    main()
