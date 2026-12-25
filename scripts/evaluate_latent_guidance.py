"""Measure what the graph VAE adds to the update-rule search, against mutation as the baseline.

The script does not change the search; it answers four questions on one data set of scored rules:

1. Prediction. Trained on 80% of the rules, how well does the latent fitness head rank the other 20% by
   training-loss area (Spearman correlation)? A ridge regression on six hand-counted graph features is the
   reference a learned latent has to beat.
2. Reconstruction. Decoded from its own latent mean, how often does a rule come back as a graph that
   executes, and how often with the same structure?
3. Proposal. How often is a rule decoded from (a) a perturbed latent of a good rule, (b) a latent moved
   downhill on the predicted training-loss area and (c) a sample from the prior, a valid optimizer, and how
   good is the best one? The baseline is the same number of one-mutation children of the same parents.
4. Cost. Seconds spent training the VAE against seconds spent scoring rules.

Rules are scored as in evolve_update_rules.py. Run from the repository root:

    python scripts/evaluate_latent_guidance.py --rules 600 --epochs 60 --output-dir artifacts/latent_guidance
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
from typing import Dict, List, Sequence

import neat
import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import genes  # noqa: E402
from evolve_update_rules import (  # noqa: E402
    OBJECTIVES,
    FinalValidationLoss,
    RuleComplexity,
    TrainingLossArea,
    make_problems,
    score_rule,
    structure_signature,
    tune_seed_learning_rates,
)
from search_space_compression import (  # noqa: E402
    FitnessPredictor,
    GraphDecoder,
    GraphEncoder,
    NodeAttributeDeepSetEncoder,
    OnlineTrainer,
    SelfCompressingFitnessRegularizedDAGVAE,
    SharedAttributeVocab,
)
from update_rule_graph import INPUT_NAMES, UpdateRuleGenome, rule_complexity  # noqa: E402
from update_rule_vae_bridge import (  # noqa: E402
    COMPUTING_ATTRIBUTE_NAMES,
    WEIGHT_ATTRIBUTE_NAMES,
    UndecodableGraphError,
    canonical_form,
    genome_to_graph_data,
    graph_to_genome,
    register_update_rule_vocabulary,
)

logger = logging.getLogger("evaluate_latent_guidance")


def build_scored_rules(config, tuned_seeds, problems, steps: int, rule_count: int, max_mutations: int):
    """Return distinct rules (tuned seeds and their mutated descendants) with their scores."""
    rules, scores, seen_forms = [], [], set()
    next_key = 10_000

    def add(genome) -> None:
        form = canonical_form(genome)
        if form in seen_forms:
            return
        seen_forms.add(form)
        rules.append(genome)
        scores.append(score_rule(genome, config.genome_config, problems, steps))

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
    return rules, scores


def fitness_dictionary(genome, score) -> Dict:
    """Targets for the VAE's fitness head: loss ratios (1 = no progress, 0 = perfect) and complexity."""
    return {
        FinalValidationLoss: math.exp(score.final_validation_log_ratio),
        TrainingLossArea: math.exp(score.training_area_log_ratio),
        RuleComplexity: float(rule_complexity(genome)),
    }


def build_vae(latent_dimension: int, learning_rate: float):
    """Build the VAE with the layer sizes population.GuidedPopulation uses."""
    register_update_rule_vocabulary()
    shared_attribute_vocabulary = SharedAttributeVocab([], 50)
    shared_attribute_vocabulary.set_allowed_names(set(WEIGHT_ATTRIBUTE_NAMES) | set(COMPUTING_ATTRIBUTE_NAMES))
    attribute_encoder = NodeAttributeDeepSetEncoder(
        shared_attribute_vocabulary, encoder_hdim=10, aggregator_hdim=20, out_dim=20, max_value_dim=4
    )
    node_type_count = len(genes.NODE_TYPE_OPTIONS)
    graph_encoder = GraphEncoder(node_type_count, attribute_encoder, latent_dim=latent_dimension, hidden_dims=[32, 32])
    # Output pins are marked by the "output_slot" attribute (see update_rule_vae_bridge), so the decoder is
    # told about the input pins only; its own output-pin rule would put outputs before the hidden nodes.
    decoder = GraphDecoder(
        node_type_count,
        latent_dimension,
        shared_attribute_vocabulary,
        min_pin_nodes=len(INPUT_NAMES) + 1,
        required_input_count=len(INPUT_NAMES),
        required_output_slots=None,
        max_attr_value_dim=4,
    )
    fitness_predictor = FitnessPredictor(
        latent_dim=latent_dimension, hidden_dim=64, fitness_dim=len(OBJECTIVES), icnn_hidden_dims=(64, 32)
    )
    model = SelfCompressingFitnessRegularizedDAGVAE(graph_encoder, decoder, fitness_predictor)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    trainer = OnlineTrainer(model, optimizer, metric_keys=list(OBJECTIVES))
    return model, trainer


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
def decode_latents(model, latents: torch.Tensor, genome_config, first_genome_key: int):
    """Decode each latent row to a genome, or ``None`` when the graph cannot be read as an update rule."""
    model.eval()
    genomes, repair_counts = [], []
    for row_index in range(latents.size(0)):
        decoded = model.decode(latents[row_index : row_index + 1])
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


def summarize_proposals(name, genomes, genome_config, problems, steps, known_signatures, reference_area) -> Dict:
    """Score decoded or mutated proposals and count how many are valid, new and better than the reference."""
    proposed = len(genomes)
    readable = [genome for genome in genomes if genome is not None]
    valid_areas, new_valid_structures, better_than_reference = [], set(), 0
    for genome in readable:
        try:
            score = score_rule(genome, genome_config, problems, steps)
        except Exception as error:  # a decoded graph may hold a cycle-free but unusable structure
            logger.debug("proposal failed to score: %s", error)
            continue
        if not score.valid:
            continue
        valid_areas.append(score.training_area_log_ratio)
        signature = structure_signature(genome)
        if signature not in known_signatures:
            new_valid_structures.add(signature)
        if score.training_area_log_ratio < reference_area:
            better_than_reference += 1
    summary = {
        "proposed": proposed,
        "readable_as_update_rule": len(readable),
        "valid_optimizers": len(valid_areas),
        "distinct_new_valid_structures": len(new_valid_structures),
        "better_than_best_training_rule": better_than_reference,
        "best_training_area_log_ratio": min(valid_areas) if valid_areas else None,
        "median_training_area_log_ratio": float(np.median(valid_areas)) if valid_areas else None,
    }
    logger.info("%s: %s", name, summary)
    return summary


def hand_counted_features(genome) -> List[float]:
    """Six graph statistics for the reference regression."""
    from update_rule_graph import enabled_connections, required_node_keys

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


def ridge_reference(train_rules, train_targets, test_rules, test_targets) -> float:
    """Spearman correlation on the test rules of a ridge regression on ``hand_counted_features``."""
    train_matrix = np.array([hand_counted_features(genome) for genome in train_rules])
    test_matrix = np.array([hand_counted_features(genome) for genome in test_rules])
    mean, scale = train_matrix.mean(axis=0), train_matrix.std(axis=0) + 1e-9
    train_matrix, test_matrix = (train_matrix - mean) / scale, (test_matrix - mean) / scale
    train_matrix = np.hstack([train_matrix, np.ones((len(train_matrix), 1))])
    test_matrix = np.hstack([test_matrix, np.ones((len(test_matrix), 1))])
    coefficients = np.linalg.solve(
        train_matrix.T @ train_matrix + 1.0 * np.eye(train_matrix.shape[1]), train_matrix.T @ np.array(train_targets)
    )
    return float(spearmanr(test_matrix @ coefficients, test_targets).statistic)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", default="neat-config-update-rules")
    parser.add_argument("--rules", type=int, default=600)
    parser.add_argument("--max-mutations", type=int, default=4)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--meta-train-tasks", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--latent-dimension", type=int, default=16)
    parser.add_argument("--kl-weight", type=float, default=0.01)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--proposals", type=int, default=100)
    parser.add_argument("--parents", type=int, default=20)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--output-dir", default="artifacts/latent_guidance")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    warnings.filterwarnings("ignore")
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    os.makedirs(args.output_dir, exist_ok=True)

    config = neat.Config(
        UpdateRuleGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation, args.config_file
    )
    problems = make_problems(args.meta_train_tasks, random_seed=args.random_seed)
    tuned_seeds, _ = tune_seed_learning_rates(config.genome_config, problems, args.steps, "training_area")

    scoring_start = time.perf_counter()
    rules, scores = build_scored_rules(config, tuned_seeds, problems, args.steps, args.rules, args.max_mutations)
    scoring_seconds = time.perf_counter() - scoring_start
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

    model, trainer = build_vae(args.latent_dimension, args.learning_rate)
    trainer.add_data(
        [genome_to_graph_data(genome) for genome in train_rules],
        [fitness_dictionary(genome, score) for genome, score in zip(train_rules, train_scores)],
        invalid_flags=[not score.valid for score in train_scores],
    )
    training_start = time.perf_counter()
    trainer.train(epochs=args.epochs, batch_size=args.batch_size, kl_weight=args.kl_weight, verbose=False)
    training_seconds = time.perf_counter() - training_start
    final_loss_terms = [float(value) for value in trainer.loss_history[-1]] if trainer.loss_history else []
    logger.info(
        "trained the VAE for %d epochs in %.0f s; last loss terms %s", args.epochs, training_seconds, final_loss_terms
    )

    # 1. Prediction
    area_index = trainer.sorted_metrics.index(TrainingLossArea)
    train_latents = encode_rules(model, train_rules)
    test_latents = encode_rules(model, test_rules)
    with torch.no_grad():
        predicted_test_area = model.fitness_predictor(test_latents)[0][:, area_index].tolist()
        predicted_train_area = model.fitness_predictor(train_latents)[0][:, area_index].tolist()
    actual_test_area = [score.training_area_log_ratio for score in test_scores]
    actual_train_area = [score.training_area_log_ratio for score in train_scores]
    prediction = {
        "test_rules": len(test_rules),
        "latent_fitness_head_spearman_test": float(spearmanr(predicted_test_area, actual_test_area).statistic),
        "latent_fitness_head_spearman_train": float(spearmanr(predicted_train_area, actual_train_area).statistic),
        "ridge_on_six_graph_features_spearman_test": ridge_reference(
            train_rules, actual_train_area, test_rules, actual_test_area
        ),
    }
    logger.info("prediction: %s", prediction)

    # 2. Reconstruction
    def reconstruction_summary(originals, latents) -> Dict:
        decoded, repair_counts = decode_latents(model, latents, config.genome_config, first_genome_key=500_000)
        readable = [genome for genome in decoded if genome is not None]
        same_structure = sum(
            1
            for original, genome in zip(originals, decoded)
            if genome is not None
            and canonical_form(genome, weight_decimals=0)[0] is not None
            and _structure_only(genome) == _structure_only(original)
        )
        return {
            "rules": len(originals),
            "readable_as_update_rule": len(readable),
            "same_structure_ignoring_constants": same_structure,
            "mean_repairs_per_readable_graph": (
                float(np.mean([count for count in repair_counts if count is not None])) if readable else None
            ),
        }

    reconstruction = {
        "train": reconstruction_summary(train_rules[:100], train_latents[:100]),
        "test": reconstruction_summary(test_rules, test_latents),
    }
    logger.info("reconstruction: %s", reconstruction)

    # 3. Proposal
    known_signatures = {structure_signature(genome) for genome in rules}
    valid_train = [index for index, score in enumerate(train_scores) if score.valid]
    valid_train.sort(key=lambda index: train_scores[index].training_area_log_ratio)
    parent_indices = valid_train[: args.parents]
    reference_area = train_scores[parent_indices[0]].training_area_log_ratio
    parent_latents = train_latents[parent_indices]
    latent_scale = train_latents.std(dim=0).clamp_min(1e-6)
    proposals_per_parent = max(1, args.proposals // len(parent_indices))
    proposal_count = proposals_per_parent * len(parent_indices)

    perturbed_latents = parent_latents.repeat_interleave(proposals_per_parent, dim=0)
    perturbed_latents = perturbed_latents + 0.5 * latent_scale * torch.randn_like(perturbed_latents)

    descended_latents = parent_latents.repeat_interleave(proposals_per_parent, dim=0).clone()
    descended_latents = descended_latents + 0.25 * latent_scale * torch.randn_like(descended_latents)
    descended_latents.requires_grad_(True)
    for _ in range(20):
        predicted_area = model.fitness_predictor(descended_latents)[0][:, area_index].sum()
        (latent_gradient,) = torch.autograd.grad(predicted_area, descended_latents)
        with torch.no_grad():
            step_direction = latent_gradient / latent_gradient.norm(dim=1, keepdim=True).clamp_min(1e-12)
            descended_latents -= 0.05 * latent_scale.norm() * step_direction
    descended_latents = descended_latents.detach() * model.graph_latent_mask

    prior_latents = torch.randn(proposal_count, train_latents.size(1)) * latent_scale + train_latents.mean(dim=0)

    mutation_children = []
    for parent_index in parent_indices:
        for _ in range(proposals_per_parent):
            child = copy.deepcopy(train_rules[parent_index])
            child.key = 900_000 + len(mutation_children)
            child.mutate(config.genome_config)
            mutation_children.append(child)

    proposal = {"best_training_rule_area_log_ratio": reference_area}
    for name, latents in (
        ("decoded_from_perturbed_parent_latents", perturbed_latents),
        ("decoded_after_descent_on_predicted_area", descended_latents),
        ("decoded_from_latent_prior_samples", prior_latents),
    ):
        decoded, _ = decode_latents(model, latents, config.genome_config, first_genome_key=600_000)
        proposal[name] = summarize_proposals(
            name, decoded, config.genome_config, problems, args.steps, known_signatures, reference_area
        )
    proposal["one_mutation_children_of_the_same_parents"] = summarize_proposals(
        "one_mutation_children_of_the_same_parents",
        mutation_children,
        config.genome_config,
        problems,
        args.steps,
        known_signatures,
        reference_area,
    )

    summary = {
        "arguments": vars(args),
        "rules": {"total": len(rules), "valid": valid_count, "train": len(train_rules), "test": len(test_rules)},
        "seconds": {"scoring_all_rules": scoring_seconds, "training_the_vae": training_seconds},
        "active_latent_dimensions": int(model.graph_latent_mask.sum().item()),
        "final_loss_terms": final_loss_terms,
        "prediction": prediction,
        "reconstruction": reconstruction,
        "proposal": proposal,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as summary_file:
        json.dump(summary, summary_file, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


def _structure_only(genome):
    """Canonical form with every constant removed: aggregations, activations and wiring only."""

    def strip(node_description):
        if node_description is None or node_description[0] == "input":
            return node_description
        aggregation_name, activation_name, _, _, terms = node_description
        return aggregation_name, activation_name, tuple(sorted(strip(source) for _, source in terms))

    return tuple(strip(output_description) for output_description in canonical_form(genome))


if __name__ == "__main__":
    main()
