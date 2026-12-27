"""JSON records of update-rule genomes, scores and problems, shared by ``evolve_update_rules.py`` and
``scripts/explore_failed_selections.py``.

``genome_record`` writes a genome as JSON and ``genome_from_record`` builds the genome again from that record.
``content_key_sha256`` and ``structure_signature_sha256`` are the SHA-256 of the ``repr`` of
``update_rule_evaluation.rule_content_key`` and of ``update_rule_graph.structure_signature``. ``score_record`` writes
an ``update_rule_evaluation.RuleScore`` with its selection value, and ``rule_score_from_record`` builds the score
again. ``problem_descriptors`` describes drawn problems: it draws no random number and changes no problem. TS is
teacher_student_streaming (``TEACHER_STUDENT``) and LS least_squares (``LEAST_SQUARES``). This module imports neither
``evolve_update_rules`` nor a script.
"""

import copy
import hashlib
import math
from collections import Counter
from typing import Dict, List

import torch
from neat.genes import DefaultNodeGene

import update_rule_evaluation as ure
import update_rule_graph as urg
from update_rule_problems import one_intra_op_thread

TEACHER_STUDENT = "teacher_student_streaming"
LEAST_SQUARES = "least_squares"
GENOME_FIELDS = ("key", "fitness", "nodes", "connections")
# The keys of a genome record (genome_record) and of a score record (score_record), in their order.
GENOME_RECORD_KEYS = ("key", "fitness", "nodes", "connections", "attributes")
SCORE_RECORD_KEYS = (
    "selection_value",
    "valid",
    "mean_log_ratios",
    "family_means",
    "per_problem_log_ratios",
    "per_problem_diverged",
    "per_problem_ends_above_initial_validation_loss",
)


# --------------------------------------------------------------------------------------------------
# Genomes as JSON
# --------------------------------------------------------------------------------------------------
def genome_record(genome) -> Dict:
    """Everything a pickled ``UpdateRuleGenome`` holds, as JSON: its key and fitness, its nodes and connections in
    their order in the genome and its attributes outside the genes (``update_rule_graph.SEED_RECORD_ATTRIBUTES`` and
    ``UPDATE_SCALE_ATTRIBUTE``)."""
    attributes = {name: value for name, value in vars(genome).items() if name not in GENOME_FIELDS}
    unknown_attributes = set(attributes) - set(urg.SEED_RECORD_ATTRIBUTES) - {urg.UPDATE_SCALE_ATTRIBUTE}
    if unknown_attributes:
        raise ValueError(f"the genome has attributes that genome_record does not know: {sorted(unknown_attributes)}")
    nodes = []
    for node_key, node in genome.nodes.items():
        if node.key != node_key or set(vars(node)) != {"key", "bias", "response", "activation", "aggregation"}:
            raise ValueError(f"node {node_key} is not a plain DefaultNodeGene")
        nodes.append([int(node_key), float(node.bias), float(node.response), str(node.activation), node.aggregation])
    connections = []
    for connection_key, connection in genome.connections.items():
        if connection.key != connection_key or set(vars(connection)) != {"key", "weight", "enabled"}:
            raise ValueError(f"connection {connection_key} is not a plain LogScaleConnectionGene")
        connections.append(
            [int(connection_key[0]), int(connection_key[1]), float(connection.weight), bool(connection.enabled)]
        )
    fitness = genome.fitness
    if fitness is not None and not math.isfinite(float(fitness)):
        raise ValueError(f"the fitness {fitness} cannot be written as JSON")
    return {
        "key": int(genome.key),
        "fitness": None if fitness is None else float(fitness),
        "nodes": nodes,
        "connections": connections,
        "attributes": {name: copy.deepcopy(attributes[name]) for name in sorted(attributes)},
    }


def genome_from_record(record: Dict) -> urg.UpdateRuleGenome:
    """The ``UpdateRuleGenome`` that ``genome_record`` wrote."""
    genome = urg.UpdateRuleGenome(int(record["key"]))
    for node_key, bias, response, activation, aggregation in record["nodes"]:
        node = DefaultNodeGene(int(node_key))
        node.bias, node.response = float(bias), float(response)
        node.activation, node.aggregation = str(activation), str(aggregation)
        genome.nodes[int(node_key)] = node
    for source_key, target_key, weight, enabled in record["connections"]:
        connection_key = (int(source_key), int(target_key))
        connection = urg.LogScaleConnectionGene(connection_key)
        connection.weight, connection.enabled = float(weight), bool(enabled)
        genome.connections[connection_key] = connection
    genome.fitness = None if record["fitness"] is None else float(record["fitness"])
    for name, value in record["attributes"].items():
        setattr(genome, name, copy.deepcopy(value))
    return genome


def content_key_sha256(genome) -> str:
    return hashlib.sha256(repr(ure.rule_content_key(genome)).encode()).hexdigest()


def structure_signature_sha256(genome) -> str:
    return hashlib.sha256(repr(urg.structure_signature(genome)).encode()).hexdigest()


# --------------------------------------------------------------------------------------------------
# Scores as JSON
# --------------------------------------------------------------------------------------------------
def score_record(score: ure.RuleScore, selection_value: float) -> Dict:
    """A ``RuleScore`` and the selection value that it gives, as JSON: whether the rule is valid, the mean log ratio
    of every score field over the problems, the means by family, the log ratios and the divergence flags of the
    problems in their order and, for each problem, whether the rule ends above the initial validation loss (a final
    validation log ratio above 0, the test of ``update_rule_evaluation.score_rule``). The lists and ``family_means``
    are empty for a rule that could not be run (``update_rule_evaluation.INVALID_SCORE``). A score field that a
    problem does not define is NaN here, which the JSON files write as null."""
    return {
        "selection_value": float(selection_value),
        "valid": bool(score.valid),
        "mean_log_ratios": {field_name: float(getattr(score, field_name)) for field_name in ure.SCORE_FIELDS},
        "family_means": {
            family: {field_name: float(means[field_name]) for field_name in ure.SCORE_FIELDS}
            for family, means in score.family_means.items()
        },
        "per_problem_log_ratios": {
            field_name: [float(value) for value in getattr(score, f"per_problem_{field_name}")]
            for field_name in ure.SCORE_FIELDS
        },
        "per_problem_diverged": [bool(diverged) for diverged in score.per_problem_diverged],
        "per_problem_ends_above_initial_validation_loss": [
            float(value) > 0.0 for value in score.per_problem_final_validation_log_ratio
        ],
    }


def rule_score_from_record(record: Dict) -> ure.RuleScore:
    """The ``RuleScore`` that ``score_record`` wrote, with null read as NaN; the selection value is not part of it."""

    def number(value) -> float:
        return float("nan") if value is None else float(value)

    return ure.RuleScore(
        valid=bool(record["valid"]),
        **{field_name: number(record["mean_log_ratios"][field_name]) for field_name in ure.SCORE_FIELDS},
        **{
            f"per_problem_{field_name}": [number(value) for value in record["per_problem_log_ratios"][field_name]]
            for field_name in ure.SCORE_FIELDS
        },
        per_problem_diverged=[bool(diverged) for diverged in record["per_problem_diverged"]],
        family_means={
            family: {field_name: number(value) for field_name, value in means.items()}
            for family, means in record["family_means"].items()
        },
    )


# --------------------------------------------------------------------------------------------------
# Problems
# --------------------------------------------------------------------------------------------------
def largest_validation_hessian_eigenvalue(problem) -> float:
    """The largest eigenvalue of the Hessian of the validation loss at the initial parameters."""

    def validation_loss(flat_parameters):
        return problem.loss(flat_parameters, problem.validation_inputs, problem.validation_targets)

    with one_intra_op_thread():
        hessian = torch.autograd.functional.hessian(validation_loss, problem.initial_flat_parameters.clone())
        return float(torch.linalg.eigvalsh(hessian.double())[-1])


def problem_descriptor(problem, index_in_family: int) -> Dict:
    """Family, index in the family and initial validation loss of ``problem`` and, where its ``details`` hold one,
    its input dimension (TS, mixture and streaming noisy regression problems). A TS problem adds the largest
    eigenvalue of the Hessian of the validation loss at the initial parameters; an LS problem adds the dimension and
    the largest eigenvalue of the Hessian of the training loss (from ``details``)."""
    descriptor = {
        "family": problem.family,
        "index_in_family": index_in_family,
        "initial_validation_loss": problem.validation_loss(problem.initial_flat_parameters),
    }
    if "input_dimension" in problem.details:
        descriptor["input_dimension"] = int(problem.details["input_dimension"])
    if problem.family == TEACHER_STUDENT:
        descriptor["initial_validation_hessian_largest_eigenvalue"] = largest_validation_hessian_eigenvalue(problem)
    if problem.family == LEAST_SQUARES:
        descriptor["dimension"] = int(problem.details["dimension"])
        descriptor["training_loss_largest_hessian_eigenvalue"] = float(
            problem.details["training_loss_largest_hessian_eigenvalue"]
        )
    return descriptor


def problem_descriptors(problems) -> List[Dict]:
    count_by_family: Counter = Counter()
    descriptors = []
    for problem in problems:
        descriptors.append(problem_descriptor(problem, count_by_family[problem.family]))
        count_by_family[problem.family] += 1
    return descriptors
