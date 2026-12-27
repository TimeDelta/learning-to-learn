"""Exploratory diagnosis of the failed selections of the evolved search in the confirmatory update-rule runs.

Not pre-registered. This analysis was made after the pre-registered analysis of
docs/preregistration_update_rules.md, which docs/results_update_rules.md reports, and it decides nothing about the
claims. docs/exploration_failed_selections.md reports it; results/update_rules_exploration/README.md says which
command wrote each file of its record, with which arguments. The tests and groupings were chosen after the data
had been seen, and no test is corrected for multiple testing.

A run directory holds the files of one run of evolve_update_rules.py: protocol.json, selection.json, summary.json
and per_problem_log_ratios.json, plain or gzipped (the committed copies under results/update_rules/ are gzipped),
and, for export-rules, rules.pkl. Every command reads only the paths it is given and the repository's code, and
writes one gzipped JSON file; no command writes a pickle. A command that scores the rules of a recorded run draws
the run's problem sets again at the run's own task seed (``evolve_update_rules.draw_problem_sets``) and checks
their digests against protocol.json first. A rule is scored with ``update_rule_evaluation.score_rule`` at the
run's number of steps and on its scoring path, and its selection value is ``evolve_update_rules.selection_value``
with the fixed weighting of the run's selection.json. A rule fails on a problem when it diverges there or ends
above the initial validation loss; it is valid on a set of problems when it fails on none and lowers the
validation loss on average in every family. TS is teacher_student_streaming and LS least_squares.

Commands
--------

export-rules RUN_DIRECTORY ... --output FILE
    Reads rules.pkl of each run, a dict from method name to the method's selected genome, and writes every genome
    as JSON (``genome_record``) with its formula (``update_rule_graph.describe_update_rule``), the parameter values
    that it gives on a fixed probe (``probe_parameter_values``) and the SHA-256 of rules.pkl. Draws the problem
    sets of each run and checks, for every genome, that the genome that ``genome_from_record`` rebuilds from the
    JSON has the formula, the content key (``update_rule_evaluation.rule_content_key``), the probe values and the
    outcomes on every selection problem of the pickled genome, bit for bit. Writes nothing when a check fails.

rescore RUN_DIRECTORY ... --rules FILE --output FILE
    Scores every rule of each run (from the export FILE) on the run's meta-training, selection and held-out
    problems. Checks bit for bit the selection value and the validity flag that selection.json records for the
    selected candidate of every method, the held-out outcomes at the run's steps that per_problem_log_ratios.json
    records for every rule, the meta-training value of the evolved rule against the best value of the history of
    its evolution when it is the first candidate, and, for the evolved rule, the per-problem scoring path against
    the batched one. Writes the per-problem outcomes (final validation log ratio and divergence flag) of every rule
    on the meta-training and selection problems, the results of the checks, the grid-tuned seed rules whose
    structure signature the constants_only rule has and the descriptors of every problem of the three sets
    (``problem_descriptor``).

scale RUN_DIRECTORY ... --rules FILE --output FILE [--factors F ...] [--methods NAME ...]
    Scores ``update_rule_graph.scale_update(rule, f)`` of the chosen rules at every factor f on the meta-training
    and selection problems; writes, per rule, factor and set, the validity, the selection value, the family means
    and the failing problems (``failure_summary``).

windows RUN_DIRECTORY ... --rules FILE --output FILE [--offsets K ...] [--methods NAME ...]
    Scores the chosen rules on the meta-training and selection problems with the training pool of every streaming
    problem rolled by K batches (``problem_with_shifted_batches``), so that step t trains on batch t + K of the
    recorded pool; K = 0 is the recorded stream. With 30 steps the offsets 0, 30, ..., 150 give windows of
    disjoint batches of the 200 of a pool. Writes the summaries of scale per offset.

ablate RUN_DIRECTORY ... --rules FILE --output FILE
    Scores three variants of the evolved rule (``ABLATIONS``, ``ablated_genome``) on the meta-training and
    selection problems: the connections from the inputs parameter, loss, previous_loss and step disabled; also every
    bias set to 0; also tanh and clamp replaced by the identity. Writes each variant's formula and its summaries.

new-search --task-seed T --settings PROTOCOL --output FILE [--search-seed S] [--rules-per-search N] ...
    Draws the problem sets at task seed T, which must lie between 100 and 199, tunes the seed rules and runs the
    structure_and_constants evolution with the settings of the run whose protocol.json is PROTOCOL, with the
    functions that evolve_update_rules.py calls for these steps and in the same order (``_search_on_meta_training``:
    the generators seeded with the search seed, ``tune_seeds``, ``load_neat_config``, ``apply_search_mode``, the
    generators seeded again, ``evolve``), and selects among the handed-over candidates with
    ``select_on_problems``. The random search and the constants_only evolution of a run are left out: the evolution
    starts from the seeded generators and the tuned seeds alone, and the evaluator that the searches of a run share
    gives the same score to a rule whichever search ran it first. Writes every handed-over candidate (genome JSON,
    formula, per-problem outcomes on the meta-training and selection problems, and the summaries of scale at every
    factor, of windows at every offset and of ablate), the selection record, the history of the evolution, the fixed
    weighting and the problem descriptors. It prints the wall time of each stage and does not write it, so that a
    run at the same task seed and settings writes the same bytes.

compare-pipeline RUN_DIRECTORY NEW_SEARCH_FILE --output FILE
    Compares a run of evolve_update_rules.py with the new-search record at the same task seed, search seed and
    settings: the problem digests, the fixed weighting, the history of the evolution, the selection values, the
    validity flags and the selected index of the evolved candidates, and the selected genome of rules.pkl.

tables RECORD_DIRECTORY --runs DIRECTORY [--check NOTE]
    Computes every table and number of docs/exploration_failed_selections.md from the files of the record, the
    committed run files under DIRECTORY (results/update_rules) and the repository's code and NEAT config alone, and
    prints the generated blocks of the note (``BLOCKS``), each between its markers. It scores no rule. With --check
    it compares them with the blocks of NOTE and exits with status 1 when one differs or is missing.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import inspect
import json
import math
import os
import pickle
import re
import statistics
import sys
import textwrap
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence

import torch
from neat.genes import DefaultNodeGene

REPOSITORY_DIRECTORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPOSITORY_DIRECTORY not in sys.path:
    sys.path.insert(0, REPOSITORY_DIRECTORY)

import evolve_update_rules as eur  # noqa: E402
import update_rule_evaluation as ure  # noqa: E402
import update_rule_graph as urg  # noqa: E402
import update_rule_problems as upr  # noqa: E402
from update_rule_problems import one_intra_op_thread  # noqa: E402

TEACHER_STUDENT = "teacher_student_streaming"
LEAST_SQUARES = "least_squares"
EVOLVED = "evolved"
CONSTANTS_ONLY = "constants_only"
SEARCH_MODE_OF_THE_EVOLVED_RULE = "structure_and_constants"
SCORED_SETS = ("meta_training", "selection")
# The factors of scale and of the scaled candidates of new-search.
STEP_SCALE_FACTORS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0, 2.5, 3.0)
# Offsets, in batches, of the windows; 30 steps from offset 150 end at batch 179 of the 200 of a pool.
BATCH_WINDOW_OFFSETS = (0, 30, 60, 90, 120, 150)
# The rules that scale and windows score unless --methods names others; "best_tuned_seed" stands for the rule
# that selection.json names as the best tuned seed rule of the run.
BEST_TUNED_SEED = "best_tuned_seed"
COMPARED_METHODS = (
    EVOLVED,
    CONSTANTS_ONLY,
    "sgd_random_search",
    "momentum_random_search",
    "nesterov_random_search",
    BEST_TUNED_SEED,
)
# The inputs whose connections the ablations disable, and the activations that the last ablation replaces.
ABLATED_INPUTS = ("parameter", "loss", "previous_loss", "step")
BOUNDED_ACTIVATIONS = ("tanh", "clamp")
ABLATIONS = (
    "inputs_disconnected",
    "inputs_disconnected_and_biases_zero",
    "inputs_disconnected_biases_zero_and_identity_for_tanh_and_clamp",
)
NEW_SEARCH_TASK_SEEDS = range(100, 200)
# The arguments of a recorded protocol that new-search takes over.
NEW_SEARCH_SETTING_NAMES = (
    "population_size",
    "rules_per_search",
    "steps",
    "training_families",
    "held_out_families",
    "meta_training_problems",
    "selection_problems",
    "held_out_problems",
    "retuning_problems",
    "selection_objective",
    "selection_candidates",
    "scoring_path",
    "config_file_name",
)
GENOME_FIELDS = ("key", "fitness", "nodes", "connections")
PROBE_STEPS = 4
PROBE_PARAMETER_COUNT = 9


# --------------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------------
def read_json_file(path: str):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def run_file_path(run_directory: str, file_name: str) -> str:
    for path in (os.path.join(run_directory, file_name), os.path.join(run_directory, file_name + ".gz")):
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"{run_directory} holds neither {file_name} nor {file_name}.gz")


def read_run_file(run_directory: str, file_name: str):
    return read_json_file(run_file_path(run_directory, file_name))


def write_gzipped_json(path: str, content) -> None:
    """Write ``content`` as standard JSON (NaN and infinities as null), gzipped with a fixed time stamp so that
    the same content gives the same bytes."""
    text = json.dumps(eur.json_ready(content), allow_nan=False, separators=(",", ":"))
    with open(path, "wb") as raw_handle:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_handle, mtime=0) as handle:
            handle.write(text.encode("utf-8"))


def file_sha256(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def run_name(run_directory: str) -> str:
    return os.path.basename(os.path.normpath(run_directory))


def run_group(run_directory: str) -> str:
    """The name of the directory that holds the run directory: runs or pilot in results/update_rules."""
    return os.path.basename(os.path.dirname(os.path.normpath(run_directory)))


def factor_key(factor: float) -> str:
    return repr(float(factor))


# --------------------------------------------------------------------------------------------------
# Genomes as JSON
# --------------------------------------------------------------------------------------------------
def genome_record(genome) -> Dict:
    """Everything a pickled ``UpdateRuleGenome`` holds, as JSON: key, fitness, the nodes and connections in their
    order in the genome, and the attributes outside the genes (``update_rule_graph.SEED_RECORD_ATTRIBUTES`` and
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


def probe_parameter_values(genome) -> List[Optional[float]]:
    """The values of 9 parameters after each of 4 steps of the rule from fixed values, gradients and losses
    (non-finite values as None). Two genomes that compute the same updates give the same list."""
    optimizer = urg.UpdateRuleOptimizer(genome, ure.TENSOR_FUNCTION_SETS)
    parameters = torch.linspace(-1.0, 1.0, PROBE_PARAMETER_COUNT, dtype=torch.float32)
    previous_loss = torch.zeros(())
    values: List[Optional[float]] = []
    with one_intra_op_thread():
        for step_index in range(PROBE_STEPS):
            gradient = 0.5 * parameters - 0.25 + 0.125 * step_index
            loss = (parameters * parameters).mean() + 0.5
            parameters = optimizer.step(loss, previous_loss, [("probe", parameters)], [gradient])["probe"]
            previous_loss = loss
            values.extend(float(value) if math.isfinite(float(value)) else None for value in parameters)
    return values


def content_key_sha256(genome) -> str:
    return hashlib.sha256(repr(ure.rule_content_key(genome)).encode()).hexdigest()


def structure_signature_sha256(genome) -> str:
    return hashlib.sha256(repr(urg.structure_signature(genome)).encode()).hexdigest()


def genomes_by_rule_of_run(rules_export: Dict) -> Dict[str, Dict[str, urg.UpdateRuleGenome]]:
    return {
        run["run"]: {rule_name: genome_from_record(entry["genome"]) for rule_name, entry in run["rules"].items()}
        for run in rules_export["runs"]
    }


# --------------------------------------------------------------------------------------------------
# Problems and scores
# --------------------------------------------------------------------------------------------------
def draw_problem_sets_of(arguments: Dict, task_seed: int) -> Dict[str, eur.ProblemSet]:
    return eur.draw_problem_sets(
        arguments["training_families"],
        arguments["held_out_families"],
        arguments["meta_training_problems"],
        arguments["selection_problems"],
        arguments["held_out_problems"],
        arguments["retuning_problems"],
        task_seed,
    )


def recorded_problem_sets(protocol: Dict) -> Dict[str, eur.ProblemSet]:
    """The four problem sets of a recorded run, drawn again; raises when a seed or a digest differs from
    protocol.json."""
    problem_sets = draw_problem_sets_of(protocol["arguments"], protocol["task_seed"])
    for set_name, problem_set in problem_sets.items():
        recorded = protocol["problem_sets"][set_name]
        digests = [eur.problem_digest(problem) for problem in problem_set.problems]
        if problem_set.seed != recorded["seed"] or digests != recorded["problem_digests"]:
            raise RuntimeError(
                f"the {set_name} problems drawn at task seed {protocol['task_seed']} differ from protocol.json"
            )
    return problem_sets


def fixed_weighting_of(selection: Dict) -> ure.FamilyStandardization:
    def with_nan(table: Dict) -> Dict:
        return {
            family: {name: float("nan") if value is None else float(value) for name, value in by_field.items()}
            for family, by_field in table.items()
        }

    weighting = selection["fixed_weighting"]
    return ure.FamilyStandardization(center=with_nan(weighting["center"]), scale=with_nan(weighting["scale"]))


def score_on(genome, problems, arguments: Dict, scoring_path: Optional[str] = None) -> ure.RuleScore:
    return ure.score_rule(
        genome, ure.TENSOR_FUNCTION_SETS, problems, arguments["steps"], scoring_path or arguments["scoring_path"]
    )


def family_means_of(score: ure.RuleScore) -> Dict[str, float]:
    return {family: means["final_validation_log_ratio"] for family, means in score.family_means.items()}


def outcome_record(score: ure.RuleScore, standardization, selection_objective: str) -> Dict:
    """Validity, selection value, family means and the per-problem final validation log ratios and divergence
    flags of a score."""
    return {
        "valid": bool(score.valid),
        "selection_value": eur.selection_value(score, selection_objective, standardization),
        "family_means": family_means_of(score),
        "final_validation_log_ratio": [float(value) for value in score.per_problem_final_validation_log_ratio],
        "diverged": [bool(value) for value in score.per_problem_diverged],
    }


def failure_summary(score: ure.RuleScore, standardization, selection_objective: str) -> Dict:
    """Validity, selection value, family means and the failing problems as [index, final validation log ratio,
    diverged]."""
    failing_problems = [
        [index, float(log_ratio), bool(diverged)]
        for index, (log_ratio, diverged) in enumerate(
            zip(score.per_problem_final_validation_log_ratio, score.per_problem_diverged)
        )
        if diverged or log_ratio > 0.0
    ]
    return {
        "valid": bool(score.valid),
        "selection_value": eur.selection_value(score, selection_objective, standardization),
        "family_means": family_means_of(score),
        "failing_problems": failing_problems,
    }


def same_scores(first: ure.RuleScore, second: ure.RuleScore) -> bool:
    """Equal validity and equal per-problem values of every score field, NaN equal to NaN."""
    return (
        first.valid == second.valid
        and eur.per_problem_score_vector(first) == eur.per_problem_score_vector(second)
        and list(first.per_problem_diverged) == list(second.per_problem_diverged)
    )


def same_as_recorded(values: Sequence[float], recorded_values: Sequence[Optional[float]]) -> bool:
    """Bit for bit equal, where the record holds null for a value that is not finite."""
    if len(values) != len(recorded_values):
        return False
    for value, recorded_value in zip(values, recorded_values):
        if recorded_value is None:
            if math.isfinite(value):
                return False
        elif value != recorded_value:
            return False
    return True


def largest_validation_hessian_eigenvalue(problem) -> float:
    """The largest eigenvalue of the Hessian of the validation loss at the initial parameters."""

    def validation_loss(flat_parameters):
        return problem.loss(flat_parameters, problem.validation_inputs, problem.validation_targets)

    with one_intra_op_thread():
        hessian = torch.autograd.functional.hessian(validation_loss, problem.initial_flat_parameters.clone())
        return float(torch.linalg.eigvalsh(hessian.double())[-1])


def problem_descriptor(problem, index_in_family: int) -> Dict:
    """Family, index in the family, initial validation loss and, by family: the input dimension of a TS or a
    mixture problem, the largest eigenvalue of the Hessian of the validation loss at the initial parameters of a TS
    problem, and the dimension and the largest eigenvalue of the Hessian of the training loss of an LS problem
    (``details``)."""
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


def problem_with_shifted_batches(problem, offset_in_batches: int):
    """A copy of a streaming problem whose training pool is rolled by ``offset_in_batches`` batches, so that step t
    trains on what was batch t + offset; a full-batch problem, or offset 0, is returned as it is."""
    if not problem.is_streaming or offset_in_batches == 0:
        return problem
    shifted = copy.copy(problem)
    sample_shift = offset_in_batches * problem.batch_size
    shifted.train_inputs = torch.roll(problem.train_inputs, -sample_shift, dims=0)
    shifted.train_targets = torch.roll(problem.train_targets, -sample_shift, dims=0)
    return shifted


def ablated_genome(genome, ablation: str):
    """A copy of ``genome`` with the change of ``ablation`` (``ABLATIONS``)."""
    if ablation not in ABLATIONS:
        raise ValueError(f"unknown ablation {ablation!r}")
    ablated = copy.deepcopy(genome)
    disabled_sources = {urg.INPUT_KEY_BY_NAME[input_name] for input_name in ABLATED_INPUTS}
    for connection_key, connection in ablated.connections.items():
        if connection_key[0] in disabled_sources:
            connection.enabled = False
    if ablation != "inputs_disconnected":
        for node in ablated.nodes.values():
            node.bias = 0.0
    if ablation == ABLATIONS[2]:
        for node in ablated.nodes.values():
            if node.activation in BOUNDED_ACTIVATIONS:
                node.activation = "identity"
    return ablated


def method_names_of(selection: Dict, methods: Sequence[str]) -> Dict[str, str]:
    """Key in the output -> rule name of the run, with "best_tuned_seed" resolved."""
    names = {}
    for method in methods:
        names[method] = selection["best_tuned_seed"]["rule"] if method == BEST_TUNED_SEED else method
    return names


# --------------------------------------------------------------------------------------------------
# export-rules
# --------------------------------------------------------------------------------------------------
def export_rules(run_directories: Sequence[str]) -> Dict:
    runs = []
    for run_directory in run_directories:
        start_time = time.perf_counter()
        protocol = read_run_file(run_directory, "protocol.json")
        selection = read_run_file(run_directory, "selection.json")
        rules_path = os.path.join(run_directory, "rules.pkl")
        with open(rules_path, "rb") as handle:
            pickled_rules = pickle.load(handle)
        if list(pickled_rules) != list(selection["methods"]):
            raise RuntimeError(f"{run_directory}: rules.pkl and selection.json name other methods")
        selection_problems = recorded_problem_sets(protocol)["selection"].problems
        arguments = protocol["arguments"]
        exported = {}
        for rule_name, pickled_genome in pickled_rules.items():
            record = genome_record(pickled_genome)
            rebuilt_genome = genome_from_record(json.loads(json.dumps(record, allow_nan=False)))
            formula = urg.describe_update_rule(pickled_genome)
            probe_values = probe_parameter_values(pickled_genome)
            round_trip = {
                "formula_equal": urg.describe_update_rule(rebuilt_genome) == formula,
                "content_key_equal": ure.rule_content_key(rebuilt_genome) == ure.rule_content_key(pickled_genome),
                "probe_values_equal": probe_parameter_values(rebuilt_genome) == probe_values,
                "selection_outcomes_equal": same_scores(
                    score_on(rebuilt_genome, selection_problems, arguments),
                    score_on(pickled_genome, selection_problems, arguments),
                ),
                "formula_equal_to_selection_record": formula == selection["methods"][rule_name]["rule"],
            }
            if not all(round_trip.values()):
                raise RuntimeError(f"{run_directory} {rule_name}: the JSON copy differs from the pickle: {round_trip}")
            exported[rule_name] = {
                "genome": record,
                "rule": formula,
                "content_key_sha256": content_key_sha256(pickled_genome),
                "probe_parameter_values": probe_values,
                "round_trip": round_trip,
            }
        runs.append(
            {
                "run": run_name(run_directory),
                "task_seed": protocol["task_seed"],
                "search_seed": protocol["search_seed"],
                "rules_pkl_sha256": file_sha256(rules_path),
                "rules": exported,
            }
        )
        print(f"{run_name(run_directory)}: {len(exported)} rules exported in {time.perf_counter() - start_time:.0f}s")
    return {
        "command": "export-rules",
        "probe": {"steps": PROBE_STEPS, "parameter_count": PROBE_PARAMETER_COUNT},
        "runs": runs,
    }


# --------------------------------------------------------------------------------------------------
# rescore
# --------------------------------------------------------------------------------------------------
def seed_rules_with_the_structure_of(genome, genomes_by_rule: Dict) -> List[str]:
    """The grid-tuned seed rules (of the same rules.pkl) whose structure signature the genome has; seed rules that
    differ only in weights, such as adagrad and rmsprop, share one."""
    signature = urg.structure_signature(genome)
    return [name for name in eur.SEED_RULES if urg.structure_signature(genomes_by_rule[name]) == signature]


def rescore_run(run_directory: str, genomes_by_rule: Dict) -> Dict:
    start_time = time.perf_counter()
    protocol = read_run_file(run_directory, "protocol.json")
    selection = read_run_file(run_directory, "selection.json")
    summary = read_run_file(run_directory, "summary.json")
    recorded_comparison = read_run_file(run_directory, "per_problem_log_ratios.json")["comparison"]
    arguments = protocol["arguments"]
    objective = arguments["selection_objective"]
    standardization = fixed_weighting_of(selection)
    problem_sets = recorded_problem_sets(protocol)
    recorded_held_out = recorded_comparison[f"held_out_{arguments['steps']}_steps"]
    rules = {}
    for rule_name, genome in genomes_by_rule.items():
        method = selection["methods"][rule_name]
        selected_index = method["selected_candidate_index"]
        selection_score = score_on(genome, problem_sets["selection"].problems, arguments)
        meta_training_score = score_on(genome, problem_sets["meta_training"].problems, arguments)
        held_out_score = score_on(genome, problem_sets["held_out"].problems, arguments)
        value = eur.selection_value(selection_score, objective, standardization)
        held_out_equal = recorded_held_out["per_problem_diverged"][rule_name] == list(
            held_out_score.per_problem_diverged
        ) and all(
            same_as_recorded(
                getattr(held_out_score, f"per_problem_{field_name}"),
                recorded_held_out["per_problem_log_ratios"][rule_name][field_name],
            )
            for field_name in ure.SCORE_FIELDS
        )
        rules[rule_name] = {
            "selected_candidate_index": selected_index,
            "valid_candidate_count": method["valid_candidate_count"],
            "selection_value_equal_to_record": value == method["selected_selection_value"]
            and value == method["selection_values"][selected_index],
            "validity_equal_to_record": selection_score.valid == method["valid_on_selection_problems"][selected_index],
            "held_out_outcomes_equal_to_record": held_out_equal,
            "meta_training": outcome_record(meta_training_score, standardization, objective),
            "selection": outcome_record(selection_score, standardization, objective),
        }
    evolved_genome = genomes_by_rule[EVOLVED]
    per_problem_path_score = score_on(evolved_genome, problem_sets["selection"].problems, arguments, "per_problem")
    batched_score = score_on(evolved_genome, problem_sets["selection"].problems, arguments, "batched")
    history = summary["evolutions"][EVOLVED]["history"]
    best_history_value = min(
        entry["best_selection_value"] for entry in history if entry["best_selection_value"] is not None
    )
    evolved = rules[EVOLVED]
    checks = {
        "evolved_per_problem_path_equal_to_batched_path": same_scores(per_problem_path_score, batched_score),
        "evolved_meta_training_value_equal_to_best_history_value": (
            evolved["meta_training"]["selection_value"] == best_history_value
            if evolved["selected_candidate_index"] == 0
            else None
        ),
    }
    print(f"{run_name(run_directory)}: rescored in {time.perf_counter() - start_time:.0f}s")
    return {
        "run": run_name(run_directory),
        "group": run_group(run_directory),
        "task_seed": protocol["task_seed"],
        "problem_digests_equal_to_protocol": {set_name: True for set_name in problem_sets},
        "checks": checks,
        "seed_rules_with_the_structure_of_the_constants_only_rule": seed_rules_with_the_structure_of(
            genomes_by_rule[CONSTANTS_ONLY], genomes_by_rule
        ),
        "problems": {
            set_name: problem_descriptors(problem_sets[set_name].problems)
            for set_name in ("meta_training", "selection", "held_out")
        },
        "rules": rules,
    }


# --------------------------------------------------------------------------------------------------
# scale, windows and ablate
# --------------------------------------------------------------------------------------------------
def summaries_on_scored_sets(genome, problems_by_set: Dict, arguments: Dict, standardization) -> Dict:
    objective = arguments["selection_objective"]
    return {
        set_name: failure_summary(score_on(genome, problems_by_set[set_name], arguments), standardization, objective)
        for set_name in SCORED_SETS
    }


def recorded_run_context(run_directory: str):
    protocol = read_run_file(run_directory, "protocol.json")
    selection = read_run_file(run_directory, "selection.json")
    problem_sets = recorded_problem_sets(protocol)
    problems_by_set = {set_name: problem_sets[set_name].problems for set_name in SCORED_SETS}
    return protocol, selection, problems_by_set, fixed_weighting_of(selection)


def scale_run(run_directory: str, genomes_by_rule: Dict, factors: Sequence[float], methods: Sequence[str]) -> Dict:
    protocol, selection, problems_by_set, standardization = recorded_run_context(run_directory)
    rules = {}
    for method, rule_name in method_names_of(selection, methods).items():
        genome = genomes_by_rule[rule_name]
        rules[method] = {
            "rule_name": rule_name,
            "by_factor": {
                factor_key(factor): summaries_on_scored_sets(
                    urg.scale_update(genome, factor), problems_by_set, protocol["arguments"], standardization
                )
                for factor in factors
            },
        }
    print(f"{run_name(run_directory)}: scaled")
    return {
        "run": run_name(run_directory),
        "group": run_group(run_directory),
        "task_seed": protocol["task_seed"],
        "rules": rules,
    }


def shifted_problems_by_set(problems_by_set: Dict, offset: int) -> Dict:
    return {
        set_name: [problem_with_shifted_batches(problem, offset) for problem in problems]
        for set_name, problems in problems_by_set.items()
    }


def windows_run(run_directory: str, genomes_by_rule: Dict, offsets: Sequence[int], methods: Sequence[str]) -> Dict:
    protocol, selection, problems_by_set, standardization = recorded_run_context(run_directory)
    rules = {}
    for method, rule_name in method_names_of(selection, methods).items():
        genome = genomes_by_rule[rule_name]
        rules[method] = {
            "rule_name": rule_name,
            "by_offset": {
                str(offset): summaries_on_scored_sets(
                    genome, shifted_problems_by_set(problems_by_set, offset), protocol["arguments"], standardization
                )
                for offset in offsets
            },
        }
    print(f"{run_name(run_directory)}: windows scored")
    return {
        "run": run_name(run_directory),
        "group": run_group(run_directory),
        "task_seed": protocol["task_seed"],
        "rules": rules,
    }


def ablate_run(run_directory: str, genomes_by_rule: Dict) -> Dict:
    protocol, _, problems_by_set, standardization = recorded_run_context(run_directory)
    variants = {}
    for ablation in ABLATIONS:
        genome = ablated_genome(genomes_by_rule[EVOLVED], ablation)
        variants[ablation] = {
            "rule": urg.describe_update_rule(genome),
            **summaries_on_scored_sets(genome, problems_by_set, protocol["arguments"], standardization),
        }
    print(f"{run_name(run_directory)}: ablations scored")
    return {
        "run": run_name(run_directory),
        "group": run_group(run_directory),
        "task_seed": protocol["task_seed"],
        "variants": variants,
    }


# --------------------------------------------------------------------------------------------------
# new-search
# --------------------------------------------------------------------------------------------------
def new_search(
    settings_protocol: Dict,
    task_seed: int,
    search_seed: int,
    rules_per_search: Optional[int],
    factors: Sequence[float],
    offsets: Sequence[int],
    workers: int,
) -> Dict:
    if task_seed not in NEW_SEARCH_TASK_SEEDS:
        raise ValueError(f"a new search runs at task seeds 100 to 199 only, not at {task_seed}")
    timings: Dict[str, float] = {}
    start_time = time.perf_counter()
    settings = {name: settings_protocol["arguments"][name] for name in NEW_SEARCH_SETTING_NAMES}
    if rules_per_search is not None:
        settings["rules_per_search"] = int(rules_per_search)
    config_file = os.path.join(REPOSITORY_DIRECTORY, settings["config_file_name"])
    objective = settings["selection_objective"]
    candidate_count = settings["selection_candidates"]
    problem_sets = draw_problem_sets_of(settings, task_seed)
    meta_training_problems = problem_sets["meta_training"].problems
    selection_problems = problem_sets["selection"].problems
    problems_by_set = {"meta_training": meta_training_problems, "selection": selection_problems}
    # As in evolve_update_rules.run_evolution and _search_on_meta_training.
    eur._seed_everything(search_seed)
    tuning_config = eur.load_neat_config(config_file, settings["population_size"])
    with ure.RuleEvaluator(
        meta_training_problems, settings["steps"], workers, settings["scoring_path"]
    ) as meta_training_evaluator:
        seed_tuning = eur.tune_seeds(
            tuning_config.genome_config, meta_training_evaluator, objective, candidate_count=candidate_count
        )
        config = eur.load_neat_config(config_file, settings["population_size"])
        eur.apply_search_mode(config.genome_config, SEARCH_MODE_OF_THE_EVOLVED_RULE)
        eur._seed_everything(search_seed)
        evolution = eur.evolve(
            config,
            seed_tuning.tuned_seeds,
            meta_training_evaluator,
            settings["rules_per_search"],
            objective,
            seed_tuning.standardization,
            candidate_count=candidate_count,
        )
    timings["search"] = time.perf_counter() - start_time
    standardization = seed_tuning.standardization
    candidates = [genome for genome, _ in evolution.candidates]
    selection_record = None
    candidate_records = []
    stage_start_time = time.perf_counter()
    if candidates:
        with ure.RuleEvaluator(
            selection_problems, settings["steps"], workers, settings["scoring_path"]
        ) as selection_evaluator:
            _, selection_record = eur.select_on_problems(candidates, selection_evaluator, objective, standardization)
            selection_scores = selection_evaluator.score_many(candidates)
        for index, ((genome, meta_training_score), selection_score) in enumerate(
            zip(evolution.candidates, selection_scores)
        ):
            candidate_records.append(
                {
                    "index": index,
                    "genome": genome_record(genome),
                    "rule": urg.describe_update_rule(genome),
                    "complexity": urg.rule_complexity(genome),
                    "structure_signature_sha256": structure_signature_sha256(genome),
                    "meta_training": outcome_record(meta_training_score, standardization, objective),
                    "selection": outcome_record(selection_score, standardization, objective),
                    "scaled": {
                        factor_key(factor): summaries_on_scored_sets(
                            urg.scale_update(genome, factor), problems_by_set, settings, standardization
                        )
                        for factor in factors
                    },
                    "windows": {
                        str(offset): summaries_on_scored_sets(
                            genome, shifted_problems_by_set(problems_by_set, offset), settings, standardization
                        )
                        for offset in offsets
                    },
                    "ablated": {
                        ablation: {
                            "rule": urg.describe_update_rule(ablated_genome(genome, ablation)),
                            **summaries_on_scored_sets(
                                ablated_genome(genome, ablation), problems_by_set, settings, standardization
                            ),
                        }
                        for ablation in ABLATIONS
                    },
                }
            )
    timings["selection_scaled_and_windows"] = time.perf_counter() - stage_start_time
    stage_start_time = time.perf_counter()
    problems = {
        set_name: {
            "seed": problem_sets[set_name].seed,
            "problem_digests": [eur.problem_digest(problem) for problem in problem_sets[set_name].problems],
            "problems": problem_descriptors(problem_sets[set_name].problems),
        }
        for set_name in SCORED_SETS
    }
    timings["descriptors"] = time.perf_counter() - stage_start_time
    # The wall times are printed, not written, so that a re-run writes the same bytes.
    print(f"task seed {task_seed}: " + ", ".join(f"{stage} {seconds:.0f}s" for stage, seconds in timings.items()))
    return {
        "command": "new-search",
        "task_seed": task_seed,
        "search_seed": search_seed,
        "settings": settings,
        "settings_from_task_seed": settings_protocol["task_seed"],
        "config_file_sha256": file_sha256(config_file),
        "config_file_sha256_equal_to_settings_protocol": file_sha256(config_file)
        == settings_protocol["code"]["config_file_sha256"],
        "problem_sets": problems,
        "fixed_weighting": {"center": standardization.center, "scale": standardization.scale},
        "tuned_seed_factors": {
            name: record["best_factor"] for name, record in seed_tuning.tuning_record_by_seed_rule.items()
        },
        "evolution": {
            "rules_run": evolution.rules_run,
            "generation_count": evolution.generations,
            "budget_reached": evolution.budget_reached,
            "candidate_count_handed_to_selection": len(candidates),
            "history": evolution.history,
        },
        "selection": selection_record,
        "factors": [float(factor) for factor in factors],
        "offsets": [int(offset) for offset in offsets],
        "candidates": candidate_records,
    }


# --------------------------------------------------------------------------------------------------
# compare-pipeline
# --------------------------------------------------------------------------------------------------
def compare_pipeline(run_directory: str, new_search_record: Dict) -> Dict:
    protocol = read_run_file(run_directory, "protocol.json")
    selection = read_run_file(run_directory, "selection.json")
    summary = read_run_file(run_directory, "summary.json")
    with open(os.path.join(run_directory, "rules.pkl"), "rb") as handle:
        pipeline_genome = pickle.load(handle)[EVOLVED]
    pipeline_method = selection["methods"][EVOLVED]
    new_selection = new_search_record["selection"]
    selected_candidate = new_search_record["candidates"][new_selection["selected_candidate_index"]]
    selected_genome = genome_from_record(selected_candidate["genome"])
    differing_settings = [
        name for name in NEW_SEARCH_SETTING_NAMES if protocol["arguments"][name] != new_search_record["settings"][name]
    ]
    comparison = {
        "task_seed_equal": protocol["task_seed"] == new_search_record["task_seed"],
        "search_seed_equal": protocol["search_seed"] == new_search_record["search_seed"],
        "settings_equal": not differing_settings,
        "problem_digests_equal": all(
            protocol["problem_sets"][set_name]["problem_digests"]
            == new_search_record["problem_sets"][set_name]["problem_digests"]
            for set_name in SCORED_SETS
        ),
        "fixed_weighting_equal": eur.json_ready(selection["fixed_weighting"])
        == eur.json_ready(new_search_record["fixed_weighting"]),
        "history_equal": eur.json_ready(summary["evolutions"][EVOLVED]["history"])
        == eur.json_ready(new_search_record["evolution"]["history"]),
        "candidate_count_equal": pipeline_method["candidate_count"] == new_selection["candidate_count"],
        "selection_values_equal": pipeline_method["selection_values"] == new_selection["selection_values"],
        "validity_flags_equal": pipeline_method["valid_on_selection_problems"]
        == new_selection["valid_on_selection_problems"],
        "selected_index_equal": pipeline_method["selected_candidate_index"]
        == new_selection["selected_candidate_index"],
        "selected_formula_equal": pipeline_method["rule"] == selected_candidate["rule"],
        "selected_content_key_equal": ure.rule_content_key(pipeline_genome) == ure.rule_content_key(selected_genome),
    }
    return {
        "command": "compare-pipeline",
        "pipeline_arguments": {
            name: value for name, value in protocol["arguments"].items() if name != "output_directory_name"
        },
        "differing_settings": differing_settings,
        "comparison": comparison,
        "all_equal": all(comparison.values()),
        "pipeline": {
            name: pipeline_method[name]
            for name in ("selection_values", "valid_on_selection_problems", "selected_candidate_index")
        },
        "new_search": {
            name: new_selection[name]
            for name in ("selection_values", "valid_on_selection_problems", "selected_candidate_index")
        },
    }


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------
def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    export_parser = commands.add_parser("export-rules", help="write the genomes of rules.pkl as JSON")
    export_parser.add_argument("run_directories", nargs="+")
    export_parser.add_argument("--output", required=True)

    for command_name, help_text in (
        ("rescore", "score the recorded rules again and check them against the records"),
        ("scale", "score the recorded rules with their update scaled"),
        ("windows", "score the recorded rules on shifted batch windows"),
        ("ablate", "score variants of the evolved rule without its small terms"),
    ):
        command_parser = commands.add_parser(command_name, help=help_text)
        command_parser.add_argument("run_directories", nargs="+")
        command_parser.add_argument("--rules", required=True, help="the output of export-rules")
        command_parser.add_argument("--output", required=True)
        if command_name in ("scale", "windows"):
            command_parser.add_argument("--methods", nargs="+", default=list(COMPARED_METHODS))
        if command_name == "scale":
            command_parser.add_argument("--factors", nargs="+", type=float, default=list(STEP_SCALE_FACTORS))
        if command_name == "windows":
            command_parser.add_argument("--offsets", nargs="+", type=int, default=list(BATCH_WINDOW_OFFSETS))

    search_parser = commands.add_parser("new-search", help="tune the seed rules and run the evolved search anew")
    search_parser.add_argument("--task-seed", type=int, required=True)
    search_parser.add_argument("--search-seed", type=int, default=None, help="default: the task seed")
    search_parser.add_argument("--settings", required=True, help="protocol.json of the run whose settings are used")
    search_parser.add_argument("--rules-per-search", type=int, default=None, help="default: that of the settings")
    search_parser.add_argument("--factors", nargs="+", type=float, default=list(STEP_SCALE_FACTORS))
    search_parser.add_argument("--offsets", nargs="+", type=int, default=list(BATCH_WINDOW_OFFSETS[1:]))
    search_parser.add_argument("--workers", type=int, default=1)
    search_parser.add_argument("--output", required=True)

    compare_parser = commands.add_parser("compare-pipeline", help="compare a pipeline run with new-search")
    compare_parser.add_argument("run_directory")
    compare_parser.add_argument("new_search_file")
    compare_parser.add_argument("--output", required=True)

    tables_parser = commands.add_parser("tables", help="compute the tables and numbers of the note")
    tables_parser.add_argument("record_directory")
    tables_parser.add_argument(
        "--runs", required=True, help="the directory of the committed runs (results/update_rules)"
    )
    tables_parser.add_argument("--check", default=None, help="the note whose generated blocks are compared")
    return parser


def main(argument_list: Optional[Sequence[str]] = None) -> int:
    args = build_argument_parser().parse_args(argument_list)
    if args.command == "export-rules":
        write_gzipped_json(args.output, export_rules(args.run_directories))
        return 0
    if args.command in ("rescore", "scale", "windows", "ablate"):
        rules_export = read_json_file(args.rules)
        genomes = genomes_by_rule_of_run(rules_export)
        runs = []
        for run_directory in args.run_directories:
            genomes_by_rule = genomes[run_name(run_directory)]
            if args.command == "rescore":
                runs.append(rescore_run(run_directory, genomes_by_rule))
            elif args.command == "scale":
                runs.append(scale_run(run_directory, genomes_by_rule, args.factors, args.methods))
            elif args.command == "windows":
                runs.append(windows_run(run_directory, genomes_by_rule, args.offsets, args.methods))
            else:
                runs.append(ablate_run(run_directory, genomes_by_rule))
        content = {"command": args.command, "runs": runs}
        if args.command == "scale":
            content["factors"] = [float(factor) for factor in args.factors]
        if args.command == "windows":
            content["offsets"] = [int(offset) for offset in args.offsets]
        if args.command == "ablate":
            content["ablated_inputs"] = list(ABLATED_INPUTS)
        write_gzipped_json(args.output, content)
        return 0
    if args.command == "new-search":
        record = new_search(
            read_json_file(args.settings),
            args.task_seed,
            args.task_seed if args.search_seed is None else args.search_seed,
            args.rules_per_search,
            args.factors,
            args.offsets,
            args.workers,
        )
        write_gzipped_json(args.output, record)
        selection_record = record["selection"]
        valid_count = 0 if selection_record is None else selection_record["valid_candidate_count"]
        print(f"task seed {args.task_seed}: {valid_count} of {len(record['candidates'])} candidates valid on selection")
        return 0
    if args.command == "compare-pipeline":
        comparison = compare_pipeline(args.run_directory, read_json_file(args.new_search_file))
        write_gzipped_json(args.output, comparison)
        print(json.dumps(comparison["comparison"], indent=1))
        return 0 if comparison["all_equal"] else 1
    if args.command == "tables":
        return run_tables(args.record_directory, args.runs, args.check)
    raise AssertionError(args.command)


# --------------------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------------------
TABLES_COMMAND = (
    "scripts/explore_failed_selections.py tables results/update_rules_exploration --runs results/update_rules"
)
BLOCK_BEGIN = "<!-- exploration tables: begin {name}. Generated by " + TABLES_COMMAND + "; do not edit by hand. -->"
BLOCK_END = "<!-- exploration tables: end {name} -->"
BLOCK_PATTERN = re.compile(
    r"<!-- exploration tables: begin (?P<name>[a-z0-9-]+)\. Generated by [^\n]*-->\n(?P<content>.*?)"
    r"<!-- exploration tables: end (?P=name) -->",
    re.DOTALL,
)
FAMILY_LABELS = {TEACHER_STUDENT: "TS", LEAST_SQUARES: "LS", "mixture_classification_streaming": "mixture"}
NEW_SEARCH_FILE_PATTERN = re.compile(r"^new_search_task_seed_(\d+)\.json\.gz$")
PILOT_GROUP, CONFIRMATORY_GROUP = "pilot", "runs"
# The comparators of the held-out table and the factors of the table of scaled new candidates.
HELD_OUT_COMPARATORS = (EVOLVED, CONSTANTS_ONLY, "nesterov_random_search", "momentum_random_search", BEST_TUNED_SEED)
NEW_SEARCH_TABLE_FACTORS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)


def fails(log_ratio: float, diverged: bool) -> bool:
    """A rule fails on a problem when it diverges there or ends above the initial validation loss."""
    return bool(diverged) or log_ratio > 0.0


def joined(items: Sequence) -> str:
    """ "a", "a and b", "a, b and c"."""
    texts = [str(item) for item in items]
    if not texts:
        return "none"
    if len(texts) == 1:
        return texts[0]
    return ", ".join(texts[:-1]) + " and " + texts[-1]


def number(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def times(log_ratio: float) -> str:
    """exp(log_ratio) with three significant digits: the factor by which the validation loss changed."""
    return f"{math.exp(log_ratio):.3g}"


def p_value(value: float) -> str:
    """Two significant digits; 1 for a p-value that rounds to 1."""
    if value >= 0.995:
        return "1"
    if value >= 0.1:
        return f"{value:.2f}"
    return f"{value:.2g}"


def factor_text(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:g}"


def factor_range(values: Sequence[float]) -> str:
    return f"{min(values):g} to {max(values):g}"


def value_range(values: Sequence[float], digits: int = 3) -> str:
    return f"{number(min(values), digits)} to {number(max(values), digits)}"


def integer_range(values: Sequence[int]) -> str:
    return f"{min(values)}" if min(values) == max(values) else f"{min(values)} to {max(values)}"


def median(values: Sequence[float]) -> float:
    return float(statistics.median(values))


def fisher_test(table: Sequence[Sequence[int]]):
    import scipy.stats

    result = scipy.stats.fisher_exact(table)
    return float(result.statistic), float(result.pvalue)


def mann_whitney_p(first: Sequence[float], second: Sequence[float]) -> float:
    """The two-sided p-value of the exact permutation test of the Mann-Whitney U statistic: the rank sum of
    ``first`` over all splits of the pooled values into groups of the two sizes, with midranks for ties, and twice
    the smaller tail probability, at most 1. ``scipy.stats.mannwhitneyu`` with
    ``method=scipy.stats.PermutationMethod(n_resamples=numpy.inf)`` enumerates the splits and gives the same value;
    this counts them by the sum of their doubled midranks, which are integers, and takes milliseconds."""
    import scipy.stats

    pooled = list(first) + list(second)
    doubled_ranks = [int(round(2.0 * rank)) for rank in scipy.stats.rankdata(pooled)]
    size = len(first)
    total = sum(doubled_ranks)
    # split_counts[k][s]: the number of k-element subsets of the pooled values whose doubled midranks sum to s
    split_counts = [[0] * (total + 1) for _ in range(size + 1)]
    split_counts[0][0] = 1
    for doubled_rank in doubled_ranks:
        for count in range(size, 0, -1):
            row, shorter = split_counts[count], split_counts[count - 1]
            for rank_sum in range(total, doubled_rank - 1, -1):
                row[rank_sum] += shorter[rank_sum - doubled_rank]
    observed = sum(doubled_ranks[:size])
    split_count = math.comb(len(pooled), size)
    lower_tail = sum(split_counts[size][: observed + 1]) / split_count
    upper_tail = sum(split_counts[size][observed:]) / split_count
    return min(1.0, 2.0 * min(lower_tail, upper_tail))


def area_under_curve(scores_of_failing: Sequence[float], scores_of_others: Sequence[float]) -> float:
    """The probability that a failing problem has the higher score, ties counted as one half."""
    wins = sum(
        1.0 if failing > other else 0.5 if failing == other else 0.0
        for failing in scores_of_failing
        for other in scores_of_others
    )
    return wins / (len(scores_of_failing) * len(scores_of_others))


def seeds_text(seeds: Sequence) -> str:
    """ "task seed 114" or "task seeds 86, 102 and 104"."""
    return f"task seed{'s' if len(seeds) > 1 else ''} {joined(seeds)}"


def problem_label(descriptor: Dict) -> str:
    return f"{FAMILY_LABELS[descriptor['family']]} {descriptor['index_in_family']}"


def failing_indices(outcome: Dict) -> List[int]:
    return [
        index
        for index, (log_ratio, diverged) in enumerate(zip(outcome["final_validation_log_ratio"], outcome["diverged"]))
        if fails(log_ratio, diverged)
    ]


def largest_valid_factor_from_one(summaries_by_factor: Dict[str, Dict], set_name: str) -> Optional[float]:
    """The largest factor f >= 1 of the grid such that the rule is valid on the set at every factor from 1 to f;
    None when it is not valid at 1."""
    largest = None
    for factor in sorted(float(key) for key in summaries_by_factor):
        if factor < 1.0:
            continue
        if not summaries_by_factor[factor_key(factor)][set_name]["valid"]:
            break
        largest = factor
    return largest


def largest_valid_factor_below_one(summaries_by_factor: Dict[str, Dict], set_name: str) -> Optional[float]:
    factors = [
        float(key) for key, summary in summaries_by_factor.items() if float(key) < 1.0 and summary[set_name]["valid"]
    ]
    return max(factors) if factors else None


def describe_failures(descriptors: Sequence[Dict], indices: Sequence[int], outcome: Dict) -> str:
    """Failing problems grouped by family, input dimension and kind: "TS 8 and 11 (d = 1): diverged"."""
    groups: Dict[tuple, List[int]] = {}
    for index in indices:
        descriptor = descriptors[index]
        group_key = (
            descriptor["family"],
            descriptor.get("input_dimension") if descriptor["family"] == TEACHER_STUDENT else None,
            bool(outcome["diverged"][index]),
        )
        groups.setdefault(group_key, []).append(index)
    family_order = {TEACHER_STUDENT: 0, LEAST_SQUARES: 1}

    def group_order(group_key):
        family, input_dimension, diverged = group_key
        return (family_order.get(family, 2), input_dimension or 0, not diverged)

    parts = []
    for family, input_dimension, diverged in sorted(groups, key=group_order):
        group_indices = groups[(family, input_dimension, diverged)]
        label = f"{FAMILY_LABELS[family]} " + joined([descriptors[index]["index_in_family"] for index in group_indices])
        if input_dimension is not None:
            label += f" (d = {input_dimension})"
        if diverged:
            parts.append(f"{label}: diverged")
        else:
            log_ratios = [number(outcome["final_validation_log_ratio"][index]) for index in group_indices]
            parts.append(f"{label}: r = {joined(log_ratios)}")
    return "; ".join(parts)


def summary_failures_text(descriptors: Sequence[Dict], summary: Dict) -> str:
    """The failing problems of one set of a ``failure_summary``, as ``describe_failures`` writes them."""
    entries = summary["failing_problems"]
    outcome = {
        "final_validation_log_ratio": {index: log_ratio for index, log_ratio, _ in entries},
        "diverged": {index: diverged for index, _, diverged in entries},
    }
    return describe_failures(descriptors, [entry[0] for entry in entries], outcome)


class RecordedRun:
    """The committed files of one recorded run and what the record's files hold for it."""

    def __init__(self, run_directory: str, record_by_command: Dict[str, Dict]) -> None:
        self.name = run_name(run_directory)
        self.group = run_group(run_directory)
        self.protocol = read_run_file(run_directory, "protocol.json")
        self.selection = read_run_file(run_directory, "selection.json")
        self.summary = read_run_file(run_directory, "summary.json")
        steps = self.protocol["arguments"]["steps"]
        self.held_out = read_run_file(run_directory, "per_problem_log_ratios.json")["comparison"][
            f"held_out_{steps}_steps"
        ]
        self.task_seed = int(self.protocol["task_seed"])
        self.exported = record_by_command["export-rules"][self.name]
        self.rescored = record_by_command["rescore"][self.name]
        self.scaled = record_by_command["scale"][self.name]
        self.windows = record_by_command["windows"][self.name]
        self.ablated = record_by_command["ablate"][self.name]

    @property
    def is_confirmatory(self) -> bool:
        return self.group == CONFIRMATORY_GROUP

    @property
    def label(self) -> str:
        return f"{self.task_seed}" if self.is_confirmatory else f"{self.task_seed} (pilot)"

    def method(self, name: str) -> Dict:
        return self.selection["methods"][name]

    def failed(self, name: str = EVOLVED) -> bool:
        return bool(self.method(name)["no_candidate_valid"])

    def rule_name(self, method: str) -> str:
        return self.selection["best_tuned_seed"]["rule"] if method == BEST_TUNED_SEED else method

    def problems(self, set_name: str) -> List[Dict]:
        return self.rescored["problems"][set_name]

    def outcome(self, rule_name: str, set_name: str) -> Dict:
        return self.rescored["rules"][rule_name][set_name]

    def held_out_outcome(self, rule_name: str) -> Dict:
        return {
            "final_validation_log_ratio": self.held_out["per_problem_log_ratios"][rule_name][
                "final_validation_log_ratio"
            ],
            "diverged": self.held_out["per_problem_diverged"][rule_name],
        }

    def ts_indices(self, set_name: str, input_dimensions: Optional[Sequence[int]] = None) -> List[int]:
        return [
            index
            for index, descriptor in enumerate(self.problems(set_name))
            if descriptor["family"] == TEACHER_STUDENT
            and (input_dimensions is None or descriptor["input_dimension"] in input_dimensions)
        ]

    def family_indices(self, set_name: str, family: str) -> List[int]:
        return [index for index, descriptor in enumerate(self.problems(set_name)) if descriptor["family"] == family]


class NewSearch:
    def __init__(self, record: Dict) -> None:
        self.record = record
        self.task_seed = int(record["task_seed"])
        self.candidates = record["candidates"]
        self.selection = record["selection"]

    @property
    def valid_count(self) -> int:
        return 0 if self.selection is None else int(self.selection["valid_candidate_count"])

    @property
    def failed(self) -> bool:
        return self.valid_count == 0

    def problems(self, set_name: str) -> List[Dict]:
        return self.record["problem_sets"][set_name]["problems"]

    def ts_dimension_count(self, set_name: str, input_dimension: int) -> int:
        return sum(
            1
            for descriptor in self.problems(set_name)
            if descriptor["family"] == TEACHER_STUDENT and descriptor["input_dimension"] == input_dimension
        )

    def problems_failing_for_every_candidate(self) -> List[int]:
        failing_sets = [set(failing_indices(candidate["selection"])) for candidate in self.candidates]
        return sorted(set.intersection(*failing_sets)) if failing_sets else []


class Record:
    """Everything that the tables are computed from: the files of the record and the committed run files."""

    def __init__(self, record_directory: str, runs_directory: str) -> None:
        record_by_command = {}
        for command, file_name in (
            ("export-rules", "rules.json.gz"),
            ("rescore", "rescore.json.gz"),
            ("scale", "scale.json.gz"),
            ("windows", "windows.json.gz"),
            ("ablate", "ablate.json.gz"),
        ):
            content = read_json_file(os.path.join(record_directory, file_name))
            record_by_command[command] = {run["run"]: run for run in content["runs"]}
            if command == "scale":
                self.factors = content["factors"]
            if command == "windows":
                self.offsets = content["offsets"]
        self.runs: List[RecordedRun] = []
        for group in (CONFIRMATORY_GROUP, PILOT_GROUP):
            group_directory = os.path.join(runs_directory, group)
            for directory_name in sorted(os.listdir(group_directory)):
                if directory_name.startswith("task_seed_"):
                    self.runs.append(RecordedRun(os.path.join(group_directory, directory_name), record_by_command))
        searches_directory = os.path.join(record_directory, "new_searches")
        self.new_searches: List[NewSearch] = sorted(
            (
                NewSearch(read_json_file(os.path.join(searches_directory, file_name)))
                for file_name in os.listdir(searches_directory)
                if NEW_SEARCH_FILE_PATTERN.match(file_name)
            ),
            key=lambda search: search.task_seed,
        )
        self.pipeline_check = read_json_file(os.path.join(record_directory, "pipeline_check_task_seed_190.json.gz"))

    @property
    def confirmatory_runs(self) -> List[RecordedRun]:
        return [run for run in self.runs if run.is_confirmatory]

    @property
    def pilot_runs(self) -> List[RecordedRun]:
        return [run for run in self.runs if not run.is_confirmatory]

    def runs_where(self, failed: bool, confirmatory_only: bool) -> List[RecordedRun]:
        runs = self.confirmatory_runs if confirmatory_only else self.runs
        return [run for run in runs if run.failed() == failed]


def seeds_of(runs) -> List[int]:
    return [run.task_seed for run in runs]


def table(header: Sequence[str], rows: Sequence[Sequence]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def block_failed_runs(record: Record) -> str:
    lines = []
    method_names = list(record.runs[0].selection["methods"])
    without = []
    for method in method_names:
        confirmatory = [run.task_seed for run in record.confirmatory_runs if run.failed(method)]
        pilot = [run.task_seed for run in record.pilot_runs if run.failed(method)]
        if not confirmatory and not pilot:
            without.append(method)
            continue
        parts = []
        if confirmatory:
            parts.append(
                f"{len(confirmatory)} of the {len(record.confirmatory_runs)} confirmatory runs (task seeds "
                f"{joined(confirmatory)})"
            )
        if pilot:
            parts.append(f"pilot run{'s' if len(pilot) > 1 else ''} {joined(pilot)}")
        lines.append(f"- `{method}`: {' and '.join(parts)};")
    lines.append(f"- none of the other {len(without)} methods in any of the {len(record.runs)} runs.")
    return "\n".join(lines)


def block_records_table(record: Record) -> str:
    rows = []
    for run in record.runs:
        evolved = run.method(EVOLVED)
        constants_only = run.method(CONSTANTS_ONLY)
        long_horizon = run.selection["long_horizon_check"]["rules"][EVOLVED]["valid"]
        rows.append(
            [
                run.label,
                evolved["valid_candidate_count"],
                value_range(evolved["selection_values"]),
                constants_only["valid_candidate_count"],
                "yes" if constants_only["valid_on_selection_problems"][0] else "no",
                run.method("sgd_random_search")["valid_candidate_count"],
                "yes" if long_horizon else "no",
            ]
        )
    header = [
        "task seed",
        "evolved candidates valid on the selection problems, of 10",
        "their selection values, min to max",
        "constants_only candidates valid, of 10",
        "first constants_only candidate valid",
        "sgd_random_search candidates valid, of 10",
        "selected evolved rule valid at 150 steps",
    ]
    return table(header, rows)


def block_records_facts(record: Record) -> str:
    runs = record.runs
    hand_overs = {
        (
            run.method(EVOLVED)["candidate_count"],
            run.method(EVOLVED)["distinct_structure_count"],
            run.method(EVOLVED)["distinct_score_count_on_selection_problems"],
        )
        for run in runs
    }
    generations = [entry for run in runs for entry in run.summary["evolutions"][EVOLVED]["history"]]
    species = Counter(tuple(entry["species_sizes"]) for entry in generations)
    other_runs = record.runs_where(failed=False, confirmatory_only=True)
    failed_runs = record.runs_where(failed=True, confirmatory_only=True)
    valid_counts = sorted(run.method(EVOLVED)["valid_candidate_count"] for run in other_runs)
    first_invalid_in_others = [
        run.task_seed for run in other_runs if not run.method(CONSTANTS_ONLY)["valid_on_selection_problems"][0]
    ]
    first_invalid_in_failed = [
        run.task_seed for run in failed_runs if not run.method(CONSTANTS_ONLY)["valid_on_selection_problems"][0]
    ]
    _, fisher_p = fisher_test(
        [
            [len(first_invalid_in_failed), len(failed_runs) - len(first_invalid_in_failed)],
            [len(first_invalid_in_others), len(other_runs) - len(first_invalid_in_others)],
        ]
    )
    constants_only_valid = [run.method(CONSTANTS_ONLY)["valid_candidate_count"] for run in failed_runs]
    constants_only_index = [run.method(CONSTANTS_ONLY)["selected_candidate_index"] for run in failed_runs]
    long_horizon_valid = [
        run.task_seed for run in failed_runs if run.selection["long_horizon_check"]["rules"][EVOLVED]["valid"]
    ]
    (hand_over,) = hand_overs
    lines = [
        f"- In all {len(runs)} runs the evolved search handed over {hand_over[0]} candidates with {hand_over[1]}"
        f" distinct structures and {hand_over[2]} distinct per-problem scores on the selection problems"
        " (`methods.evolved.candidate_count`, `distinct_structure_count` and"
        " `distinct_score_count_on_selection_problems`).",
        f"- The evolved search is a single population: `summary.json` `evolutions.evolved.history[*].species_sizes`"
        f" is {joined(['`' + json.dumps(list(sizes)) + '`' for sizes in species])} in all {len(generations)}"
        f" generations of the {len(runs)} runs.",
        f"- Valid evolved candidates in the {len(other_runs)} confirmatory runs with a valid one:"
        f" {joined(valid_counts)} (median {median(valid_counts):g}).",
        f"- The first constants_only candidate, the one best on the meta-training problems, is not valid on the"
        f" selection problems in {len(first_invalid_in_failed)} of the {len(failed_runs)} failed confirmatory runs and"
        f" in {len(first_invalid_in_others)} of the {len(other_runs)} others ({joined(first_invalid_in_others)});"
        f" two-sided Fisher exact test p = {p_value(fisher_p)}. In the failed runs constants_only has"
        f" {integer_range(constants_only_valid)} valid candidates, and its selected rule is candidate"
        f" {integer_range(constants_only_index)} (`selected_candidate_index`, counted from 0).",
        f"- At 150 steps the kept evolved rule is valid on the selection problems in"
        f" {len(long_horizon_valid)} of the {len(failed_runs)} failed confirmatory runs ({joined(long_horizon_valid)})"
        " (`long_horizon_check.rules.evolved.valid`).",
    ]
    return "\n".join(lines)


def block_rescoring_check(record: Record) -> str:
    runs = record.runs
    rule_entries = [(run, name, entry) for run in runs for name, entry in run.rescored["rules"].items()]
    selection_equal = sum(
        entry["selection_value_equal_to_record"] and entry["validity_equal_to_record"] for _, _, entry in rule_entries
    )
    held_out_equal = sum(entry["held_out_outcomes_equal_to_record"] for _, _, entry in rule_entries)
    exported = [entry for run in runs for entry in run.exported["rules"].values()]
    round_trip_equal = sum(all(entry["round_trip"].values()) for entry in exported)
    digests_equal = sum(all(run.rescored["problem_digests_equal_to_protocol"].values()) for run in runs)
    paths_equal = sum(run.rescored["checks"]["evolved_per_problem_path_equal_to_batched_path"] for run in runs)
    history_checks = [
        run.rescored["checks"]["evolved_meta_training_value_equal_to_best_history_value"]
        for run in runs
        if run.rescored["checks"]["evolved_meta_training_value_equal_to_best_history_value"] is not None
    ]
    held_out_problem_count = len(runs[0].problems("held_out"))
    pipeline = record.pipeline_check
    lines = [
        f"- In {digests_equal} of the {len(runs)} runs the four problem sets drawn at the run's task seed have the"
        " seeds and the problem digests of `protocol.json` (`problem_sets.<set>.problem_digests`); the commands"
        " stop when one differs.",
        f"- rescore: {selection_equal} of the {len(rule_entries)} rules (22 per run) give the recorded selection value"
        " of the selected candidate bit for bit and its recorded validity flag (`selection.json`"
        " `methods.<method>.selected_selection_value`, `selection_values` and `valid_on_selection_problems`;"
        " `rescore.json.gz` keys `selection_value_equal_to_record` and `validity_equal_to_record`). On the"
        f" {held_out_problem_count} held-out problems at 30 steps the four log ratios and the divergence flag of every"
        f" problem equal `per_problem_log_ratios.json.gz` for {held_out_equal} of the {len(rule_entries)} rules"
        " (`held_out_outcomes_equal_to_record`).",
        f"- export-rules: for {round_trip_equal} of the {len(exported)} genomes the genome rebuilt from its JSON has"
        " the formula, the content key, the probe values and the outcomes on the selection problems of the pickled"
        " genome, and the formula is the one in `selection.json` `methods.<method>.rule` (`rules.json.gz` key"
        " `round_trip`).",
        f"- The per-problem scoring path gives the outcomes of the batched path for the evolved rule in {paths_equal}"
        f" of the {len(runs)} runs; in the {len(history_checks)} runs whose evolved rule is the first candidate (the"
        f" failed runs among them) its meta-training value is the best value of the history of its evolution in"
        f" {sum(history_checks)} (`rescore.json.gz` `checks`).",
        f"- At task seed {pipeline['pipeline_arguments']['task_seed']} with"
        f" {pipeline['pipeline_arguments']['rules_per_search']} rules per search and otherwise the settings of the"
        " confirmatory runs, the full pipeline (evolve_update_rules.py) and new-search give the same problem digests,"
        " fixed weighting, history of the evolution, selection values, validity flags, selected index and selected"
        " rule (formula and content key) for the evolved search (`pipeline_check_task_seed_190.json.gz`: "
        f"{sum(pipeline['comparison'].values())} of the {len(pipeline['comparison'])} comparisons equal).",
    ]
    return "\n".join(lines)


def block_failing_problems(record: Record) -> str:
    rows = []
    for run in record.runs_where(failed=True, confirmatory_only=False):
        outcome = run.outcome(EVOLVED, "selection")
        descriptors = run.problems("selection")
        text = describe_failures(descriptors, failing_indices(outcome), outcome)
        family_failures = [
            f"{FAMILY_LABELS[family]} family mean of r {number(mean)}, not below 0"
            for family, mean in outcome["family_means"].items()
            if not mean < 0.0
        ]
        if family_failures:
            text += "; " + "; ".join(family_failures)
        recorded_value = run.method(EVOLVED)["selected_selection_value"]
        rows.append([run.label, number(recorded_value), text])
    return table(
        ["task seed", "selection value, recorded = re-scored", "failing problems: family index, d, outcome"], rows
    )


def confirmatory_failing_outcomes(record: Record):
    outcomes = []
    for run in record.runs_where(failed=True, confirmatory_only=True):
        outcome = run.outcome(EVOLVED, "selection")
        for index in failing_indices(outcome):
            outcomes.append((outcome["final_validation_log_ratio"][index], outcome["diverged"][index]))
    return outcomes


def block_failing_outcomes(record: Record) -> str:
    failed_runs = record.runs_where(failed=True, confirmatory_only=True)
    outcomes = confirmatory_failing_outcomes(record)
    rises = [log_ratio for log_ratio, diverged in outcomes if not diverged]
    divergences = [log_ratio for log_ratio, diverged in outcomes if diverged]
    mean_failures = [
        run.task_seed
        for run in failed_runs
        if any(not mean < 0.0 for mean in run.outcome(EVOLVED, "selection")["family_means"].values())
    ]
    return (
        f"In the {len(failed_runs)} failed confirmatory runs the kept rule has {len(outcomes)} failing outcomes on the"
        f" selection problems: {len(divergences)} divergences and {len(rises)} rises without divergence, with r from"
        f" {value_range(rises)}, a final validation loss {times(min(rises))} to {times(max(rises))} times the initial"
        f" one. Only run{'s' if len(mean_failures) > 1 else ''}"
        f" {joined(mean_failures)} also fail{'' if len(mean_failures) > 1 else 's'} the family-mean condition."
    )


def failure_count(runs: Sequence[RecordedRun], outcome_of, indices_of) -> tuple:
    failing = total = 0
    for run in runs:
        outcome = outcome_of(run)
        for index in indices_of(run):
            total += 1
            failing += fails(outcome["final_validation_log_ratio"][index], outcome["diverged"][index])
    return failing, total


def block_failing_by_kind(record: Record) -> str:
    failed_runs = record.runs_where(failed=True, confirmatory_only=True)
    other_runs = record.runs_where(failed=False, confirmatory_only=True)

    def selection_outcome(run):
        return run.outcome(EVOLVED, "selection")

    def held_out_outcome(run):
        return run.held_out_outcome(EVOLVED)

    kinds = [
        ("TS selection, d = 1", selection_outcome, lambda run: run.ts_indices("selection", [1])),
        ("TS selection, d = 2", selection_outcome, lambda run: run.ts_indices("selection", [2])),
        ("TS selection, d = 3 to 10", selection_outcome, lambda run: run.ts_indices("selection", range(3, 11))),
        ("LS selection", selection_outcome, lambda run: run.family_indices("selection", LEAST_SQUARES)),
        ("TS held-out, 30 steps, d = 1", held_out_outcome, lambda run: run.ts_indices("held_out", [1])),
        ("TS held-out, 30 steps, d = 2 to 10", held_out_outcome, lambda run: run.ts_indices("held_out", range(2, 11))),
        ("LS held-out, 30 steps", held_out_outcome, lambda run: run.family_indices("held_out", LEAST_SQUARES)),
        (
            "mixture held-out, 30 steps",
            held_out_outcome,
            lambda run: run.family_indices("held_out", "mixture_classification_streaming"),
        ),
    ]
    rows = []
    for label, outcome_of, indices_of in kinds:
        cells = [label]
        for runs in (failed_runs, other_runs):
            failing, total = failure_count(runs, outcome_of, indices_of)
            cells.append(f"{failing}/{total}")
        rows.append(cells)
    header = [
        "problems",
        f"kept rule of the {len(failed_runs)} failed runs",
        f"selected rule of the {len(other_runs)} other runs",
    ]
    d1_failing, d1_total = failure_count(failed_runs, selection_outcome, lambda run: run.ts_indices("selection", [1]))
    other_failing, other_total = failure_count(
        failed_runs, selection_outcome, lambda run: run.ts_indices("selection", range(2, 11))
    )
    odds_ratio, fisher_p = fisher_test(
        [[d1_failing, d1_total - d1_failing], [other_failing, other_total - other_failing]]
    )
    mixture_failing, mixture_total = failure_count(
        record.runs, held_out_outcome, lambda run: run.family_indices("held_out", "mixture_classification_streaming")
    )
    return (
        table(header, rows)
        + "\n\nTwo-sided Fisher exact test of d = 1 against d of 2 to 10 on the TS selection problems of the failed"
        f" runs: {d1_failing} of {d1_total} against {other_failing} of {other_total}, odds ratio"
        f" {odds_ratio:.0f}, p = {p_value(fisher_p)}. On the held-out family mixture_classification_streaming the"
        f" selected evolved rule fails on {mixture_failing} of the {mixture_total} problems of the {len(record.runs)}"
        " runs."
    )


def held_out_failures_of_training_families(run: RecordedRun, method: str) -> int:
    outcome = run.held_out_outcome(run.rule_name(method))
    indices = run.family_indices("held_out", TEACHER_STUDENT) + run.family_indices("held_out", LEAST_SQUARES)
    return sum(fails(outcome["final_validation_log_ratio"][index], outcome["diverged"][index]) for index in indices)


def block_held_out_of_other_runs(record: Record) -> str:
    other_runs = record.runs_where(failed=False, confirmatory_only=True)
    failing_runs = [run.task_seed for run in other_runs if held_out_failures_of_training_families(run, EVOLVED)]
    failures = sum(held_out_failures_of_training_families(run, EVOLVED) for run in other_runs)
    per_run = len(other_runs[0].family_indices("held_out", TEACHER_STUDENT)) + len(
        other_runs[0].family_indices("held_out", LEAST_SQUARES)
    )
    d1_failing, d1_total = failure_count(
        other_runs, lambda run: run.held_out_outcome(EVOLVED), lambda run: run.ts_indices("held_out", [1])
    )
    comparator_texts = []
    for method in HELD_OUT_COMPARATORS[1:]:
        run_count = sum(1 for run in other_runs if held_out_failures_of_training_families(run, method))
        method_failures = sum(held_out_failures_of_training_families(run, method) for run in other_runs)
        name = "the best tuned seed rule" if method == BEST_TUNED_SEED else method
        comparator_texts.append(f"{run_count} ({method_failures} failures) for {name}")
    return (
        f"In the {len(other_runs)} confirmatory runs with a valid evolved candidate, the selected evolved rule fails"
        f" on at least one of the {per_run} held-out problems of the training families at 30 steps in"
        f" {len(failing_runs)} runs ({joined(failing_runs)}), with {failures} failures in {per_run * len(other_runs)}"
        f" problems, {d1_failing} of them on the {d1_total} TS held-out problems with d = 1. Of the same"
        f" {len(other_runs)} runs, the selected rule fails on at least one of these problems in"
        f" {joined(comparator_texts)} (recorded `per_problem_log_ratios.json.gz`)."
    )


def block_curvature(record: Record) -> str:
    values_by_dimension: Dict[int, List[float]] = {}
    for run in record.runs:
        for index in run.ts_indices("selection"):
            descriptor = run.problems("selection")[index]
            values_by_dimension.setdefault(descriptor["input_dimension"], []).append(
                descriptor["initial_validation_hessian_largest_eigenvalue"]
            )
    rows = [
        [dimension, len(values), f"{number(median(values), 2)} ({value_range(values, 2)})"]
        for dimension, values in sorted(values_by_dimension.items())
    ]
    outcomes = []  # (eigenvalue, d, initial loss, fails)
    for run in record.runs:
        for set_name, outcome in (
            ("selection", run.outcome(EVOLVED, "selection")),
            ("held_out", run.held_out_outcome(EVOLVED)),
        ):
            for index in run.ts_indices(set_name):
                descriptor = run.problems(set_name)[index]
                outcomes.append(
                    (
                        descriptor["initial_validation_hessian_largest_eigenvalue"],
                        descriptor["input_dimension"],
                        descriptor["initial_validation_loss"],
                        fails(outcome["final_validation_log_ratio"][index], outcome["diverged"][index]),
                    )
                )
    failing = [entry for entry in outcomes if entry[3]]
    others = [entry for entry in outcomes if not entry[3]]
    auc_eigenvalue = area_under_curve([entry[0] for entry in failing], [entry[0] for entry in others])
    auc_dimension = area_under_curve([-entry[1] for entry in failing], [-entry[1] for entry in others])
    auc_loss = area_under_curve([entry[2] for entry in failing], [entry[2] for entry in others])
    d1_failing = [entry[0] for entry in failing if entry[1] == 1]
    d1_others = [entry[0] for entry in others if entry[1] == 1]
    auc_d1 = area_under_curve(d1_failing, d1_others)
    header = [
        "d",
        f"TS selection problems of the {len(record.runs)} runs",
        "largest eigenvalue of the Hessian of the validation loss at the initial parameters, median (min to max)",
    ]
    return (
        table(header, rows)
        + f"\n\nOver the {len(outcomes)} TS outcomes of the selected evolved rules of the {len(record.runs)} runs"
        f" (selection problems re-scored, held-out problems at 30 steps as recorded; {len(failing)} failing) the area"
        f" under the ROC curve for a failure is {number(auc_eigenvalue)} for this eigenvalue, {number(auc_dimension)}"
        f" for -d and {number(auc_loss)} for the initial validation loss. Among the"
        f" {len(d1_failing) + len(d1_others)} outcomes with d = 1 ({len(d1_failing)} failing) it is"
        f" {number(auc_d1)} for the eigenvalue."
    )


def cap_unit(outcome: Dict, ts_indices: Sequence[int], fixed_weighting: Dict) -> tuple:
    """u of Table 6 for the rule of ``outcome`` on the selection problems: the change of the selection value when
    one TS selection problem goes from the median r of the rule's other TS problems to the cap. Returns u, the TS
    indices on which the rule fails, that median and the weight of one TS problem in the selection value."""
    failing = [index for index in failing_indices(outcome) if index in ts_indices]
    typical = median([outcome["final_validation_log_ratio"][index] for index in ts_indices if index not in failing])
    family_count = len(fixed_weighting["scale"])
    scale = fixed_weighting["scale"][TEACHER_STUDENT]["final_validation_log_ratio"]
    weight = 1.0 / (family_count * len(ts_indices) * scale)
    return (ure.LOG_RATIO_CAP - typical) * weight, failing, typical, weight


def candidate_units(run: RecordedRun) -> Dict:
    """The selection values of the evolved candidates of a failed run in units of the change that one TS selection
    problem at the cap makes, counted from the value that the kept rule would have with its failing TS problems at
    the median of its other TS problems."""
    outcome = run.outcome(EVOLVED, "selection")
    unit, failing, typical, weight = cap_unit(outcome, run.ts_indices("selection"), run.selection["fixed_weighting"])
    kept_value = outcome["selection_value"]
    base = kept_value - sum(outcome["final_validation_log_ratio"][index] - typical for index in failing) * weight
    values = run.method(EVOLVED)["selection_values"]
    positions = [(value - base) / unit for value in values]
    return {
        "failing_ts_count": len(failing),
        "unit": unit,
        "span": max(values) - min(values),
        "positions": positions,
        "kept_position": (kept_value - base) / unit,
    }


def block_candidate_spread(record: Record) -> str:
    rows = []
    clustered, spread = [], []
    for run in record.runs_where(failed=True, confirmatory_only=False):
        units = candidate_units(run)
        position_span = max(units["positions"]) - min(units["positions"])
        if position_span < 0.1:
            clustered.append(run.task_seed)
        if position_span >= 1.0:
            spread.append((run.task_seed, units["span"], position_span))
        rows.append(
            [
                run.label,
                units["failing_ts_count"],
                number(units["unit"]),
                number(units["kept_position"], 2),
                f"{number(min(units['positions']), 2)} to {number(max(units['positions']), 2)}",
                number(units["span"], 2),
                number(position_span, 2),
            ]
        )
    header = [
        "task seed",
        "TS selection problems on which the kept rule fails",
        "one TS problem at the cap, in selection-value units",
        "kept rule, in these units",
        "the 10 candidates, in these units",
        "span of the 10 selection values",
        "span in units",
    ]
    spread_seeds = [entry[0] for entry in spread]
    return (
        table(header, rows)
        + f"\n\nThe 10 values lie within 0.1 unit of each other in {len(clustered)} runs ({joined(clustered)}). In"
        f" {len(spread)} runs ({joined(spread_seeds)}) they span {value_range([entry[1] for entry in spread], 2)}"
        f" in selection-value units, which is {value_range([entry[2] for entry in spread], 2)} times the change"
        " that one TS problem at the cap makes."
    )


def block_ablation(record: Record) -> str:
    rows = []
    formulas = []
    same_counts = Counter()
    failed_runs = record.runs_where(failed=True, confirmatory_only=False)
    for run in failed_runs:
        kept_failing = failing_indices(run.outcome(EVOLVED, "selection"))
        descriptors = run.problems("selection")
        cells = [run.label, joined([problem_label(descriptors[index]) for index in kept_failing])]
        for ablation in ABLATIONS:
            summary = run.ablated["variants"][ablation]
            variant_failing = [entry[0] for entry in summary["selection"]["failing_problems"]]
            if variant_failing == kept_failing:
                same_counts[ablation] += 1
                cells.append("the same")
            else:
                cells.append(joined([problem_label(descriptors[index]) for index in variant_failing]))
        cells.append("yes" if run.ablated["variants"][ABLATIONS[1]]["meta_training"]["valid"] else "no")
        rows.append(cells)
        formulas.append(f"# task seed {run.label}\n{run.ablated['variants'][ABLATIONS[1]]['rule']}")
    header = [
        "task seed",
        "the kept rule fails on",
        "inputs parameter, loss, previous_loss and step disconnected",
        "also every bias 0",
        "also identity for tanh and clamp",
        "second variant valid on meta-training",
    ]
    counts = joined(
        [
            f"{same_counts[ablation]} of {len(failed_runs)} ({label})"
            for ablation, label in zip(ABLATIONS, ("first variant", "second variant", "third variant"))
        ]
    )
    other_runs = record.runs_where(failed=False, confirmatory_only=False)
    second_failures, first_too = [], []
    for run in other_runs:
        variants = run.ablated["variants"]
        if variants[ABLATIONS[1]]["selection"]["valid"]:
            continue
        descriptors = run.problems("selection")
        failing = variants[ABLATIONS[1]]["selection"]["failing_problems"]
        failure_text = (
            f"all {len(descriptors)} selection problems"
            if len(failing) == len(descriptors)
            else summary_failures_text(descriptors, variants[ABLATIONS[1]]["selection"])
        )
        second_failures.append(f"at {run.label}{' it fails' if not second_failures else ''} on {failure_text}")
        if not variants[ABLATIONS[0]]["selection"]["valid"]:
            first_too.append(run.label)
    second_meta_invalid = [
        run.label for run in other_runs if not run.ablated["variants"][ABLATIONS[1]]["meta_training"]["valid"]
    ]
    third_invalid = [run.label for run in other_runs if not run.ablated["variants"][ABLATIONS[2]]["selection"]["valid"]]
    other_text = (
        f"In the {len(other_runs)} runs with a valid evolved candidate, whose selected rule is valid on its selection"
        " problems, the second variant is "
        + (
            f"not valid there in {len(second_failures)}: {'; '.join(second_failures)}."
            if second_failures
            else "valid there in all of them."
        )
        + (f" The first variant is not valid there either at {joined(first_too)}." if first_too else "")
        + " The second variant is"
        + (
            f" not valid on the meta-training problems at {joined(second_meta_invalid)}"
            if second_meta_invalid
            else " valid on the meta-training problems in all of them"
        )
        + f", and the third variant is not valid on the selection problems in {len(third_invalid)} of the"
        f" {len(other_runs)} ({joined(third_invalid)})."
    )
    return (
        table(header, rows)
        + f"\n\nThe variants fail on exactly the problems of the kept rule in {counts}. {other_text} The second"
        " variant of each kept rule (`ablate.json.gz` `variants.inputs_disconnected_and_biases_zero.rule`):"
        "\n\n```text\n" + "\n".join(formulas) + "\n```"
    )


def scale_margins(run: RecordedRun, method: str, set_name: str = "meta_training") -> Optional[float]:
    return largest_valid_factor_from_one(run.scaled["rules"][method]["by_factor"], set_name)


def block_step_scale(record: Record) -> str:
    rows = []
    for run in record.runs:
        evolved = run.scaled["rules"][EVOLVED]["by_factor"]
        evolved_margin = scale_margins(run, EVOLVED)
        nesterov_margin = scale_margins(run, "nesterov_random_search")
        rows.append(
            [
                run.label,
                "yes" if run.failed() else "no",
                factor_text(evolved_margin),
                factor_text(largest_valid_factor_below_one(evolved, "selection")) if run.failed() else "-",
                factor_text(nesterov_margin),
                factor_text(scale_margins(run, "nesterov_random_search", "selection")),
                factor_text(scale_margins(run, "momentum_random_search")),
                number(evolved_margin / nesterov_margin, 2),
            ]
        )
    header = [
        "task seed",
        "failed selection",
        "evolved: largest f valid on meta-training",
        "evolved: largest f below 1 valid on selection",
        "nesterov_random_search: largest f valid on meta-training",
        "nesterov_random_search: largest f valid on selection",
        "momentum_random_search: largest f valid on meta-training",
        "evolved / nesterov_random_search, on meta-training",
    ]
    return table(header, rows)


def invalid_factors_below_one(summaries_by_factor: Dict[str, Dict], set_name: str) -> List[float]:
    return sorted(
        float(key)
        for key, summary in summaries_by_factor.items()
        if float(key) < 1.0 and not summary[set_name]["valid"]
    )


def valid_again_above_one(summaries_by_factor: Dict[str, Dict], set_name: str) -> Optional[tuple]:
    """For a rule whose validity on the set changes more than once among the factors from 1 upward: the factors
    at which it is not valid before the last factor at which it is, and the factors at which it is valid after
    the first at which it is not; None otherwise."""
    validity = [
        (factor, summaries_by_factor[factor_key(factor)][set_name]["valid"])
        for factor in sorted(float(key) for key in summaries_by_factor)
        if factor >= 1.0
    ]
    first_invalid = next((factor for factor, valid in validity if not valid), None)
    if first_invalid is None:
        return None
    valid_after = [factor for factor, valid in validity if valid and factor > first_invalid]
    if not valid_after:
        return None
    invalid_before = [factor for factor, valid in validity if not valid and factor < max(valid_after)]
    return invalid_before, valid_after


def factors_text(factors: Sequence[float]) -> str:
    return joined([f"{factor:g}" for factor in factors])


def block_step_scale_facts(record: Record) -> str:
    runs = record.runs
    invalid_at = {
        factor: [
            run.task_seed
            for run in runs
            if not run.scaled["rules"][EVOLVED]["by_factor"][factor_key(factor)]["meta_training"]["valid"]
        ]
        for factor in (1.1, 1.2, 1.3)
    }
    lowest_at_one = 0
    for run in runs:
        by_factor = run.scaled["rules"][EVOLVED]["by_factor"]
        valid_factors = [float(key) for key, summary in by_factor.items() if summary["meta_training"]["valid"]]
        best = min(valid_factors, key=lambda factor: by_factor[factor_key(factor)]["meta_training"]["selection_value"])
        lowest_at_one += best == 1.0
    failed_runs = [run for run in runs if run.failed()]
    other_runs = [run for run in runs if not run.failed()]
    failed_confirmatory = [run for run in failed_runs if run.is_confirmatory]
    other_confirmatory = [run for run in other_runs if run.is_confirmatory]

    def margins(group, method, set_name="meta_training"):
        return [scale_margins(run, method, set_name) for run in group]

    def evolved_to_nesterov(group):
        return [scale_margins(run, EVOLVED) / scale_margins(run, "nesterov_random_search") for run in group]

    def nesterov_meta_training_to_selection(group):
        return [
            scale_margins(run, "nesterov_random_search") / scale_margins(run, "nesterov_random_search", "selection")
            for run in group
        ]

    def p_values(statistic) -> str:
        """The test of the failed runs against the others over all runs and over the confirmatory runs."""
        return (
            f"p = {p_value(mann_whitney_p(statistic(failed_runs), statistic(other_runs)))}; over the"
            f" {len(failed_confirmatory) + len(other_confirmatory)} confirmatory runs, {len(failed_confirmatory)}"
            f" against {len(other_confirmatory)}, p ="
            f" {p_value(mann_whitney_p(statistic(failed_confirmatory), statistic(other_confirmatory)))}"
        )

    below_one = {}
    valid_up_to_it = 0
    for run in failed_runs:
        by_factor = run.scaled["rules"][EVOLVED]["by_factor"]
        factor = largest_valid_factor_below_one(by_factor, "selection")
        below_one.setdefault(factor, []).append(run.label)
        valid_below_one = {
            float(key) for key, summary in by_factor.items() if float(key) < 1.0 and summary["selection"]["valid"]
        }
        valid_up_to_it += factor is not None and valid_below_one == {
            float(grid_factor) for grid_factor in record.factors if grid_factor <= factor
        }
    below_one_text = "; ".join(
        f"{factor_text(factor)} at {joined(seeds)}" for factor, seeds in sorted(below_one.items(), reverse=True)
    )
    # Selected rules that are valid on their selection problems at f = 1 but not at a factor below 1.
    not_monotone, deciding = [], []
    for method in COMPARED_METHODS:
        for run in runs:
            by_factor = run.scaled["rules"][method]["by_factor"]
            if not by_factor[factor_key(1.0)]["selection"]["valid"]:
                continue
            factors = invalid_factors_below_one(by_factor, "selection")
            if not factors:
                continue
            not_monotone.append((method, run, factors))
            for factor in factors:
                entries = by_factor[factor_key(factor)]["selection"]["failing_problems"]
                deciding.append((method, run, [run.problems("selection")[entry[0]] for entry in entries]))
    method_texts = []
    for method in COMPARED_METHODS:
        name = "the best tuned seed rule" if method == BEST_TUNED_SEED else method
        cases = [
            f"{run.task_seed} ({'pilot; ' if not run.is_confirmatory else ''}at {factors_text(factors)})"
            for entry_method, run, factors in not_monotone
            if entry_method == method
        ]
        method_texts.append(f"{name}: {joined(cases)}" if cases else f"{name}: none")
    one_ts_problem = all(len(problems) == 1 and problems[0]["family"] == TEACHER_STUDENT for *_, problems in deciding)
    if one_ts_problem:
        exceptions = sorted(
            {
                (method, run.label, problems[0]["input_dimension"])
                for method, run, problems in deciding
                if problems[0]["input_dimension"] != 1
            }
        )
        deciding_text = "At each of these factors the rule fails on one TS selection problem, with d = 1" + (
            " except for "
            + joined([f"{method} at {label} (d = {dimension})" for method, label, dimension in exceptions])
            if exceptions
            else ""
        )
    else:
        deciding_text = "At these factors the rules fail on " + joined(
            [f"{problem_label(problem)}" for *_, problems in deciding for problem in problems]
        )
    # The evolved cases that fail at f = 1.1 on a problem on which they fail below 1.
    evolved_cases = [(run, factors) for method, run, factors in not_monotone if method == EVOLVED]
    same_problem_at_1_1 = []
    for run, factors in evolved_cases:
        by_factor = run.scaled["rules"][EVOLVED]["by_factor"]
        below = {
            entry[0] for factor in factors for entry in by_factor[factor_key(factor)]["selection"]["failing_problems"]
        }
        above = {entry[0] for entry in by_factor[factor_key(1.1)]["selection"]["failing_problems"]}
        same_problem_at_1_1.append(bool(below & above))
    new_candidates = [candidate for search in record.new_searches for candidate in search.candidates]
    new_valid_at_one = [
        candidate for candidate in new_candidates if candidate["scaled"][factor_key(1.0)]["selection"]["valid"]
    ]
    new_losing = [
        candidate for candidate in new_valid_at_one if invalid_factors_below_one(candidate["scaled"], "selection")
    ]
    above_one = []
    for set_name, set_text in (("selection", "selection"), ("meta_training", "meta-training")):
        for run in runs:
            result = valid_again_above_one(run.scaled["rules"][EVOLVED]["by_factor"], set_name)
            if result is not None:
                invalid_before, valid_after = result
                above_one.append(
                    f"on the {set_text} problems at {run.label} (valid at {factors_text(valid_after)}, not at"
                    f" {factors_text(invalid_before)})"
                )
    invalid_somewhere = set(invalid_at[1.1]) | set(invalid_at[1.2]) | set(invalid_at[1.3])
    wide_margin = [run for run in other_runs if scale_margins(run, EVOLVED) >= 1.3]
    narrow_other = [run for run in other_runs if scale_margins(run, EVOLVED) < 1.3]
    nesterov_selection_above = [
        run.label
        for run in runs
        if scale_margins(run, "nesterov_random_search", "selection") > scale_margins(run, "nesterov_random_search")
    ]
    lines = [
        f"- The selected evolved rule (the kept one in the failed runs) is not valid on its meta-training problems at"
        f" f = 1.1 in {len(invalid_at[1.1])} of the {len(runs)} runs, at 1.2 in {len(invalid_at[1.2])} and at 1.3 in"
        f" {len(invalid_at[1.3])}; at one or more of the three in {len(invalid_somewhere)}. Among the factors of the"
        " grid at which it is valid there, its meta-training selection value is lowest at f = 1 in"
        f" {lowest_at_one} of the {len(runs)} runs.",
        "- The largest factor of the grid below 1 at which the kept rule of a failed run is valid on its selection"
        f" problems: {below_one_text}. "
        + (
            "In each failed run"
            if valid_up_to_it == len(failed_runs)
            else f"In {valid_up_to_it} of the {len(failed_runs)} failed runs"
        )
        + " the kept rule is valid there at every factor of the grid up to that one and at none between it and 1.",
        "- Of the selected rules that are valid on their selection problems at f = 1, these are not valid there at"
        f" one or more factors of the grid below 1: {'; '.join(method_texts)}. {deciding_text}. The evolved rules"
        f" among them fail at f = 1.1 too on a problem on which they fail below 1 in {sum(same_problem_at_1_1)} of"
        f" the {len(evolved_cases)}. Of the {len(new_valid_at_one)} candidates of the new searches that are valid on"
        f" their selection problems at f = 1, {len(new_losing) if new_losing else 'none'}"
        f" lose{'s' if len(new_losing) < 2 else ''} that validity at a factor of the grid below 1.",
        "- Above f = 1 the selected evolved rule is valid again after a factor at which it is not valid "
        + (f"in {len(above_one)} cases: {joined(above_one)}" if above_one else "in no run")
        + ".",
        f"- The largest f valid on meta-training of the evolved rule is {factor_range(margins(failed_runs, EVOLVED))}"
        f" in the {len(failed_runs)} failed runs, {factor_range(margins(narrow_other, EVOLVED))} in"
        f" {len(narrow_other)} of the {len(other_runs)} others and {factor_range(margins(wide_margin, EVOLVED))} in"
        f" {joined(seeds_of(wide_margin))}. Two-sided exact permutation Mann-Whitney U test, with midranks for ties"
        f" and p twice the smaller tail probability, of the {len(failed_runs)} failed runs against the"
        f" {len(other_runs)} others: {p_values(lambda group: margins(group, EVOLVED))}. The tests below are the same.",
    ]
    for method in ("nesterov_random_search", "momentum_random_search"):
        lines.append(
            f"- The largest f valid on meta-training of the selected {method} rule is"
            f" {factor_range(margins(failed_runs, method))} in the {len(failed_runs)} failed runs and"
            f" {factor_range(margins(other_runs, method))} in the {len(other_runs)} others"
            f" ({p_values(lambda group: margins(group, method))})."
        )
    lines.extend(
        [
            "- The ratio of the two margins on meta-training, evolved to nesterov_random_search, is"
            f" {value_range(evolved_to_nesterov(failed_runs), 2)} in the {len(failed_runs)} failed runs and"
            f" {value_range(evolved_to_nesterov(other_runs), 2)} in the {len(other_runs)} others"
            f" ({p_values(evolved_to_nesterov)}).",
            "- The largest f valid on selection of the selected nesterov_random_search rule is"
            f" {factor_range(margins(failed_runs, 'nesterov_random_search', 'selection'))} in the"
            f" {len(failed_runs)} failed runs and {factor_range(margins(other_runs, 'nesterov_random_search', 'selection'))}"
            f" in the {len(other_runs)} others; it is larger than the largest f valid on meta-training of the same rule"
            f" in {len(nesterov_selection_above)} runs ({joined(nesterov_selection_above)}). The ratio of the two"
            " margins of this rule, meta-training to selection, is"
            f" {value_range(nesterov_meta_training_to_selection(failed_runs), 2)} in the {len(failed_runs)} failed runs"
            f" and {value_range(nesterov_meta_training_to_selection(other_runs), 2)} in the {len(other_runs)} others"
            f" ({p_values(nesterov_meta_training_to_selection)}).",
        ]
    )
    return "\n".join(lines)


def failing_sets(search: NewSearch) -> List[tuple]:
    """The distinct sets of selection problems on which the candidates of a search fail (empty for a valid one)."""
    return sorted({tuple(failing_indices(candidate["selection"])) for candidate in search.candidates})


def span_in_units(search: NewSearch) -> float:
    """The span of the selection values of the candidates of a search in units u of Table 6, with the first
    candidate as the kept rule."""
    ts_indices = [
        index
        for index, descriptor in enumerate(search.problems("selection"))
        if descriptor["family"] == TEACHER_STUDENT
    ]
    unit, *_ = cap_unit(search.candidates[0]["selection"], ts_indices, search.record["fixed_weighting"])
    values = search.selection["selection_values"]
    return (max(values) - min(values)) / unit


def largest_ts_eigenvalue(descriptors: Sequence[Dict]) -> float:
    return max(
        descriptor["initial_validation_hessian_largest_eigenvalue"]
        for descriptor in descriptors
        if descriptor["family"] == TEACHER_STUDENT
    )


def common_failure_text(descriptor: Dict) -> str:
    if descriptor["family"] == TEACHER_STUDENT:
        return (
            f"{problem_label(descriptor)} (d = {descriptor['input_dimension']},"
            f" {number(descriptor['initial_validation_hessian_largest_eigenvalue'], 2)})"
        )
    return f"{problem_label(descriptor)} ({number(descriptor['training_loss_largest_hessian_eigenvalue'], 2)})"


def block_new_searches(record: Record) -> str:
    rows = []
    for search in record.new_searches:
        species = {tuple(entry["species_sizes"]) for entry in search.record["evolution"]["history"]}
        descriptors = search.problems("selection")
        common = [common_failure_text(descriptors[index]) for index in search.problems_failing_for_every_candidate()]
        scaled_selection = sum(candidate["scaled"]["0.7"]["selection"]["valid"] for candidate in search.candidates)
        scaled_meta = sum(candidate["scaled"]["0.7"]["meta_training"]["valid"] for candidate in search.candidates)
        rows.append(
            [
                search.task_seed,
                search.valid_count,
                joined(["[" + ", ".join(str(size) for size in sizes) + "]" for sizes in sorted(species)]),
                search.ts_dimension_count("meta_training", 1),
                search.ts_dimension_count("selection", 1),
                number(largest_ts_eigenvalue(search.problems("meta_training")), 2),
                joined(common) if common else "-",
                len(failing_sets(search)),
                number(span_in_units(search), 2),
                scaled_selection,
                scaled_meta,
            ]
        )
    header = [
        "task seed",
        "candidates valid on the selection problems, of 10",
        "species sizes",
        "TS meta-training problems with d = 1",
        "TS selection problems with d = 1",
        "largest eigenvalue of the TS meta-training problems",
        "selection problems on which all 10 fail (d, eigenvalue)",
        "distinct sets of selection problems on which the 10 fail",
        "span of the 10 selection values in units u",
        "valid on selection at f = 0.7",
        "valid on meta-training at f = 0.7",
    ]
    return (
        table(header, rows)
        + "\n\nEigenvalue: the largest eigenvalue of the Hessian of the validation loss at the initial parameters of a"
        " TS problem (`problem_sets.<set>.problems[].initial_validation_hessian_largest_eigenvalue`), and of the"
        " Hessian of the training loss of an LS problem. Distinct sets: the number of distinct sets of selection"
        " problems on which the candidates fail, the empty set of a valid candidate included. u: the change of the"
        " selection value when one TS selection problem goes from the median r of the first candidate's other TS"
        " selection problems to the cap, as in Table 6."
    )


def block_new_search_facts(record: Record) -> str:
    searches = record.new_searches
    failed = [search for search in searches if search.failed]
    confirmatory = record.confirmatory_runs
    confirmatory_failed = [run for run in confirmatory if run.failed()]
    _, fisher_p = fisher_test(
        [
            [len(failed), len(searches) - len(failed)],
            [len(confirmatory_failed), len(confirmatory) - len(confirmatory_failed)],
        ]
    )
    pair_kinds = Counter()
    rises = []
    divergences = 0
    for search in failed:
        descriptors = search.problems("selection")
        for candidate in search.candidates:
            outcome = candidate["selection"]
            for index in failing_indices(outcome):
                descriptor = descriptors[index]
                if descriptor["family"] == TEACHER_STUDENT:
                    dimension = descriptor["input_dimension"]
                    pair_kinds["d = 1" if dimension == 1 else "d = 2" if dimension == 2 else "d = 3 to 10"] += 1
                else:
                    pair_kinds["LS"] += 1
                if outcome["diverged"][index]:
                    divergences += 1
                else:
                    rises.append(outcome["final_validation_log_ratio"][index])
    same_set = [search for search in searches if len(failing_sets(search)) == 1]
    same_set_failed = [search for search in same_set if search.failed]
    several_sets = [search for search in searches if len(failing_sets(search)) > 1]
    spans = {search.task_seed: span_in_units(search) for search in searches}
    wide = [search for search in searches if spans[search.task_seed] >= 1.0]
    candidate_count = sum(len(search.candidates) for search in searches)
    all_candidates = [candidate for search in searches for candidate in search.candidates]
    scaled_rows = []
    for factor in NEW_SEARCH_TABLE_FACTORS:
        key = factor_key(factor)
        valid_on_selection = sum(candidate["scaled"][key]["selection"]["valid"] for candidate in all_candidates)
        valid_on_meta_training = sum(candidate["scaled"][key]["meta_training"]["valid"] for candidate in all_candidates)
        scaled_rows.append(
            [f"{factor:g}", f"{valid_on_selection}/{candidate_count}", f"{valid_on_meta_training}/{candidate_count}"]
        )

    def not_monotone_at_0_7(candidate) -> bool:
        meta_training_validity = {
            key: candidate["scaled"][key]["meta_training"]["valid"] for key in ("0.5", "0.7", "1.0")
        }
        return meta_training_validity["0.5"] and meta_training_validity["1.0"] and not meta_training_validity["0.7"]

    not_monotone = [search.task_seed for search in searches if any(not_monotone_at_0_7(c) for c in search.candidates)]
    not_monotone_count = sum(not_monotone_at_0_7(c) for search in searches for c in search.candidates)
    with_common_failure = [search.task_seed for search in failed if search.problems_failing_for_every_candidate()]
    less_curved = []
    for search in failed:
        descriptors = search.problems("selection")
        common_ts = [
            descriptors[index]["initial_validation_hessian_largest_eigenvalue"]
            for index in search.problems_failing_for_every_candidate()
            if descriptors[index]["family"] == TEACHER_STUDENT
        ]
        if common_ts and min(common_ts) < largest_ts_eigenvalue(search.problems("meta_training")):
            less_curved.append(search.task_seed)
    cost = []
    for search in searches:
        at_one = median([c["scaled"]["1.0"]["meta_training"]["selection_value"] for c in search.candidates])
        at_smaller = median([c["scaled"]["0.7"]["meta_training"]["selection_value"] for c in search.candidates])
        cost.append(at_smaller - at_one)
    window_rows, failed_with_window = [], []
    for search in failed:
        valid_pairs = sum(
            window["selection"]["valid"] for candidate in search.candidates for window in candidate["windows"].values()
        )
        valid_candidates = sum(
            any(window["selection"]["valid"] for window in candidate["windows"].values())
            for candidate in search.candidates
        )
        pair_count = sum(len(candidate["windows"]) for candidate in search.candidates)
        window_rows.append(f"{search.task_seed}: {valid_candidates} candidates, {valid_pairs} of {pair_count} pairs")
        if valid_candidates:
            failed_with_window.append(search.task_seed)
    empty_windows = [
        f"{search.task_seed} at offset{'s' if len(offsets) > 1 else ''} {joined(offsets)}"
        for search in searches
        if not search.failed
        for offsets in [
            [
                int(offset)
                for offset in search.record["offsets"]
                if not any(candidate["windows"][str(offset)]["selection"]["valid"] for candidate in search.candidates)
            ]
        ]
        if offsets
    ]
    ablation_same = [
        search.task_seed
        for search in failed
        if search.problems_failing_for_every_candidate()
        and all(
            set(search.problems_failing_for_every_candidate())
            <= {entry[0] for entry in candidate["ablated"][ABLATIONS[1]]["selection"]["failing_problems"]}
            for candidate in search.candidates
        )
    ]
    lines = [
        f"- No candidate is valid on the selection problems at {len(failed)} of the {len(searches)} task seeds"
        f" ({joined([search.task_seed for search in failed])}), against {len(confirmatory_failed)} of the"
        f" {len(confirmatory)} confirmatory runs (two-sided Fisher exact test p = {p_value(fisher_p)}).",
        f"- Of the {sum(pair_kinds.values())} failing (candidate, selection problem) pairs of these {len(failed)}"
        f" searches, {pair_kinds['d = 1']} are on TS problems with d = 1, {pair_kinds['d = 2']} with d = 2,"
        f" {pair_kinds['d = 3 to 10']} with d = 3 to 10 and {pair_kinds['LS']} on LS problems; {divergences} are"
        f" divergences and the rises without divergence have r from {value_range(rises)}.",
        f"- The 10 candidates of a search fail on the same set of selection problems in {len(same_set)} of the"
        f" {len(searches)} searches ({len(same_set_failed)} of the {len(failed)} without a valid candidate); at"
        f" {seeds_text(seeds_of(several_sets))} they fail on"
        f" {integer_range([len(failing_sets(search)) for search in several_sets])} distinct sets. The span of their"
        f" selection values is {value_range(list(spans.values()), 2)} units u; it is 1 unit or more at"
        f" {joined([search.task_seed for search in wide])}, of which"
        f" {joined([search.task_seed for search in wide if search.failed]) or 'none'}"
        f" {'is' if sum(search.failed for search in wide) == 1 else 'are'} without a valid candidate.",
        f"- In {len(with_common_failure)} of the {len(failed)} searches without a valid candidate one or more"
        " selection problems make all 10 candidates fail. With the inputs parameter, loss, previous_loss and step"
        " disconnected and every bias 0 (`candidates[].ablated.inputs_disconnected_and_biases_zero`), every"
        f" candidate still fails on each of these problems in {len(ablation_same)} of the {len(with_common_failure)}."
        f" In {len(less_curved)} of them ({joined(less_curved)}) a TS problem on which all 10 fail has a smaller"
        " largest eigenvalue of the Hessian of the validation loss at the initial parameters than the most curved TS"
        " meta-training problem of the search.",
        f"- At f = 0.7 the median meta-training selection value of a search's candidates is higher than at f = 1 in"
        f" {sum(value > 0 for value in cost)} of the {len(searches)} searches, by {number(median(cost), 2)} in the"
        f" median search ({value_range(cost, 2)}).",
        f"- {not_monotone_count} candidates that are valid on their meta-training problems at f = 1 and at 0.5 are not"
        f" valid there at 0.7 ({seeds_text(not_monotone)}): validity is not monotone in f.",
        f"- Valid on the selection problems in at least one of the {len(searches[0].record['offsets'])} shifted"
        " windows (`candidates[].windows`), in the searches without a valid candidate:"
        f" {'; '.join(window_rows)}. In {len(failed_with_window)} of these {len(failed)} searches"
        f" ({joined(failed_with_window)}) one or more candidates are valid on the selection problems in one or more"
        f" shifted windows. Of the {len(searches) - len(failed)} searches with a valid candidate,"
        f" {len(empty_windows)} {'has' if len(empty_windows) == 1 else 'have'} a shifted window in which no"
        f" candidate is valid there{' (' + '; '.join(empty_windows) + ')' if empty_windows else ''}.",
        "",
        "Table 8 (computed, `candidates[].scaled`). The candidates of the new searches with their update multiplied"
        " by f (`update_rule_graph.scale_update`).",
        "",
        table(
            ["f", "candidates valid on the selection problems", "candidates valid on the meta-training problems"],
            scaled_rows,
        ),
    ]
    return "\n".join(lines)


def block_meta_training_coverage(record: Record) -> str:
    def coverage_counts(entries):
        """(failed without a d = 1 TS meta-training problem, without, failed with, with)."""
        without = [entry for entry in entries if not entry[0]]
        with_one = [entry for entry in entries if entry[0]]
        return (sum(entry[1] for entry in without), len(without), sum(entry[1] for entry in with_one), len(with_one))

    recorded = [
        (
            any(
                descriptor.get("input_dimension") == 1
                for descriptor in run.problems("meta_training")
                if descriptor["family"] == TEACHER_STUDENT
            ),
            run.failed(),
        )
        for run in record.confirmatory_runs
    ]
    new = [(search.ts_dimension_count("meta_training", 1) > 0, search.failed) for search in record.new_searches]
    texts = []
    for label, entries in (("confirmatory runs", recorded), ("new searches", new)):
        failed_without, without, failed_with, with_one = coverage_counts(entries)
        _, fisher_p = fisher_test([[failed_without, without - failed_without], [failed_with, with_one - failed_with]])
        texts.append(
            f"{failed_without} of the {without} {label} without a TS meta-training problem with d = 1 have no valid"
            f" candidate, against {failed_with} of the {with_one} with one (two-sided Fisher exact test p ="
            f" {p_value(fisher_p)})"
        )
    failed_with_d1_meta = [
        str(run.task_seed)
        for run in record.runs
        if run.failed()
        and any(d.get("input_dimension") == 1 for d in run.problems("meta_training") if d["family"] == TEACHER_STUDENT)
    ] + [
        str(search.task_seed)
        for search in record.new_searches
        if search.failed and search.ts_dimension_count("meta_training", 1) > 0
    ]
    failed_without_d1_selection = [
        str(run.task_seed)
        for run in record.runs
        if run.failed()
        and not any(d.get("input_dimension") == 1 for d in run.problems("selection") if d["family"] == TEACHER_STUDENT)
    ] + [
        str(search.task_seed)
        for search in record.new_searches
        if search.failed and search.ts_dimension_count("selection", 1) == 0
    ]
    meta_count = record.runs[0].protocol["arguments"]["meta_training_problems"]
    lines = [
        f"- {texts[0]}; {texts[1]}.",
        "- No valid candidate although the TS meta-training problems hold one with d = 1 (recorded runs and new"
        f" searches): {seeds_text(failed_with_d1_meta) if failed_with_d1_meta else 'none'}.",
        "- No valid candidate although no TS selection problem has d = 1: "
        + (f"{seeds_text(failed_without_d1_selection)}." if failed_without_d1_selection else "none."),
        f"- With d drawn uniformly from 1 to 10, {meta_count} TS problems hold none with d = 1 with probability"
        f" 0.9^{meta_count} = {0.9 ** meta_count:.2f}.",
    ]
    return "\n".join(lines)


def block_windows(record: Record) -> str:
    runs = record.runs
    shifted_offsets = [offset for offset in record.offsets if offset != 0]
    window_counts = Counter()
    d1_count = 0
    no_window_by_group = {True: [0, 0], False: [0, 0]}
    for run in runs:
        by_offset = run.windows["rules"][EVOLVED]["by_offset"]
        failing_by_offset = {
            offset: {entry[0] for entry in summary["selection"]["failing_problems"]}
            for offset, summary in by_offset.items()
        }
        for index in run.ts_indices("selection"):
            windows_failing = sum(index in failing for failing in failing_by_offset.values())
            if run.problems("selection")[index]["input_dimension"] == 1:
                d1_count += 1
                window_counts[windows_failing] += 1
            else:
                no_window_by_group[run.failed()][0] += windows_failing == 0
                no_window_by_group[run.failed()][1] += 1
    window_count = len(record.offsets)
    some = sum(count for windows, count in window_counts.items() if 0 < windows < window_count)
    some_range = [windows for windows in window_counts if 0 < windows < window_count]
    failed_runs = [run for run in runs if run.failed()]
    other_runs = [run for run in runs if not run.failed()]

    def valid_windows(run, method, set_name="selection"):
        by_offset = run.windows["rules"][method]["by_offset"]
        return [offset for offset in shifted_offsets if by_offset[str(offset)][set_name]["valid"]]

    failed_counts = [(run, len(valid_windows(run, EVOLVED))) for run in failed_runs]
    other_counts = [(run, len(shifted_offsets) - len(valid_windows(run, EVOLVED))) for run in other_runs]
    pair_count = len(runs) * len(shifted_offsets)
    comparator_texts, conditioned_texts = [], []
    for method in COMPARED_METHODS:
        invalid = sum(len(shifted_offsets) - len(valid_windows(run, method)) for run in runs)
        valid_at_zero = [run for run in runs if run.windows["rules"][method]["by_offset"]["0"]["selection"]["valid"]]
        invalid_after_valid = sum(len(shifted_offsets) - len(valid_windows(run, method)) for run in valid_at_zero)
        name = "the best tuned seed rule" if method == BEST_TUNED_SEED else method
        comparator_texts.append(f"{invalid} for {name}")
        conditioned_texts.append(
            f"{invalid_after_valid} of {len(valid_at_zero) * len(shifted_offsets)} for {name}"
            f" ({len(valid_at_zero)} runs)"
        )
    matched_texts = []
    for method in COMPARED_METHODS[1:]:
        both_valid = [
            run
            for run in runs
            if all(run.windows["rules"][name]["by_offset"]["0"]["selection"]["valid"] for name in (EVOLVED, method))
        ]
        evolved_count = sum(len(shifted_offsets) - len(valid_windows(run, EVOLVED)) for run in both_valid)
        method_count = sum(len(shifted_offsets) - len(valid_windows(run, method)) for run in both_valid)
        name = "the best tuned seed rule" if method == BEST_TUNED_SEED else method
        matched_texts.append(
            f"{evolved_count} against {method_count} of {len(both_valid) * len(shifted_offsets)} for {name}"
        )
    meta_invalid = sum(len(shifted_offsets) - len(valid_windows(run, EVOLVED, "meta_training")) for run in runs)
    offsets_text = joined([str(offset) for offset in shifted_offsets])
    # Kept rules of the failed runs that are valid on their selection problems at f = 0.9 or in a shifted window.
    at_smaller_step = [
        run.label
        for run in failed_runs
        if run.scaled["rules"][EVOLVED]["by_factor"][factor_key(0.9)]["selection"]["valid"]
    ]
    in_window = [run.label for run, count in failed_counts if count]
    either = [run.label for run in failed_runs if run.label in set(at_smaller_step) | set(in_window)]
    neither = [run.label for run in failed_runs if run.label not in either]
    lines = [
        f"- Of the {d1_count} TS selection problems with d = 1 of the {len(runs)} runs, the selected evolved rule fails"
        f" in all {window_count} windows on {window_counts[window_count]}, in none on {window_counts[0]} and in"
        f" {integer_range(some_range) if some_range else '-'} windows on {some}. Of the TS selection problems with d of"
        f" 2 to 10 it fails in no window on {no_window_by_group[True][0]} of {no_window_by_group[True][1]} in the"
        f" {len(failed_runs)} failed runs and on {no_window_by_group[False][0]} of {no_window_by_group[False][1]} in"
        f" the {len(other_runs)} others.",
        f"- The kept rule of {sum(1 for _, count in failed_counts if count)} of the {len(failed_runs)} failed runs is"
        f" valid on the selection problems in one or more of the {len(shifted_offsets)} shifted windows (offsets"
        f" {offsets_text} batches). Windows in which it is valid: "
        + "; ".join(f"{run.label}: {count}" for run, count in failed_counts)
        + f" ({sum(count for _, count in failed_counts)} of {len(failed_runs) * len(shifted_offsets)}).",
        f"- The selected rule of {sum(1 for _, count in other_counts if count)} of the {len(other_runs)} runs with a"
        " valid candidate is not valid on the selection problems in one or more shifted windows. Windows in which it"
        " is not valid: "
        + "; ".join(f"{run.label}: {count}" for run, count in other_counts)
        + f" ({sum(count for _, count in other_counts)} of {len(other_runs) * len(shifted_offsets)}).",
        f"- Of the {pair_count} (run, shifted window) pairs, the selected rule is not valid on the selection problems"
        f" in {joined(comparator_texts)}. These counts include the runs in which the rule is not valid there at"
        " offset 0 either, the failed runs of the evolved search among them. Counted over the runs in which the"
        f" rule is valid there at offset 0, the pairs are {joined(conditioned_texts)}. Over the runs in which both"
        " the selected evolved rule and the other rule are valid there at offset 0, the pairs in which the evolved"
        f" rule is not valid against those in which the other rule is not: {joined(matched_texts)}. The evolved rule"
        f" is not valid on its meta-training problems in {meta_invalid} of the {pair_count} pairs.",
        f"- The kept rule of a failed run is valid on its selection problems at f = 0.9 at {joined(at_smaller_step)}"
        f" and in a shifted window at {joined(in_window)}: one or the other holds in {len(either)} of the"
        f" {len(failed_runs)} failed runs ({joined(either)}) and neither in {len(neither)} ({joined(neither)}).",
    ]
    return "\n".join(lines)


def block_long_horizon(record: Record) -> str:
    rows = []
    for run in record.runs_where(failed=True, confirmatory_only=False):
        outcome = run.outcome(EVOLVED, "selection")
        check = run.selection["long_horizon_check"]["rules"][EVOLVED]
        cells = [run.label]
        for family in (TEACHER_STUDENT, LEAST_SQUARES):
            indices = run.family_indices("selection", family)
            diverged = sum(outcome["diverged"][index] for index in indices)
            above = sum(outcome["final_validation_log_ratio"][index] > 0.0 for index in indices)
            counts = check["by_family"][family]
            cells.append(
                f"{diverged} and {above}; {counts['diverged_problem_count']} and"
                f" {counts['problem_count_ending_above_initial_validation_loss']}"
            )
        cells.append("yes" if check["valid"] else "no")
        rows.append(cells)
    header = [
        "task seed",
        "TS: diverged and above the initial loss at 30 steps; at 150 steps",
        "LS: the same",
        "valid at 150 steps",
    ]
    return (
        table(header, rows)
        + "\n\n30 steps: re-scored (`rescore.json.gz`); a diverged problem counts as above the initial loss too. 150"
        " steps: recorded (`selection.json` `long_horizon_check.rules.evolved.by_family`)."
    )


def block_comparators_held_out(record: Record) -> str:
    failed_runs = [run for run in record.runs if run.failed()]
    other_runs = [run for run in record.runs if not run.failed()]
    rows = []
    for method in HELD_OUT_COMPARATORS:
        cells = [method if method != BEST_TUNED_SEED else "best tuned seed rule"]
        totals = [0, 0]
        for runs in (failed_runs, other_runs):
            for dimensions in ([1], range(2, 11)):
                failing, total = failure_count(
                    runs,
                    lambda run: run.held_out_outcome(run.rule_name(method)),
                    lambda run: run.ts_indices("held_out", dimensions),
                )
                cells.append(f"{failing}/{total}")
                if list(dimensions) == [1]:
                    totals[0] += failing
                    totals[1] += total
        cells.append(f"{totals[0]}/{totals[1]}")
        rows.append(cells)
    header = [
        "rule",
        f"{len(failed_runs)} failed runs: TS held-out, d = 1",
        "d = 2 to 10",
        f"{len(other_runs)} other runs: d = 1",
        "d = 2 to 10",
        f"all {len(record.runs)} runs: d = 1",
    ]
    return table(header, rows) + "\n\nRecorded outcomes at 30 steps (`per_problem_log_ratios.json.gz`)."


def block_sgd_random_search(record: Record) -> str:
    rows = []
    between = []
    passing_above_by_run = []
    for run in record.runs:
        if not run.failed("sgd_random_search"):
            continue
        genome = run.exported["rules"]["sgd_random_search"]["genome"]
        learning_rate = genome["attributes"]["hyperparameters"]["learning_rate"]
        meta_ls = [
            descriptor["training_loss_largest_hessian_eigenvalue"]
            for descriptor in run.problems("meta_training")
            if descriptor["family"] == LEAST_SQUARES
        ]
        outcome = run.outcome("sgd_random_search", "selection")
        descriptors = run.problems("selection")
        ls_failures, ts_failures = [], []
        for index in failing_indices(outcome):
            descriptor = descriptors[index]
            kind = (
                "diverged"
                if outcome["diverged"][index]
                else f"r = {number(outcome['final_validation_log_ratio'][index])}"
            )
            if descriptor["family"] == LEAST_SQUARES:
                ls_failures.append(
                    f"LS {descriptor['index_in_family']} "
                    f"({number(descriptor['training_loss_largest_hessian_eigenvalue'], 2)}, {kind})"
                )
            else:
                ts_failures.append(f"TS {descriptor['index_in_family']} (d = {descriptor['input_dimension']}, {kind})")
        failing_ls_eigenvalues = [
            descriptors[index]["training_loss_largest_hessian_eigenvalue"]
            for index in failing_indices(outcome)
            if descriptors[index]["family"] == LEAST_SQUARES
        ]
        if failing_ls_eigenvalues and max(meta_ls) < 2.0 / learning_rate < min(failing_ls_eigenvalues):
            between.append(run.task_seed)
        passing_above = [
            f"LS {descriptors[index]['index_in_family']}"
            f" ({number(descriptors[index]['training_loss_largest_hessian_eigenvalue'], 2)},"
            f" r = {number(outcome['final_validation_log_ratio'][index])})"
            for index in run.family_indices("selection", LEAST_SQUARES)
            if descriptors[index]["training_loss_largest_hessian_eigenvalue"] > 2.0 / learning_rate
            and index not in failing_indices(outcome)
        ]
        if passing_above:
            passing_above_by_run.append(f"at {run.label} {joined(passing_above)}")
        rows.append(
            [
                run.label,
                number(learning_rate),
                number(2.0 / learning_rate, 2),
                number(max(meta_ls), 2),
                joined(ls_failures),
                joined(ts_failures),
            ]
        )
    header = [
        "task seed",
        "η",
        "2 / η",
        "largest training-loss Hessian eigenvalue of the LS meta-training problems",
        "failing LS selection problems (eigenvalue, outcome)",
        "failing TS selection problems",
    ]
    return (
        table(header, rows)
        + f"\n\nIn {len(between)} of the {len(rows)} runs 2 / η lies above the largest eigenvalue of the LS"
        " meta-training problems and below that of every LS selection problem on which the rule fails. LS selection"
        " problems whose eigenvalue lies above 2 / η and on which the rule does not fail at 30 steps (eigenvalue, r): "
        + ("; ".join(passing_above_by_run) + ", none in the other runs." if passing_above_by_run else "none.")
    )


def block_constants_only(record: Record) -> str:
    rows = []
    for run in record.runs_where(failed=True, confirmatory_only=False):
        method = run.method(CONSTANTS_ONLY)
        by_factor = run.scaled["rules"][CONSTANTS_ONLY]["by_factor"]
        rows.append(
            [
                run.label,
                joined(run.rescored["seed_rules_with_the_structure_of_the_constants_only_rule"]),
                method["selected_candidate_index"],
                method["valid_candidate_count"],
                factor_text(largest_valid_factor_from_one(by_factor, "meta_training")),
                factor_text(largest_valid_factor_from_one(by_factor, "selection")),
                factor_text(scale_margins(run, EVOLVED)),
            ]
        )
    header = [
        "task seed",
        "seed rules with the structure of the constants_only rule",
        "selected candidate",
        "valid candidates, of 10",
        "largest f valid on meta-training",
        "largest f valid on selection",
        "evolved: largest f valid on meta-training",
    ]
    nesterov = [run.method("nesterov_random_search")["valid_candidate_count"] for run in record.runs if run.failed()]
    momentum = [run.method("momentum_random_search")["valid_candidate_count"] for run in record.runs if run.failed()]
    return (
        table(header, rows)
        + f"\n\nIn the same runs nesterov_random_search has {integer_range(nesterov)} and momentum_random_search"
        f" {integer_range(momentum)} valid candidates of 10 (recorded `valid_candidate_count`)."
    )


def score_rule_validity_lines() -> str:
    """The lines of update_rule_evaluation.score_rule that decide validity, from the family means to the end of
    the argument ``valid``."""
    lines = inspect.getsource(ure.score_rule).splitlines()
    start = next(index for index, line in enumerate(lines) if "lowers_validation_loss_in_every_family = all(" in line)
    valid_line = next(index for index in range(start, len(lines)) if lines[index].strip() == "valid=(")
    end = next(index for index in range(valid_line, len(lines)) if lines[index].strip() == "),")
    return textwrap.dedent("\n".join(lines[start : end + 1]))


def block_validity_text(record: Record) -> str:
    cap_is_log_1000 = math.isclose(ure.LOG_RATIO_CAP, math.log(1000.0), rel_tol=0.0, abs_tol=1e-12)
    return (
        "> "
        + eur.VALIDITY_TEXT
        + "\n\n```python\n"
        + score_rule_validity_lines()
        + "\n```\n\n"
        + f"`update_rule_evaluation.LOG_RATIO_CAP` = {number(ure.LOG_RATIO_CAP)}"
        + (" = log 1000." if cap_is_log_1000 else ".")
    )


# The protocol arguments that differ between the runs by design.
ARGUMENTS_OF_ONE_RUN = ("task_seed", "search_seed", "output_directory_name", "overwrite_output_dir")


def config_value(config_file_name: str, option: str) -> str:
    with open(os.path.join(REPOSITORY_DIRECTORY, config_file_name), encoding="utf-8") as handle:
        (value,) = re.findall(rf"^{option}\s*=\s*(\S+)\s*$", handle.read(), flags=re.MULTILINE)
    return value


def block_settings(record: Record) -> str:
    shared = {
        name: value for name, value in record.runs[0].protocol["arguments"].items() if name not in ARGUMENTS_OF_ONE_RUN
    }
    for run in record.runs:
        arguments = {
            name: value for name, value in run.protocol["arguments"].items() if name not in ARGUMENTS_OF_ONE_RUN
        }
        if arguments != shared:
            raise ValueError(f"the protocol arguments of {run.name} differ from those of {record.runs[0].name}")
    search_settings = {search.task_seed: search.record["settings"] for search in record.new_searches}
    differing_searches = [
        task_seed
        for task_seed, settings in search_settings.items()
        if any(settings[name] != shared[name] for name in NEW_SEARCH_SETTING_NAMES)
    ]
    if differing_searches:
        raise ValueError(f"the new searches at task seeds {differing_searches} have other settings")
    families = joined([FAMILY_LABELS[family] for family in shared["training_families"]])
    held_out_families = joined([FAMILY_LABELS[family] for family in shared["held_out_families"]])
    config_file_name = shared["config_file_name"]
    low, high = urg.UpdateRuleGenome.NEW_CONNECTION_LOG10_MAGNITUDE_RANGE
    return (
        f"The {len(record.confirmatory_runs)} confirmatory runs (task seeds"
        f" {integer_range(seeds_of(record.confirmatory_runs))}) and the {len(record.pilot_runs)} pilot runs"
        f" ({integer_range(seeds_of(record.pilot_runs))}) share these"
        f" settings (`protocol.json` `arguments`): {shared['steps']} steps, a long-horizon check at"
        f" {shared['long_horizon_steps']} steps, training families {families}, held-out family {held_out_families},"
        f" {shared['meta_training_problems']} meta-training, {shared['selection_problems']} selection,"
        f" {shared['held_out_problems']} held-out and {shared['retuning_problems']} retuning problems per family,"
        f" a population of {shared['population_size']}, {shared['rules_per_search']} rules per search,"
        f" {shared['selection_candidates']} selection candidates per method, the objective"
        f" `{shared['selection_objective']}` and the `{shared['scoring_path']}` scoring path. The"
        f" {len(record.new_searches)} new searches (`settings`) have the same values of these settings apart from"
        " the long-horizon check, which they do not run. They draw the four problem sets with"
        " `evolve_update_rules.draw_problem_sets`, as a run does. They run the seed tuning and the evolved search"
        " but no other method. They score their candidates on the meta-training and selection problems only, with"
        f" no held-out scoring. In `{config_file_name}`"
        f" `pop_size` is {config_value(config_file_name, 'pop_size')} and `compatibility_threshold` is"
        f" {config_value(config_file_name, 'compatibility_threshold')}. A streaming problem trains at step t on"
        f" batch t of a pool of {upr.STREAMING_POOL_STEPS} batches of {upr.STREAMING_BATCH_SIZE} samples"
        " (`update_rule_problems.STREAMING_POOL_STEPS` and `STREAMING_BATCH_SIZE`). A connection that a mutation adds"
        f" starts with a weight of magnitude 10^{low:g} to 10^{high:g}"
        " (`update_rule_graph.UpdateRuleGenome.NEW_CONNECTION_LOG10_MAGNITUDE_RANGE`)."
    )


BLOCKS = (
    ("settings", block_settings),
    ("validity-text", block_validity_text),
    ("failed-runs", block_failed_runs),
    ("records-table", block_records_table),
    ("records-facts", block_records_facts),
    ("rescoring-check", block_rescoring_check),
    ("failing-problems", block_failing_problems),
    ("failing-outcomes", block_failing_outcomes),
    ("failing-by-kind", block_failing_by_kind),
    ("held-out-of-other-runs", block_held_out_of_other_runs),
    ("curvature", block_curvature),
    ("candidate-spread", block_candidate_spread),
    ("ablation", block_ablation),
    ("step-scale", block_step_scale),
    ("step-scale-facts", block_step_scale_facts),
    ("new-searches", block_new_searches),
    ("new-search-facts", block_new_search_facts),
    ("meta-training-coverage", block_meta_training_coverage),
    ("windows", block_windows),
    ("long-horizon", block_long_horizon),
    ("comparators-held-out", block_comparators_held_out),
    ("sgd-random-search", block_sgd_random_search),
    ("constants-only", block_constants_only),
)


def generated_blocks(record_directory: str, runs_directory: str) -> Dict[str, str]:
    record = Record(record_directory, runs_directory)
    return {name: function(record) for name, function in BLOCKS}


def formatted_block(name: str, content: str) -> str:
    return f"{BLOCK_BEGIN.format(name=name)}\n\n{content}\n\n{BLOCK_END.format(name=name)}"


def blocks_of_note(note_text: str) -> Dict[str, str]:
    blocks: Dict[str, str] = {}
    for match in BLOCK_PATTERN.finditer(note_text):
        if match.group("name") in blocks:
            raise ValueError(f"the note holds the block {match.group('name')} twice")
        blocks[match.group("name")] = match.group(0)
    return blocks


def run_tables(record_directory: str, runs_directory: str, note_path: Optional[str]) -> int:
    blocks = generated_blocks(record_directory, runs_directory)
    if note_path is None:
        print("\n\n".join(formatted_block(name, content) for name, content in blocks.items()))
        return 0
    with open(note_path, encoding="utf-8") as handle:
        note_blocks = blocks_of_note(handle.read())
    problems = []
    for name, content in blocks.items():
        if name not in note_blocks:
            problems.append(f"the note lacks the block {name}")
        elif note_blocks[name] != formatted_block(name, content):
            problems.append(f"the block {name} of the note differs from the computed one")
    problems.extend(f"the note holds the unknown block {name}" for name in note_blocks if name not in blocks)
    for problem in problems:
        print(problem)
    if not problems:
        print(f"all {len(blocks)} generated blocks of {note_path} agree with the record")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
