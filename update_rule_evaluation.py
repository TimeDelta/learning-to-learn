"""Score update rules (update_rule_graph.py) on problems (update_rule_problems.py).

Losses are reported as log ratios to the loss before the first step, so that problems of different scale
contribute equally; a mean log ratio over problems is the log of a geometric mean. Four quantities are kept
for every run of a rule on a problem:

``final_validation_log_ratio``
    validation loss after the last step / validation loss before the first step
``training_area_log_ratio``
    mean, over steps, of the loss on the training batch before that step's update / the same loss at step 1.
    On a streaming problem every batch is new to the model, so this is a loss on unseen data.
``validation_area_log_ratio``
    mean of the validation loss at ``VALIDATION_CHECKPOINT_COUNT`` evenly spaced steps / validation loss
    before the first step
``final_training_log_ratio``
    loss on all training samples after the last step / the same loss before the first step. Not defined
    (NaN) for a streaming problem, which has no fixed training set.

A run has diverged when a loss or a parameter stops being finite or the final validation loss is at least
``exp(LOG_RATIO_CAP)`` times the initial one; it gets ``LOG_RATIO_CAP`` for every quantity the problem
defines (``final_training_log_ratio`` stays NaN on a streaming problem). A loss ratio below
``exp(LOG_RATIO_FLOOR)`` is reported as ``LOG_RATIO_FLOOR``: single-precision arithmetic cannot resolve
smaller ratios on the least-squares problems, where the lowest loss is zero.

The ratios are ratios of the total loss, not of the excess over the lowest reachable loss. Where that lowest
loss is above zero (noisy regression and mixture classification), a problem whose lowest loss is close to
its initial loss gives every rule a log ratio close to zero, so it counts for less in means and signed
ranks than a problem whose lowest loss is far below its initial loss.

A rule is valid on a set of problems (``score_rule``) when it diverges on none of them, ends on none of them
with a validation loss above the initial one and lowers the validation loss on average in every family.

Two functions train a rule and return these outcomes. ``run_rule_on_problem`` trains on one problem and is
the reference. ``run_rule_on_problems`` trains on many problems together: every operation of a rule is
elementwise and the scalar inputs ``loss``, ``previous_loss`` and ``step`` are broadcast, so it
concatenates the flat parameters of all problems and evaluates the rule's graph once per step for all of
them, with ``loss`` and ``previous_loss`` expanded to one value per element of their problem. Losses,
gradients and validation losses are still computed problem by problem. ``score_rule`` and ``RuleEvaluator``
use ``run_rule_on_problems`` unless they are given ``scoring_path="per_problem"`` (``SCORING_PATHS``).

Several families of problems can be scored together. Their log ratios differ in spread (tuned seed rules lie
much closer together on noisy regression than on least squares), so a plain mean over all problems would be
decided by one family. ``FamilyStandardization`` puts every family on one scale: (family mean - center) /
scale, with center and scale taken from the seed rules.

``RuleEvaluator`` scores many rules on one set of problems, in worker processes when asked to, and keeps
the score of every rule it has seen, so a genome that survives unchanged into the next generation is not
run again. ``RuleEvaluator.rules_run`` counts the rules it ran, not the genomes it was given. Scoring is
deterministic: a rule's score does not depend on the worker that computed it.

Scoring runs with one intra-op thread (``one_intra_op_thread``): the models have a few hundred parameters,
so more threads cannot make a step faster, and when other processes keep the cores busy they make it much
slower.

A run of evolve_update_rules.py and a run of scripts/check_problem_families.py record their code at the start
and expect it until they end (``expecting_code`` with an ``ExpectedCode``). The workers of a ``RuleEvaluator``
start from a fresh interpreter and load the repository files from disk. An evaluator with workers made inside
``expecting_code`` therefore reads the change times of the recorded files (``file_change_times``) and compares
these files with their SHA-256 in the start record before it starts its workers
(``check_recorded_source_files``). Every worker compares the repository files of the modules it has loaded
(``repository_source_file``) with the start record and with these change times: when it starts, and before and
after every task for the modules loaded since. The evaluator raises ``CodeChangedDuringRun``, which names the
file, when a recorded file differs before its workers start. A task of a worker raises it when the worker has
loaded a file whose SHA-256 differs, a file written after the evaluator read its change times (also one whose
content was restored before the worker compared it) or a repository file that the start record does not list;
``check_config_file`` does the same for the NEAT config. Not covered are the installed libraries and a file
changed after the process that records the code read it and before the record was read. A write that the
timestamps of the file system cannot tell from the reading of the change times goes unnoticed. A worker that
cannot import a repository file ends before it compares anything, and the pool replaces it with a new one until
the file can be imported again: a file that cannot be imported, written after the evaluator compared the files
and before its workers imported them, holds the run until then, and the first task then raises.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import multiprocessing
import os
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Hashable, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from update_rule_graph import (
    ACTIVATION_FUNCTIONS,
    AGGREGATION_FUNCTIONS,
    UpdateRuleOptimizer,
    live_incoming_connections,
    update_scale_of,
)
from update_rule_problems import (
    EvaluationProblem,
    one_intra_op_thread,
    problem_indices_by_family,
    steps_without_sample_reuse,
)

# The logarithm of a loss ratio is kept inside [LOG_RATIO_FLOOR, LOG_RATIO_CAP].
LOG_RATIO_CAP = math.log(1.0e3)
LOG_RATIO_FLOOR = math.log(1.0e-12)
VALIDATION_CHECKPOINT_COUNT = 10
FLAT_PARAMETER_NAME = "all_parameters"
# Names of the mean log ratios of a RuleScore, in the order they are reported.
SCORE_FIELDS: Tuple[str, ...] = (
    "training_area_log_ratio",
    "validation_area_log_ratio",
    "final_training_log_ratio",
    "final_validation_log_ratio",
)
# FamilyStandardization refuses a smaller scale: the seed rules tie in that family and field.
SMALLEST_STANDARDIZATION_SCALE = 1.0e-6
# How score_rule trains a rule on its problems: "batched" with run_rule_on_problems, "per_problem" with
# run_rule_on_problem on one problem after another.
SCORING_PATHS: Tuple[str, ...] = ("batched", "per_problem")
DEFAULT_SCORING_PATH = "batched"


@dataclass
class ProblemOutcome:
    """The four log ratios of one rule on one problem."""

    final_validation_log_ratio: float
    training_area_log_ratio: float
    validation_area_log_ratio: float
    final_training_log_ratio: float
    diverged: bool = False


def diverged_outcome(problem: EvaluationProblem) -> ProblemOutcome:
    """The outcome of a run that diverged: the cap for every quantity that ``problem`` defines."""
    final_training_log_ratio = float("nan") if problem.is_streaming else LOG_RATIO_CAP
    return ProblemOutcome(LOG_RATIO_CAP, LOG_RATIO_CAP, LOG_RATIO_CAP, final_training_log_ratio, diverged=True)


@dataclass
class RuleScore:
    """Means over problems and the per-problem values the means were taken from."""

    valid: bool
    final_validation_log_ratio: float
    training_area_log_ratio: float
    per_problem_final_validation_log_ratio: List[float]
    per_problem_training_area_log_ratio: List[float]
    validation_area_log_ratio: float = 0.0
    final_training_log_ratio: float = 0.0
    per_problem_validation_area_log_ratio: List[float] = field(default_factory=list)
    per_problem_final_training_log_ratio: List[float] = field(default_factory=list)
    per_problem_diverged: List[bool] = field(default_factory=list)
    # family -> score field -> mean over the problems of that family
    family_means: Dict[str, Dict[str, float]] = field(default_factory=dict)

    @property
    def diverged_problem_count(self) -> int:
        return int(sum(self.per_problem_diverged))


INVALID_SCORE = RuleScore(False, LOG_RATIO_CAP, LOG_RATIO_CAP, [], [], LOG_RATIO_CAP, LOG_RATIO_CAP, [], [])


class _FunctionLookup:
    def __init__(self, functions: Dict) -> None:
        self.functions = functions

    def get(self, name: str):
        return self.functions[name]


class TensorFunctionSets:
    """The two lookups ``UpdateRuleOptimizer`` reads from a genome config.

    ``update_rule_graph.register_tensor_functions`` installs exactly these functions in a NEAT genome
    config. A worker process uses this object in place of the config, which holds an ``itertools.count``
    that is not meant to be pickled.
    """

    def __init__(self) -> None:
        self.activation_defs = _FunctionLookup(ACTIVATION_FUNCTIONS)
        self.aggregation_function_defs = _FunctionLookup(AGGREGATION_FUNCTIONS)


TENSOR_FUNCTION_SETS = TensorFunctionSets()


def capped_log_ratio(value: float, reference: float) -> float:
    """log(value / reference), kept inside [LOG_RATIO_FLOOR, LOG_RATIO_CAP]; the cap for a non-finite value."""
    if not math.isfinite(value):
        return LOG_RATIO_CAP
    if value <= 0.0:
        return LOG_RATIO_FLOOR
    return max(LOG_RATIO_FLOOR, min(LOG_RATIO_CAP, math.log(value / reference)))


def mean_of_defined(values: Sequence[float]) -> float:
    """Mean of the values that are not NaN; NaN when there is none."""
    defined_values = [value for value in values if not math.isnan(value)]
    return float(np.mean(defined_values)) if defined_values else float("nan")


def validation_checkpoint_steps(steps: int, checkpoint_count: int = VALIDATION_CHECKPOINT_COUNT) -> List[int]:
    """Numbers of completed steps after which validation loss is measured; the last one is ``steps``."""
    checkpoints = {max(1, round(index * steps / checkpoint_count)) for index in range(1, checkpoint_count + 1)}
    return sorted(checkpoints)


def run_rule_on_problem(optimizer: UpdateRuleOptimizer, problem: EvaluationProblem, steps: int) -> ProblemOutcome:
    """Train the problem's model for ``steps`` steps with ``optimizer`` and return the four log ratios."""
    optimizer.reset()
    flat_parameters = problem.initial_flat_parameters.clone()
    initial_validation_loss = problem.validation_loss(flat_parameters)
    has_fixed_training_set = not problem.is_streaming
    if has_fixed_training_set:
        with torch.no_grad():
            initial_full_training_loss = float(
                problem.loss(flat_parameters, problem.train_inputs, problem.train_targets)
            )
    checkpoint_steps = set(validation_checkpoint_steps(steps))
    previous_loss = torch.zeros(())
    batch_losses: List[float] = []
    checkpoint_validation_losses: List[float] = []
    for step_index in range(steps):
        leaf_parameters = flat_parameters.detach().requires_grad_(True)
        batch_inputs, batch_targets = problem.training_batch(step_index)
        loss = problem.loss(leaf_parameters, batch_inputs, batch_targets)
        loss_value = float(loss.detach())
        if not math.isfinite(loss_value):
            return diverged_outcome(problem)
        batch_losses.append(loss_value)
        (gradient,) = torch.autograd.grad(loss, [leaf_parameters], allow_unused=True)
        new_values = optimizer.step(
            loss.detach(), previous_loss, [(FLAT_PARAMETER_NAME, leaf_parameters.detach())], [gradient]
        )
        flat_parameters = new_values[FLAT_PARAMETER_NAME]
        if not bool(torch.isfinite(flat_parameters).all()):
            return diverged_outcome(problem)
        previous_loss = loss.detach()
        if step_index + 1 in checkpoint_steps:
            checkpoint_validation_losses.append(problem.validation_loss(flat_parameters))
    final_validation_log_ratio = capped_log_ratio(checkpoint_validation_losses[-1], initial_validation_loss)
    if final_validation_log_ratio >= LOG_RATIO_CAP:
        return diverged_outcome(problem)
    final_training_log_ratio = float("nan")
    if has_fixed_training_set:
        with torch.no_grad():
            final_full_training_loss = float(problem.loss(flat_parameters, problem.train_inputs, problem.train_targets))
        final_training_log_ratio = capped_log_ratio(final_full_training_loss, initial_full_training_loss)
    return ProblemOutcome(
        final_validation_log_ratio=final_validation_log_ratio,
        training_area_log_ratio=capped_log_ratio(float(np.mean(batch_losses)), batch_losses[0]),
        validation_area_log_ratio=capped_log_ratio(
            float(np.mean(checkpoint_validation_losses)), initial_validation_loss
        ),
        final_training_log_ratio=final_training_log_ratio,
    )


def _run_one_problem_after_another(
    optimizer: UpdateRuleOptimizer, problems: Sequence[EvaluationProblem], steps: int
) -> List[ProblemOutcome]:
    return [run_rule_on_problem(optimizer, problem, steps) for problem in problems]


def _outcome_after_the_last_step(
    problem: EvaluationProblem,
    final_flat_parameters: torch.Tensor,
    initial_validation_loss: float,
    initial_full_training_loss: Optional[float],
    batch_losses: List[float],
    checkpoint_validation_losses: List[float],
) -> ProblemOutcome:
    """The outcome of a run that has not diverged before its last step, by the rules of
    ``run_rule_on_problem``."""
    final_validation_log_ratio = capped_log_ratio(checkpoint_validation_losses[-1], initial_validation_loss)
    if final_validation_log_ratio >= LOG_RATIO_CAP:
        return diverged_outcome(problem)
    final_training_log_ratio = float("nan")
    if initial_full_training_loss is not None:
        with torch.no_grad():
            final_full_training_loss = float(
                problem.loss(final_flat_parameters, problem.train_inputs, problem.train_targets)
            )
        final_training_log_ratio = capped_log_ratio(final_full_training_loss, initial_full_training_loss)
    return ProblemOutcome(
        final_validation_log_ratio=final_validation_log_ratio,
        training_area_log_ratio=capped_log_ratio(float(np.mean(batch_losses)), batch_losses[0]),
        validation_area_log_ratio=capped_log_ratio(
            float(np.mean(checkpoint_validation_losses)), initial_validation_loss
        ),
        final_training_log_ratio=final_training_log_ratio,
    )


def run_rule_on_problems(
    optimizer: UpdateRuleOptimizer, problems: Sequence[EvaluationProblem], steps: int
) -> List[ProblemOutcome]:
    """Train the models of all ``problems`` together for ``steps`` steps with ``optimizer`` and return, for
    every problem, the outcome that ``run_rule_on_problem`` returns for it.

    The flat parameters of the problems are concatenated, and every step evaluates the rule's graph once on
    the concatenation, with ``loss`` and ``previous_loss`` expanded to one value per element of their
    problem. Every operation of a rule is elementwise, so every element gets the value that
    ``run_rule_on_problem`` computes for it, up to the rounding described below. The optimizer state is reset
    once, and all problems take their steps together, so they share the step count. Losses, gradients and
    validation losses are computed problem by problem, as in ``run_rule_on_problem``, on a copy of the
    problem's part of the concatenation (a tensor of its own, as in ``run_rule_on_problem``).

    A problem diverges by the rules of ``run_rule_on_problem``: a loss on a training batch that is not
    finite, a parameter that is not finite after a step or a final validation log ratio at the cap. From
    then on its part of the concatenation is still updated, with a zero gradient and a zero loss (its
    previous loss, the loss of the step before, is zero from the second of these steps on), but no outcome
    reads it again: only the optimizer step and the finiteness check over the whole concatenation still read
    it. No operation of a rule combines elements, so the other problems are not affected.

    Two cases do not fit one concatenation with one step count, and in both the problems are trained one
    after another with ``run_rule_on_problem``: parameters of different data types or devices, and a loss
    from which no gradient reaches the parameters of its problem (the gradient is None, and
    ``run_rule_on_problem`` then leaves the parameters and the state alone and does not count the step).

    The two functions can differ: an operation on a scalar input, such as ``tanh(loss)``, acts on a
    0-dimensional tensor in ``run_rule_on_problem`` and on a vector here, and PyTorch does not promise that
    its scalar and vector kernels round alike. A difference in the last bit of one step is carried into the
    parameters and the state of the later steps, so it can grow beyond the last bit of a log ratio. With
    torch 2.15.0 on a CPU with AVX512 the two functions gave bit-identical outcomes on every rule and problem
    they were compared on; tests/test_update_rule_batched_scoring.py compares them with a relative tolerance
    of 1e-6.
    """
    data_types_and_devices = {
        (problem.initial_flat_parameters.dtype, problem.initial_flat_parameters.device) for problem in problems
    }
    if len(data_types_and_devices) > 1:
        return _run_one_problem_after_another(optimizer, problems, steps)
    optimizer.reset()
    parameter_counts = [int(problem.initial_flat_parameters.numel()) for problem in problems]
    flat_parameters_by_problem = [problem.initial_flat_parameters.clone() for problem in problems]
    concatenated_parameters = torch.cat(flat_parameters_by_problem)
    device = concatenated_parameters.device
    problem_index_of_element = torch.repeat_interleave(
        torch.arange(len(problems), device=device),
        torch.tensor(parameter_counts, device=device),
        output_size=concatenated_parameters.numel(),
    )
    # The part of a problem that has diverged gets these in place of its gradient and its loss.
    zero_gradient_by_problem = [torch.zeros_like(flat_parameters) for flat_parameters in flat_parameters_by_problem]
    zero_loss = torch.zeros((), dtype=concatenated_parameters.dtype, device=device)

    initial_validation_losses: List[float] = []
    initial_full_training_losses: List[Optional[float]] = []
    for problem, flat_parameters in zip(problems, flat_parameters_by_problem):
        initial_validation_losses.append(problem.validation_loss(flat_parameters))
        initial_full_training_loss = None
        if not problem.is_streaming:
            with torch.no_grad():
                initial_full_training_loss = float(
                    problem.loss(flat_parameters, problem.train_inputs, problem.train_targets)
                )
        initial_full_training_losses.append(initial_full_training_loss)
    checkpoint_steps = set(validation_checkpoint_steps(steps))
    previous_loss = torch.zeros(())
    batch_losses_by_problem: List[List[float]] = [[] for _ in problems]
    checkpoint_validation_losses_by_problem: List[List[float]] = [[] for _ in problems]
    has_diverged = [False] * len(problems)
    for step_index in range(steps):
        gradients: List[torch.Tensor] = []
        losses: List[torch.Tensor] = []
        for problem_index, problem in enumerate(problems):
            if not has_diverged[problem_index]:
                leaf_parameters = flat_parameters_by_problem[problem_index].detach().requires_grad_(True)
                batch_inputs, batch_targets = problem.training_batch(step_index)
                loss = problem.loss(leaf_parameters, batch_inputs, batch_targets)
                loss_value = float(loss.detach())
                if math.isfinite(loss_value):
                    (gradient,) = torch.autograd.grad(loss, [leaf_parameters], allow_unused=True)
                    if gradient is None:
                        return _run_one_problem_after_another(optimizer, problems, steps)
                    batch_losses_by_problem[problem_index].append(loss_value)
                    gradients.append(gradient)
                    losses.append(loss.detach())
                    continue
                has_diverged[problem_index] = True
            gradients.append(zero_gradient_by_problem[problem_index])
            losses.append(zero_loss)
        if all(has_diverged):
            break
        loss_by_element = torch.stack(losses)[problem_index_of_element]
        new_values = optimizer.step(
            loss_by_element,
            previous_loss,
            [(FLAT_PARAMETER_NAME, concatenated_parameters)],
            [torch.cat(gradients)],
        )
        concatenated_parameters = new_values[FLAT_PARAMETER_NAME]
        previous_loss = loss_by_element
        every_parameter_is_finite = bool(torch.isfinite(concatenated_parameters).all())
        is_checkpoint = step_index + 1 in checkpoint_steps
        for problem_index, (problem, flat_parameters) in enumerate(
            zip(problems, torch.split(concatenated_parameters, parameter_counts))
        ):
            if has_diverged[problem_index]:
                continue
            if not every_parameter_is_finite and not bool(torch.isfinite(flat_parameters).all()):
                has_diverged[problem_index] = True
                continue
            flat_parameters_by_problem[problem_index] = flat_parameters.clone()
            if is_checkpoint:
                checkpoint_validation_losses_by_problem[problem_index].append(
                    problem.validation_loss(flat_parameters_by_problem[problem_index])
                )
    return [
        (
            diverged_outcome(problem)
            if has_diverged[problem_index]
            else _outcome_after_the_last_step(
                problem,
                flat_parameters_by_problem[problem_index],
                initial_validation_losses[problem_index],
                initial_full_training_losses[problem_index],
                batch_losses_by_problem[problem_index],
                checkpoint_validation_losses_by_problem[problem_index],
            )
        )
        for problem_index, problem in enumerate(problems)
    ]


def check_scoring_arguments(
    problems: Sequence[EvaluationProblem], steps: int, scoring_path: str = DEFAULT_SCORING_PATH
) -> None:
    """Raise ValueError unless there is a problem, ``steps`` is at least 1, no streaming problem would use a
    training sample twice in ``steps`` steps and ``scoring_path`` is one of ``SCORING_PATHS``."""
    if scoring_path not in SCORING_PATHS:
        raise ValueError(f"unknown scoring path {scoring_path!r}; the scoring paths are {', '.join(SCORING_PATHS)}")
    if not problems:
        raise ValueError("a rule cannot be scored on an empty set of problems")
    if steps < 1:
        raise ValueError(f"a rule is scored over at least 1 step, not {steps}")
    longest_run = steps_without_sample_reuse(problems)
    if longest_run is not None and steps > longest_run:
        raise ValueError(
            f"{steps} steps would use training samples of a streaming problem twice: its pool holds samples for"
            f" {longest_run} steps (update_rule_problems.STREAMING_POOL_STEPS)"
        )


def score_rule(
    genome,
    genome_config,
    problems: Sequence[EvaluationProblem],
    steps: int,
    scoring_path: str = DEFAULT_SCORING_PATH,
) -> RuleScore:
    """Score one genome on every problem.

    A rule is valid when it diverges on no problem, ends on no problem with a validation loss above the
    initial one and lowers the validation loss on average in every family. The last condition makes a rule
    that changes no parameter, and so ends every problem at its initial loss, not valid. Validity is decided
    here and nowhere else.

    ``scoring_path`` "batched" trains the rule on all problems together (``run_rule_on_problems``) and
    "per_problem" on one problem after another (``run_rule_on_problem``, the reference).
    """
    check_scoring_arguments(problems, steps, scoring_path)
    try:
        optimizer = UpdateRuleOptimizer(genome, genome_config)
        with one_intra_op_thread():
            if scoring_path == "per_problem":
                outcomes = _run_one_problem_after_another(optimizer, problems, steps)
            else:
                outcomes = run_rule_on_problems(optimizer, problems, steps)
    except (ValueError, KeyError, RuntimeError) as error:
        # A graph with a cycle, a genome without the parameter_update node or a rule that cannot be applied
        # to a parameter must not end a search that has scored thousands of other rules.
        warnings.warn(f"an update rule could not be run and is scored as not valid: {error!r}", RuntimeWarning)
        return INVALID_SCORE
    per_problem = {field_name: [getattr(outcome, field_name) for outcome in outcomes] for field_name in SCORE_FIELDS}
    per_problem_diverged = [outcome.diverged for outcome in outcomes]
    family_means = {
        family: {
            field_name: mean_of_defined([per_problem[field_name][index] for index in problem_indices])
            for field_name in SCORE_FIELDS
        }
        for family, problem_indices in problem_indices_by_family(problems).items()
    }
    lowers_validation_loss_in_every_family = all(
        means["final_validation_log_ratio"] < 0.0 for means in family_means.values()
    )
    ends_some_problem_above_its_initial_loss = any(value > 0.0 for value in per_problem["final_validation_log_ratio"])
    return RuleScore(
        valid=(
            not any(per_problem_diverged)
            and not ends_some_problem_above_its_initial_loss
            and lowers_validation_loss_in_every_family
        ),
        final_validation_log_ratio=mean_of_defined(per_problem["final_validation_log_ratio"]),
        training_area_log_ratio=mean_of_defined(per_problem["training_area_log_ratio"]),
        per_problem_final_validation_log_ratio=per_problem["final_validation_log_ratio"],
        per_problem_training_area_log_ratio=per_problem["training_area_log_ratio"],
        validation_area_log_ratio=mean_of_defined(per_problem["validation_area_log_ratio"]),
        final_training_log_ratio=mean_of_defined(per_problem["final_training_log_ratio"]),
        per_problem_validation_area_log_ratio=per_problem["validation_area_log_ratio"],
        per_problem_final_training_log_ratio=per_problem["final_training_log_ratio"],
        per_problem_diverged=per_problem_diverged,
        family_means=family_means,
    )


@dataclass
class FamilyStandardization:
    """Puts the family means of several problem families on one scale.

    ``center[family][field]`` and ``scale[family][field]`` are the mean and the standard deviation, over
    the seed rules, of the family mean each seed reaches at the learning-rate factor that is best for that
    family and field (``evolve_update_rules.tune_seeds``). The standardized value of a rule is the mean,
    over the families, of (family mean - center) / scale. So 0 is not the average tuned seed: a tuned seed
    has one factor for all families, while the center takes every family at its own best factor. A rule
    that is one between-seed standard deviation better in every family has a value lower by 1.

    Center and scale are NaN where the field is not defined (``final_training_log_ratio`` on a streaming
    family); every standardized value of such a family and field is NaN. A scale below
    ``SMALLEST_STANDARDIZATION_SCALE`` is an error: the seeds then tie in that family, and dividing by the
    scale would multiply the differences of rules in the family by more than 1 / SMALLEST_STANDARDIZATION_SCALE.
    """

    center: Dict[str, Dict[str, float]]
    scale: Dict[str, Dict[str, float]]

    def __post_init__(self) -> None:
        for family, scale_by_field in self.scale.items():
            for field_name, scale in scale_by_field.items():
                if not math.isnan(scale) and not scale >= SMALLEST_STANDARDIZATION_SCALE:
                    raise ValueError(
                        f"the scale of {field_name} in the family {family} is {scale:g}, below"
                        f" {SMALLEST_STANDARDIZATION_SCALE:g}: the seed rules tie there, so the family cannot be"
                        " standardized"
                    )

    @property
    def families(self) -> List[str]:
        return list(self.center)

    def standardized_family_value(self, family_mean: float, family: str, field_name: str) -> float:
        return (family_mean - self.center[family][field_name]) / self.scale[family][field_name]

    def standardized_value(self, score: RuleScore, field_name: str) -> float:
        """Mean over this object's families of the standardized family means of ``score``."""
        if not score.family_means:
            return LOG_RATIO_CAP / SMALLEST_STANDARDIZATION_SCALE
        missing_families = [family for family in self.center if family not in score.family_means]
        if missing_families:
            raise ValueError(f"the score has no problems of the families {missing_families}")
        return float(
            np.mean(
                [
                    self.standardized_family_value(score.family_means[family][field_name], family, field_name)
                    for family in self.center
                ]
            )
        )


def rule_content_key(genome) -> Hashable:
    """Everything the interpreter reads from a genome: two genomes with equal keys compute the same updates.

    The key covers the live part alone (``update_rule_graph.live_node_keys``), so genomes that differ only
    in nodes and connections that cannot influence the parameter update share one key and are run once.
    The converse does not hold: two genomes with different keys can compute the same updates, for example
    when their hidden nodes have other keys.
    """
    incoming = live_incoming_connections(genome)
    nodes = []
    for node_key in sorted(incoming):
        node = genome.nodes[node_key]
        input_count = len(incoming[node_key])
        # A node without input is the constant activation(bias), and one value is its own sum, product,
        # maximum and minimum: what cannot change an update is left out of the key.
        aggregation = node.aggregation if input_count > 1 else ""
        response = float(node.response) if input_count > 0 else 1.0
        nodes.append((node_key, node.activation, aggregation, float(node.bias), response))
    connections = tuple(
        sorted(
            (source_key, target_key, weight)
            for target_key, node_inputs in incoming.items()
            for source_key, weight in node_inputs
        )
    )
    return tuple(nodes), connections, update_scale_of(genome)


# --------------------------------------------------------------------------------------------------
# The code that a run expects
# --------------------------------------------------------------------------------------------------
class CodeChangedDuringRun(Exception):
    """A repository file or the NEAT config differs from the start record of the run that loads it.

    It derives from ``Exception`` and not from one of the errors that ``score_rule`` scores as a rule that cannot
    be run (ValueError, KeyError and RuntimeError), so that it ends the run. A worker of a pool sends it to the
    process that waits for the task, which raises it there."""


@dataclass(frozen=True)
class ExpectedCode:
    """What a run recorded of its code at the start (``evolve_update_rules.code_state``): the SHA-256 of the
    repository files of the modules it had loaded, by path relative to ``repository_directory`` (None for a file
    that did not exist when the record was read), and the SHA-256 of its NEAT config."""

    repository_directory: str
    source_file_sha256: Dict[str, Optional[str]]
    config_file_sha256: str


# The code that the enclosing expecting_code expects; None outside it.
_expected_code: Optional[ExpectedCode] = None


@contextlib.contextmanager
def expecting_code(code: ExpectedCode) -> Iterator[None]:
    """Expect ``code`` in the enclosed block: every ``RuleEvaluator`` with workers made there, its workers and
    ``check_config_file`` compare the code with it. The expectation that held before is restored when the block
    ends, also when it raises."""
    global _expected_code
    previous_expected_code = _expected_code
    _expected_code = code
    try:
        yield
    finally:
        _expected_code = previous_expected_code


def expected_code() -> Optional[ExpectedCode]:
    """The code that the enclosing ``expecting_code`` expects; None outside it."""
    return _expected_code


def file_sha256(path) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def file_change_times(path) -> Tuple[int, int]:
    """The modification and status change times of the file ``path`` in nanoseconds (``st_mtime_ns`` and
    ``st_ctime_ns``). A write of the file after they were read changes them, also one that restores an earlier
    content, unless the timestamps of the file system are too coarse to tell the write from the reading."""
    status = os.stat(path)
    return status.st_mtime_ns, status.st_ctime_ns


def recorded_file_change_times(code: ExpectedCode) -> Dict[str, Optional[Tuple[int, int]]]:
    """The change times (``file_change_times``) of every file that ``code`` records, None for a file without them."""
    change_times: Dict[str, Optional[Tuple[int, int]]] = {}
    for relative_path in sorted(code.source_file_sha256):
        try:
            change_times[relative_path] = file_change_times(Path(code.repository_directory) / relative_path)
        except OSError:
            change_times[relative_path] = None
    return change_times


def repository_source_file(module, repository_root: Path) -> Optional[str]:
    """The path, relative to the resolved path ``repository_root``, of the Python file of ``module`` when that file
    lies in the repository and outside its tests; None otherwise.

    A module whose ``__file__`` is not an absolute path of a file is left out: ``torch.classes`` and
    ``torch.ops`` give the bare names ``_classes.py`` and ``_ops.py``, which would otherwise resolve against the
    working directory."""
    module_file = getattr(module, "__file__", None)
    if not module_file or not module_file.endswith(".py") or not os.path.isabs(module_file):
        return None
    path = Path(module_file).resolve()
    if not path.is_file():
        return None
    try:
        relative_path = path.relative_to(repository_root)
    except ValueError:
        return None
    if relative_path.parts[0] == "tests" or "site-packages" in relative_path.parts:
        return None
    return relative_path.as_posix()


def differences_from_expected_code(
    code: ExpectedCode,
    relative_paths: Sequence[str],
    change_times: Optional[Dict[str, Optional[Tuple[int, int]]]] = None,
) -> List[str]:
    """The files of ``relative_paths`` (relative to ``code.repository_directory``) whose SHA-256 is not the one that
    ``code`` records or that ``code`` does not list, each with what differs. With ``change_times``
    (``recorded_file_change_times``, read before these files were loaded) also the recorded files written since:
    their content may have differed when they were loaded, even when it has the recorded SHA-256 again."""
    differences = []
    for relative_path in relative_paths:
        if relative_path not in code.source_file_sha256:
            differences.append(f"{relative_path}: a repository file that the start record does not list")
            continue
        path = Path(code.repository_directory) / relative_path
        recorded_sha256 = code.source_file_sha256[relative_path]
        try:
            current_change_times = file_change_times(path)
            current_sha256 = file_sha256(path)
        except OSError as error:
            differences.append(f"{relative_path}: cannot be read ({error})")
            continue
        if recorded_sha256 is None or current_sha256 != recorded_sha256:
            differences.append(f"{relative_path}: SHA-256 {current_sha256}, the start record has {recorded_sha256}")
        elif change_times is not None and current_change_times != change_times.get(relative_path):
            differences.append(
                f"{relative_path}: written after the pool of workers started, so a worker can have loaded a content"
                " other than the recorded one (the SHA-256 that the file has now is the recorded one)"
            )
    return differences


def check_recorded_source_files(code: ExpectedCode) -> None:
    """Raise ``CodeChangedDuringRun`` when a file that ``code`` records has another SHA-256 or cannot be read."""
    differences = differences_from_expected_code(code, sorted(code.source_file_sha256))
    if differences:
        raise CodeChangedDuringRun(
            "the code differs from the start record of the run when a pool of workers is to start: "
            + "; ".join(differences)
        )


def check_config_file(config_file: str) -> None:
    """Raise ``CodeChangedDuringRun`` when the SHA-256 of the NEAT config ``config_file`` is not the one of the
    code that the enclosing ``expecting_code`` expects; check nothing outside it."""
    if _expected_code is None:
        return
    current_sha256 = file_sha256(config_file)
    if current_sha256 != _expected_code.config_file_sha256:
        raise CodeChangedDuringRun(
            f"the NEAT config {config_file} has the SHA-256 {current_sha256}; the start record of the run has"
            f" {_expected_code.config_file_sha256}"
        )


# State of one worker process, set by _initialize_worker.
_worker_problems: List[EvaluationProblem] = []
_worker_steps = 0
_worker_scoring_path = DEFAULT_SCORING_PATH
_worker_expected_code: Optional[ExpectedCode] = None
# The change times of the recorded files that the evaluator of the worker read before it started its pool.
_worker_file_change_times: Optional[Dict[str, Optional[Tuple[int, int]]]] = None
# The names of the modules and the repository files that the worker has compared with _worker_expected_code, and
# the differences it found.
_worker_compared_module_names: Set[str] = set()
_worker_compared_files: Set[str] = set()
_worker_code_differences: List[str] = []


def _initialize_worker(
    problems: Sequence[EvaluationProblem],
    steps: int,
    scoring_path: str,
    code: Optional[ExpectedCode] = None,
    file_change_times: Optional[Dict[str, Optional[Tuple[int, int]]]] = None,
) -> None:
    global _worker_problems, _worker_steps, _worker_scoring_path, _worker_expected_code, _worker_file_change_times
    global _worker_compared_module_names, _worker_compared_files, _worker_code_differences
    torch.set_num_threads(1)
    _worker_problems = list(problems)
    _worker_steps = steps
    _worker_scoring_path = scoring_path
    _worker_expected_code = code
    _worker_file_change_times = file_change_times
    _worker_compared_module_names = set()
    _worker_compared_files = set()
    _worker_code_differences = []
    # The differences are raised by the next task and not here: a pool replaces a worker whose initializer
    # raises with a new one, without end.
    _compare_the_newly_loaded_modules()


def _compare_the_newly_loaded_modules() -> None:
    """Compare the repository files of the modules loaded since the last call with ``_worker_expected_code`` and
    ``_worker_file_change_times`` and add what differs to ``_worker_code_differences``."""
    if _worker_expected_code is None:
        return
    new_module_names = [name for name in list(sys.modules) if name not in _worker_compared_module_names]
    _worker_compared_module_names.update(new_module_names)
    repository_root = Path(_worker_expected_code.repository_directory).resolve()
    loaded_files = {repository_source_file(sys.modules.get(name), repository_root) for name in new_module_names}
    new_files = sorted(loaded_files - {None} - _worker_compared_files)
    _worker_compared_files.update(new_files)
    _worker_code_differences.extend(
        differences_from_expected_code(_worker_expected_code, new_files, _worker_file_change_times)
    )


def _raise_if_the_worker_code_differs() -> None:
    _compare_the_newly_loaded_modules()
    if _worker_code_differences:
        raise CodeChangedDuringRun(
            "a worker process loaded code that differs from the start record of the run: "
            + "; ".join(_worker_code_differences)
        )


def _score_in_worker(genome) -> RuleScore:
    _raise_if_the_worker_code_differs()
    score = score_rule(genome, TENSOR_FUNCTION_SETS, _worker_problems, _worker_steps, _worker_scoring_path)
    # A module that scoring loaded is compared before the score is used.
    _raise_if_the_worker_code_differs()
    return score


class RuleEvaluator:
    """Scores genomes on a fixed set of problems for a fixed number of steps.

    ``rules_run`` is the number of rules this evaluator has run: the genomes whose content key
    (``rule_content_key``) it had not seen before, a rule that could not be run included. A genome with a
    known key gets the stored score and is not counted again. Search budgets are counted in this number.
    Every rule is scored with ``scoring_path`` (see ``score_rule``), in this process and in the workers.

    An evaluator with workers made inside ``expecting_code`` reads the change times of the files that the expected
    code records (``recorded_file_change_times``) and raises ``CodeChangedDuringRun`` when one of these files
    differs from the expectation (``check_recorded_source_files``); then it starts its workers and gives them the
    expected code and the change times. Every worker compares the repository files of the modules it has loaded
    with them when it starts and before and after every task, and a task of a worker that has loaded a file whose
    SHA-256 differs, a file written since the change times were read or a repository file that the expectation
    does not list raises ``CodeChangedDuringRun``. Scoring in this process compares nothing: its modules were
    loaded before the start record was read.
    """

    def __init__(
        self,
        problems: Sequence[EvaluationProblem],
        steps: int,
        worker_count: int = 1,
        scoring_path: str = DEFAULT_SCORING_PATH,
    ) -> None:
        check_scoring_arguments(problems, steps, scoring_path)
        self.problems = list(problems)
        self.steps = steps
        self.scoring_path = scoring_path
        self.worker_count = max(1, int(worker_count))
        self.rules_run = 0
        self._score_by_content_key: Dict[Hashable, RuleScore] = {}
        self._pool: Optional[multiprocessing.pool.Pool] = None
        if self.worker_count > 1:
            code = expected_code()
            change_times = None
            if code is not None:
                # The change times are read before the comparison: a file written after they were read has other
                # change times when a worker compares it. The files are compared in this process because a worker
                # that cannot import a recorded file ends before its initializer runs, and a pool replaces such a
                # worker with a new one without end.
                change_times = recorded_file_change_times(code)
                check_recorded_source_files(code)
            # "spawn" starts every worker from a fresh interpreter: no thread or lock state is inherited
            # from this process, and the behavior is the same on Linux, macOS and Windows.
            self._pool = multiprocessing.get_context("spawn").Pool(
                self.worker_count,
                initializer=_initialize_worker,
                initargs=(self.problems, self.steps, self.scoring_path, code, change_times),
            )

    def score_many(self, genomes: Sequence) -> List[RuleScore]:
        """Return the score of every genome, in order."""
        content_keys = [rule_content_key(genome) for genome in genomes]
        genome_by_missing_key: Dict[Hashable, object] = {}
        for genome, content_key in zip(genomes, content_keys):
            if content_key not in self._score_by_content_key and content_key not in genome_by_missing_key:
                genome_by_missing_key[content_key] = genome
        missing_genomes = list(genome_by_missing_key.values())
        if self._pool is not None and len(missing_genomes) > 1:
            chunk_size = max(1, len(missing_genomes) // (4 * self.worker_count))
            new_scores = self._pool.map(_score_in_worker, missing_genomes, chunksize=chunk_size)
        else:
            new_scores = [
                score_rule(genome, TENSOR_FUNCTION_SETS, self.problems, self.steps, self.scoring_path)
                for genome in missing_genomes
            ]
        for content_key, score in zip(genome_by_missing_key, new_scores):
            self._score_by_content_key[content_key] = score
        self.rules_run += len(missing_genomes)
        return [self._score_by_content_key[content_key] for content_key in content_keys]

    def score(self, genome) -> RuleScore:
        return self.score_many([genome])[0]

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def __enter__(self) -> "RuleEvaluator":
        return self

    def __exit__(self, exception_type, exception_value, traceback) -> None:
        self.close()
