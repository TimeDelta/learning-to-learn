"""Problems on which update rules are scored.

A problem is one model with one fixed initialization, a source of training batches and a validation set.
``EvaluationProblem`` keeps the model's parameters as one flat vector: every function an update rule can use
(update_rule_graph.py) acts elementwise, so a rule applied to the concatenation of all parameter tensors
computes the same numbers as the rule applied to each tensor in turn, with one graph evaluation per step
in place of one per tensor.

Families (``PROBLEM_FAMILIES``). "Streaming" means that every step draws the next ``STREAMING_BATCH_SIZE``
samples of a pool that holds samples for ``STREAMING_POOL_STEPS`` steps. Within that many steps a sample is
used for at most one update, so the loss on a batch before the update estimates the loss on unseen data and
a rule cannot gain by memorizing training samples; ``update_rule_evaluation`` refuses to score a rule over
more steps (``steps_without_sample_reuse``).

``noisy_regression_full_batch``
    ``tasks.RegressionTask`` with ``models.ManyLossMinimaModel``; every step uses all training samples
    (50 to 700 of them). This is the benchmark of the first update-rule results in the README. Targets carry
    Gaussian noise and the model has more parameters than most problems have training samples, so a rule
    that lowers training loss quickly fits noise: validation loss can reach its lowest value long before
    the last step and rise afterwards. Kept as a diagnostic, not as a selection benchmark.

``noisy_regression_streaming``
    The same data generator and model with streaming batches.

``teacher_student_streaming``
    Targets are the outputs of a second, randomly initialized ``ManyLossMinimaModel`` (the teacher), without
    noise, and the batches are streaming. The lowest reachable loss is zero, so differences between rules
    are differences in how fast they optimize.

``least_squares``
    Linear least squares in 10 to 50 dimensions with a known optimum. The inputs have a second-moment
    matrix H whose condition number is 10 to 1000, with eigenvectors on the coordinate axes or rotated
    (see ``_least_squares_problem``). Validation loss is the exact excess risk (w - w*)^T H (w - w*), whose
    Hessian is 2H. The training loss is a mean over 4 * dimension samples: its Hessian is twice their sample
    second moment, which is not diagonal on the axis-aligned problems either and in most draws has a larger
    condition number than H.

``mixture_classification_streaming``
    Classification of samples from 2 to 5 Gaussian classes in 2 to 10 dimensions with cross-entropy loss, a
    ``tanh`` network and streaming batches. The classes overlap, so the lowest expected loss is above zero.
    ``EvaluationProblem.details["bayes_cross_entropy"]`` holds the cross-entropy of the true class posterior
    on the validation samples: an estimate of that lowest loss, with sampling error, below which a trained
    model can still end on these samples.
"""

from __future__ import annotations

import collections
import contextlib
import math
import random
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.func import functional_call

from data import generate_complex_regression_data
from models import ManyLossMinimaModel
from tasks import RegressionTask

LOSS_FUNCTIONS: Dict[str, Callable] = {
    "mean_squared_error": torch.nn.functional.mse_loss,
    "cross_entropy": torch.nn.functional.cross_entropy,
}

STREAMING_BATCH_SIZE = 64
# A streaming problem holds enough samples for this many steps before its pool repeats.
STREAMING_POOL_STEPS = 200
STREAMING_VALIDATION_SAMPLES = 1000

# teacher_student_streaming: the teacher's initial weights are multiplied by this factor, which makes its
# output vary more over the input range than a freshly initialized student's does.
TEACHER_WEIGHT_SCALE = 2.0
TEACHER_STANDARDIZATION_SAMPLES = 20_000


@dataclass
class EvaluationProblem:
    """One task with one fixed model initialization."""

    train_inputs: torch.Tensor
    train_targets: torch.Tensor
    validation_inputs: torch.Tensor
    validation_targets: torch.Tensor
    initial_parameters: Dict[str, torch.Tensor]
    model: torch.nn.Module
    family: str = "noisy_regression_full_batch"
    loss_name: str = "mean_squared_error"
    # None: every step uses all training samples. Otherwise step t uses samples [t * batch_size,
    # (t + 1) * batch_size) of the training pool, wrapping around at its end.
    batch_size: Optional[int] = None
    # Numbers that describe how the problem was drawn (dimension, condition number, ...); not used in scoring.
    details: Dict[str, float] = field(default_factory=dict)
    # What the data were drawn from, where a test can check the data against it (the teacher model of
    # teacher_student_streaming, the class means of mixture_classification_streaming, ...); not used in scoring.
    generating_parameters: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.parameter_names: List[str] = list(self.initial_parameters)
        self.parameter_shapes: List[torch.Size] = [self.initial_parameters[name].shape for name in self.parameter_names]
        self.parameter_sizes: List[int] = [int(self.initial_parameters[name].numel()) for name in self.parameter_names]
        self.initial_flat_parameters: torch.Tensor = torch.cat(
            [self.initial_parameters[name].detach().reshape(-1) for name in self.parameter_names]
        ).clone()
        self._loss_function = LOSS_FUNCTIONS[self.loss_name]
        # Scores are log ratios to these losses, so they must be positive and finite.
        with torch.no_grad():
            reference_losses = {
                "validation loss": self.validation_loss(self.initial_flat_parameters),
                "loss on the first training batch": float(
                    self.loss(self.initial_flat_parameters, *self.training_batch(0))
                ),
            }
        for loss_name, loss_value in reference_losses.items():
            if not 0.0 < loss_value < math.inf:
                raise ValueError(
                    f"the {loss_name} at the initial parameters is {loss_value}; it must be positive and finite"
                )

    @property
    def is_streaming(self) -> bool:
        return self.batch_size is not None

    def unflatten(self, flat_parameters: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return views of ``flat_parameters`` with the names and shapes the model expects."""
        pieces = torch.split(flat_parameters, self.parameter_sizes)
        return {
            name: piece.view(shape) for name, piece, shape in zip(self.parameter_names, pieces, self.parameter_shapes)
        }

    def loss(self, flat_parameters: torch.Tensor, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        predictions = functional_call(self.model, self.unflatten(flat_parameters), (inputs,))
        return self._loss_function(predictions, targets)

    def training_batch(self, step_index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the inputs and targets of step ``step_index`` (0 for the first step)."""
        if self.batch_size is None:
            return self.train_inputs, self.train_targets
        pool_size = self.train_inputs.shape[0]
        first_sample = (step_index * self.batch_size) % pool_size
        last_sample = first_sample + self.batch_size
        if last_sample <= pool_size:
            return self.train_inputs[first_sample:last_sample], self.train_targets[first_sample:last_sample]
        sample_indices = torch.arange(first_sample, last_sample) % pool_size
        return self.train_inputs[sample_indices], self.train_targets[sample_indices]

    def steps_without_sample_reuse(self) -> Optional[int]:
        """Number of steps before a streaming problem's pool repeats; None for a full-batch problem."""
        if self.batch_size is None:
            return None
        return self.train_inputs.shape[0] // self.batch_size

    def validation_loss(self, flat_parameters: torch.Tensor) -> float:
        with torch.no_grad():
            return float(self.loss(flat_parameters, self.validation_inputs, self.validation_targets))


def steps_without_sample_reuse(problems: Sequence[EvaluationProblem]) -> Optional[int]:
    """The largest number of steps in which no streaming problem of ``problems`` uses a training sample twice;
    None when no problem streams."""
    step_counts = [problem.steps_without_sample_reuse() for problem in problems if problem.is_streaming]
    return min(step_counts) if step_counts else None


@contextlib.contextmanager
def one_intra_op_thread() -> Iterator[None]:
    """Run the enclosed code with one torch intra-op thread and restore the previous setting afterwards."""
    previous_thread_count = torch.get_num_threads()
    if previous_thread_count != 1:
        torch.set_num_threads(1)
    try:
        yield
    finally:
        if previous_thread_count != 1:
            torch.set_num_threads(previous_thread_count)


@contextlib.contextmanager
def seeded_random_state(random_seed: int) -> Iterator[None]:
    """Seed Python's, NumPy's and torch's global generators and restore their states afterwards."""
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)


def _initial_parameters(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}


def _float_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.tensor(array, dtype=torch.float32)


def _noisy_regression_full_batch_problem() -> EvaluationProblem:
    task = RegressionTask.random_init(silent=True)
    model = ManyLossMinimaModel(task.train_data.inputs.shape[-1])
    return EvaluationProblem(
        train_inputs=_float_tensor(task.train_data.inputs),
        train_targets=_float_tensor(task.train_data.outputs),
        validation_inputs=_float_tensor(task.valid_data.inputs),
        validation_targets=_float_tensor(task.valid_data.outputs),
        initial_parameters=_initial_parameters(model),
        model=model,
        family="noisy_regression_full_batch",
    )


def _noisy_regression_streaming_problem() -> EvaluationProblem:
    latent_dimension = random.randint(1, 10)
    observed_dimension = random.randint(1, 10)
    pool_sample_count = STREAMING_BATCH_SIZE * STREAMING_POOL_STEPS
    inputs, targets = generate_complex_regression_data(
        pool_sample_count + STREAMING_VALIDATION_SAMPLES, latent_dimension, observed_dimension
    )
    model = ManyLossMinimaModel(observed_dimension)
    return EvaluationProblem(
        train_inputs=_float_tensor(inputs[:pool_sample_count]),
        train_targets=_float_tensor(targets[:pool_sample_count]),
        validation_inputs=_float_tensor(inputs[pool_sample_count:]),
        validation_targets=_float_tensor(targets[pool_sample_count:]),
        initial_parameters=_initial_parameters(model),
        model=model,
        family="noisy_regression_streaming",
        batch_size=STREAMING_BATCH_SIZE,
        details={"latent_dimension": latent_dimension, "input_dimension": observed_dimension},
    )


def _teacher_student_streaming_problem() -> EvaluationProblem:
    input_dimension = random.randint(1, 10)
    pool_sample_count = STREAMING_BATCH_SIZE * STREAMING_POOL_STEPS
    teacher = ManyLossMinimaModel(input_dimension)
    with torch.no_grad():
        for teacher_parameter in teacher.parameters():
            teacher_parameter.mul_(TEACHER_WEIGHT_SCALE)
        # Targets are standardized with the teacher's output mean and standard deviation over the input
        # distribution, so the loss of a constant zero prediction is close to 1 on every problem.
        reference_outputs = teacher(torch.randn(TEACHER_STANDARDIZATION_SAMPLES, input_dimension))
        output_mean, output_standard_deviation = reference_outputs.mean(), reference_outputs.std()
        train_inputs = torch.randn(pool_sample_count, input_dimension)
        train_targets = (teacher(train_inputs) - output_mean) / output_standard_deviation
        validation_inputs = torch.randn(STREAMING_VALIDATION_SAMPLES, input_dimension)
        validation_targets = (teacher(validation_inputs) - output_mean) / output_standard_deviation
    student = ManyLossMinimaModel(input_dimension)
    return EvaluationProblem(
        train_inputs=train_inputs,
        train_targets=train_targets,
        validation_inputs=validation_inputs,
        validation_targets=validation_targets,
        initial_parameters=_initial_parameters(student),
        model=student,
        family="teacher_student_streaming",
        batch_size=STREAMING_BATCH_SIZE,
        details={"input_dimension": input_dimension},
        generating_parameters={
            "teacher": teacher,
            "target_mean": float(output_mean),
            "target_standard_deviation": float(output_standard_deviation),
        },
    )


def _least_squares_problem() -> EvaluationProblem:
    """Least squares with inputs of second moment H = Q diag(eigenvalues) Q^T and optimum w*.

    The eigenvalues are spaced evenly on a logarithmic scale between ``largest / condition_number`` and
    ``largest``, with ``condition_number`` = 10^U(1, 3) and ``largest`` = 10^U(-0.5, 0.5). Q is the identity
    or, with probability 1/2, a random rotation. Training data: 4 * dimension inputs drawn from N(0, H) with
    targets ``inputs @ w*`` and no noise, so the training loss is minimized by w* with value zero.
    Validation data: ``dimension`` inputs chosen so that the mean squared error equals (w - w*)^T H (w - w*)
    exactly. The model is linear without a bias and starts at zero.

    ``details`` holds the condition number and the largest eigenvalue of H (the Hessian of the validation
    loss, 2H, has the same condition number and twice the largest eigenvalue) and the condition number and
    the largest eigenvalue of the Hessian of the training loss, 2 X^T X / n for the n training inputs X. The
    training loss is the one a rule descends: gradient descent with a step size above 2 / its largest
    eigenvalue diverges.
    """
    dimension = random.randint(10, 50)
    condition_number = 10.0 ** np.random.uniform(1.0, 3.0)
    largest_eigenvalue = 10.0 ** np.random.uniform(-0.5, 0.5)
    eigenvalues = largest_eigenvalue * np.logspace(-math.log10(condition_number), 0.0, dimension)
    is_rotated = bool(np.random.random() < 0.5)
    eigenvectors = (
        np.linalg.qr(np.random.standard_normal((dimension, dimension)))[0] if is_rotated else np.eye(dimension)
    )
    hessian_square_root = eigenvectors * np.sqrt(eigenvalues)[None, :]  # H = square_root @ square_root.T
    optimum = np.random.standard_normal(dimension)
    train_inputs = np.random.standard_normal((4 * dimension, dimension)) @ hessian_square_root.T
    validation_inputs = math.sqrt(dimension) * hessian_square_root.T
    model = torch.nn.Linear(dimension, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    training_loss_hessian_eigenvalues = np.linalg.eigvalsh(2.0 * train_inputs.T @ train_inputs / len(train_inputs))
    return EvaluationProblem(
        train_inputs=_float_tensor(train_inputs),
        train_targets=_float_tensor(train_inputs @ optimum).unsqueeze(-1),
        validation_inputs=_float_tensor(validation_inputs),
        validation_targets=_float_tensor(validation_inputs @ optimum).unsqueeze(-1),
        initial_parameters=_initial_parameters(model),
        model=model,
        family="least_squares",
        details={
            "dimension": dimension,
            "condition_number": float(condition_number),
            "largest_eigenvalue": float(largest_eigenvalue),
            "is_rotated": float(is_rotated),
            "training_loss_condition_number": float(
                training_loss_hessian_eigenvalues[-1] / training_loss_hessian_eigenvalues[0]
            ),
            "training_loss_largest_hessian_eigenvalue": float(training_loss_hessian_eigenvalues[-1]),
        },
        generating_parameters={
            "second_moment": hessian_square_root @ hessian_square_root.T,
            "optimum": optimum,
        },
    )


def _mixture_classification_streaming_problem() -> EvaluationProblem:
    input_dimension = random.randint(2, 10)
    class_count = random.randint(2, 5)
    # Distance scale between class means, in units of the within-class standard deviation.
    class_separation = np.random.uniform(2.0, 4.0)
    class_means = (
        np.random.standard_normal((class_count, input_dimension)) * class_separation / math.sqrt(2 * input_dimension)
    )
    class_standard_deviations = np.random.uniform(0.5, 1.5, size=(class_count, input_dimension))

    def draw_samples(sample_count: int) -> Tuple[np.ndarray, np.ndarray]:
        labels = np.random.randint(0, class_count, sample_count)
        inputs = class_means[labels] + class_standard_deviations[labels] * np.random.standard_normal(
            (sample_count, input_dimension)
        )
        return inputs, labels

    pool_sample_count = STREAMING_BATCH_SIZE * STREAMING_POOL_STEPS
    train_inputs, train_labels = draw_samples(pool_sample_count)
    validation_inputs, validation_labels = draw_samples(STREAMING_VALIDATION_SAMPLES)
    # Cross-entropy of the true class posterior on the validation samples: an estimate of the lowest expected
    # loss, with the sampling error of 1000 samples.
    standardized = (validation_inputs[:, None, :] - class_means[None]) / class_standard_deviations[None]
    log_density = -0.5 * (standardized**2).sum(axis=-1) - np.log(class_standard_deviations).sum(axis=-1)[None]
    log_posterior = log_density - np.logaddexp.reduce(log_density, axis=1, keepdims=True)
    bayes_cross_entropy = float(-log_posterior[np.arange(STREAMING_VALIDATION_SAMPLES), validation_labels].mean())
    bayes_error_rate = float((log_posterior.argmax(axis=1) != validation_labels).mean())
    model = torch.nn.Sequential(
        torch.nn.Linear(input_dimension, 16),
        torch.nn.Tanh(),
        torch.nn.Linear(16, 16),
        torch.nn.Tanh(),
        torch.nn.Linear(16, class_count),
    )
    return EvaluationProblem(
        train_inputs=_float_tensor(train_inputs),
        train_targets=torch.tensor(train_labels, dtype=torch.long),
        validation_inputs=_float_tensor(validation_inputs),
        validation_targets=torch.tensor(validation_labels, dtype=torch.long),
        initial_parameters=_initial_parameters(model),
        model=model,
        family="mixture_classification_streaming",
        loss_name="cross_entropy",
        batch_size=STREAMING_BATCH_SIZE,
        details={
            "input_dimension": input_dimension,
            "class_count": class_count,
            "bayes_cross_entropy": bayes_cross_entropy,
            "bayes_error_rate": bayes_error_rate,
        },
        generating_parameters={"class_means": class_means, "class_standard_deviations": class_standard_deviations},
    )


# name -> function that draws one problem from the global random generators
PROBLEM_FAMILIES: Dict[str, Callable[[], EvaluationProblem]] = {
    "noisy_regression_full_batch": _noisy_regression_full_batch_problem,
    "noisy_regression_streaming": _noisy_regression_streaming_problem,
    "teacher_student_streaming": _teacher_student_streaming_problem,
    "least_squares": _least_squares_problem,
    "mixture_classification_streaming": _mixture_classification_streaming_problem,
}
DEFAULT_PROBLEM_FAMILY = "noisy_regression_full_batch"
# Added to a suite's seed so that two families of one suite never draw from the same random stream.
# The first family keeps the plain seed: its problems are those of the first README results.
FAMILY_SEED_STRIDE = 10_000_019
FAMILY_SEED_OFFSETS: Dict[str, int] = {
    family: family_index * FAMILY_SEED_STRIDE for family_index, family in enumerate(PROBLEM_FAMILIES)
}


def make_problems(
    problem_count: int, random_seed: int, family: str = DEFAULT_PROBLEM_FAMILY
) -> List[EvaluationProblem]:
    """Draw ``problem_count`` problems of one family from one seed; the global random state is restored.

    The problems are drawn with one intra-op thread, so that they do not depend on the thread count of
    the calling process.
    """
    if family not in PROBLEM_FAMILIES:
        raise ValueError(f"unknown problem family {family!r}; known: {sorted(PROBLEM_FAMILIES)}")
    draw_problem = PROBLEM_FAMILIES[family]
    with seeded_random_state(random_seed), one_intra_op_thread(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [draw_problem() for _ in range(problem_count)]


def make_problem_suite(families: Sequence[str], problems_per_family: int, random_seed: int) -> List[EvaluationProblem]:
    """Draw ``problems_per_family`` problems of every family in ``families``, family after family.

    Family ``f`` is drawn from the seed ``random_seed + FAMILY_SEED_OFFSETS[f]``. A family named twice would
    give the same problems twice and is an error.
    """
    repeated_families = sorted(family for family, count in collections.Counter(families).items() if count > 1)
    if repeated_families:
        raise ValueError(f"the families {repeated_families} are named more than once")
    problems: List[EvaluationProblem] = []
    for family in families:
        if family not in PROBLEM_FAMILIES:
            raise ValueError(f"unknown problem family {family!r}; known: {sorted(PROBLEM_FAMILIES)}")
        problems.extend(make_problems(problems_per_family, random_seed + FAMILY_SEED_OFFSETS[family], family))
    return problems


def problem_indices_by_family(problems: Sequence[EvaluationProblem]) -> Dict[str, List[int]]:
    """Positions in ``problems`` of the problems of each family, in order of first appearance."""
    indices: Dict[str, List[int]] = {}
    for problem_index, problem in enumerate(problems):
        indices.setdefault(problem.family, []).append(problem_index)
    return indices
