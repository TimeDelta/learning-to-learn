"""Tasks of the task embedding: their feature counts and data widths, and that importing tasks.py raises no
UserWarning and leaves the global random number generators of Python, NumPy and torch as they were."""

import json
import random
import subprocess
import sys
import warnings

import numpy as np
import pytest
from conftest import REPOSITORY_ROOT

import tasks
from metrics import MSELoss

# Seeds Python's random, NumPy's global generator and torch's generator, imports tasks.py and prints the SHA-256 digests
# of the three generator states before and after the import and the path of the tasks.py imported. At 06e9947 importing
# tasks.py built a RegressionTask of 4 samples to count its feature functions; building it drew from Python's random and
# NumPy's generator, and after seeding with 121 the check of that task's partitions, since deleted, warned (cosine
# similarity 0.824 of the outputs).
GENERATOR_STATES_SCRIPT = """
import hashlib
import json
import random

import numpy as np
import torch


def generator_state_digests():
    numpy_state = np.random.get_state()
    states = {
        "python_random": repr(random.getstate()).encode(),
        "numpy_global": repr(numpy_state[0]).encode() + numpy_state[1].tobytes() + repr(numpy_state[2:]).encode(),
        "torch_global": torch.random.get_rng_state().numpy().tobytes(),
    }
    return {name: hashlib.sha256(state).hexdigest() for name, state in states.items()}


random.seed(121)
np.random.seed(121)
torch.manual_seed(121)
digests_before_import = generator_state_digests()
import tasks

print(json.dumps({"before": digests_before_import, "after": generator_state_digests(), "tasks_file": tasks.__file__}))
"""


def test_importing_tasks_raises_no_user_warning_and_changes_no_generator_state():
    # in a new interpreter, in which a UserWarning is an error
    completed = subprocess.run(
        [sys.executable, "-B", "-W", "error::UserWarning", "-c", GENERATOR_STATES_SCRIPT],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    digests = json.loads(completed.stdout)
    assert digests["tasks_file"] == str(REPOSITORY_ROOT / "tasks.py")
    assert digests["after"] == digests["before"]


def test_the_feature_dimensions_are_four_values_of_each_of_the_18_feature_functions_of_a_regression_task():
    # the values at commit 06e9947, which counted the feature functions of a task built when tasks.py was imported
    assert tasks.TASK_FEATURE_DIMS == {"RegressionTask": 72}
    assert tasks.TASK_TYPE_TO_INDEX == {"RegressionTask": 0}
    assert tasks.TASK_INDEX_TO_TYPE == {0: "RegressionTask"}
    assert tasks.TASK_INDEX_TO_DIM == {0: 72}


@pytest.mark.parametrize("num_samples", [4, None])
def test_a_drawn_task_has_as_many_features_as_its_feature_dimension(num_samples):
    random.seed(101)
    np.random.seed(101)
    for name, task_class in tasks.TASK_TYPE_TO_CLASS.items():
        task = task_class.random_init(num_samples=num_samples, silent=True)
        assert len(task.feature_functions) == task_class.FEATURE_FUNCTION_COUNT
        assert [len(features) for features in task.features] == [task_class.FEATURE_FUNCTION_COUNT] * 4
        assert sum(len(features) for features in task.features) == tasks.TASK_FEATURE_DIMS[name]


def test_the_feature_function_count_of_a_hurst_task_is_the_number_of_its_feature_functions():
    random.seed(102)
    np.random.seed(102)
    with warnings.catch_warnings():
        # the statistics of SERIES_STATS warn about empty slices of series this short
        warnings.simplefilter("ignore", RuntimeWarning)
        task = tasks.HurstTargetTimeSeriesTransformTask(
            mean=np.zeros(2),
            stdev=np.ones(2),
            hurst_target=0.7,
            fbm_length=1.0,
            series_length=16,
            num_features=2,
            metrics=[MSELoss()],
            num_samples=4,
            train_ratio=0.5,
            silent=True,
        )
    assert len(task.feature_functions) == tasks.HurstTargetTimeSeriesTransformTask.FEATURE_FUNCTION_COUNT == 21


@pytest.mark.parametrize("declared_count", [17, 19])
def test_a_feature_function_count_that_is_not_the_number_of_feature_functions_is_an_error(monkeypatch, declared_count):
    monkeypatch.setattr(tasks.RegressionTask, "FEATURE_FUNCTION_COUNT", declared_count)
    random.seed(103)
    np.random.seed(103)
    with pytest.raises(ValueError, match="RegressionTask has 18 feature functions"):
        tasks.RegressionTask.random_init(num_samples=4, silent=True)


def test_the_output_width_of_a_task_dataset_is_the_width_of_its_outputs():
    dataset = tasks.TaskDataset(np.zeros((5, 2)), np.zeros((5, 3)))
    assert (dataset.num_input_features, dataset.num_output_features) == (2, 3)


def test_the_output_width_of_a_regression_task_is_the_width_of_its_targets():
    random.seed(104)
    np.random.seed(104)
    task = tasks.RegressionTask(
        true_dims=3, observed_dims=7, metrics=[MSELoss()], num_samples=20, train_ratio=0.5, silent=True
    )
    for data in (task.train_data, task.valid_data):
        assert data.inputs.shape[-1] == data.num_input_features == 7
        assert data.outputs.shape[-1] == data.num_output_features == 1
    # the last two feature functions of every task: the input width and the output width
    assert [features[-2:] for features in task.features] == [[7, 1]] * 4


def test_building_tasks_of_four_samples_raises_no_user_warning():
    # At seed 105 the second of these tasks has cosine similarities of 0.771 (inputs) and 0.734 (outputs) between the
    # feature values of its training data and those of its validation data, two samples each: the check of this
    # similarity that tasks.py had at 06e9947 warned about both.
    random.seed(105)
    np.random.seed(105)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for _ in range(2):
            tasks.RegressionTask.random_init(num_samples=4, silent=True)
