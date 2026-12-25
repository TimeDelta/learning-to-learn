"""Shared fixtures: an importable repository root, seed optimizers built per session, isolated test runs."""

from __future__ import annotations

import importlib.util
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

# The models in these tests have at most a few thousand parameters, so intra-op threads cannot speed them
# up, and on a machine whose cores are busy they slow every small tensor operation down by two orders of
# magnitude (measured: 3.9 s against 0.017 s for ten training steps on two problems).
torch.set_num_threads(1)


def load_script(script_name: str):
    """Import ``scripts/<script_name>.py`` as a module; the scripts directory is not a package."""
    script_path = REPOSITORY_ROOT / "scripts" / f"{script_name}.py"
    specification = importlib.util.spec_from_file_location(script_name, script_path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


_seed_optimizer_builder = load_script("build_seed_optimizers")
# Known when the tests are collected, so a seed whose source fails to build is a failing test, not a missing one.
SEED_OPTIMIZER_NAMES = _seed_optimizer_builder.seed_optimizer_names()


@pytest.fixture(scope="session")
def seed_optimizer_directory(tmp_path_factory) -> Path:
    """Directory with the TorchScript file of every seed optimizer, built once per test session.

    The files in computation_graphs/optimizers are generated and not under version control; the tests must
    neither need them nor write them.
    """
    output_directory = tmp_path_factory.mktemp("seed_optimizers")
    built_names, failure_messages = _seed_optimizer_builder.build_seed_optimizers(output_directory)
    assert not failure_messages, failure_messages
    assert built_names == SEED_OPTIMIZER_NAMES
    return output_directory


@pytest.fixture(autouse=True)
def isolated_test_run(tmp_path, monkeypatch):
    """Run every test in an empty working directory and from the same state of the random number generators.

    Code under test writes debug files relative to the working directory; they must not land in the
    repository. The seed is fixed so that a failure can be repeated; LTL_TEST_RANDOM_SEED selects another one.
    """
    monkeypatch.chdir(tmp_path)
    random_seed = int(os.environ.get("LTL_TEST_RANDOM_SEED", "0"))
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
