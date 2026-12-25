"""Shared fixtures: an importable repository root, seed optimizers built per session, isolated test runs and one
small run of evolve_update_rules.py."""

from __future__ import annotations

import importlib.util
import logging
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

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


# --------------------------------------------------------------------------------------------------
# One small run of evolve_update_rules.py, shared by the tests of the run and of the summary script
# --------------------------------------------------------------------------------------------------
# The smallest run that reaches every stage: both search modes, selection problems, a long horizon that
# differs from the training horizon and retuning problems for both default held-out families. Task seed and
# search seed are 3; the random search and each evolution may run 24 rules.
SMALL_UPDATE_RULE_RUN_ARGUMENTS = [
    "--population-size",
    "12",
    "--generations",
    "2",
    "--steps",
    "5",
    "--long-horizon-steps",
    "8",
    "--meta-training-problems",
    "1",
    "--selection-problems",
    "1",
    "--held-out-problems",
    "2",
    "--retuning-problems",
    "1",
    "--selection-candidates",
    "4",
    "--random-seed",
    "3",
    "--workers",
    "1",
]


@dataclass
class ScoringEvent:
    """One call of RuleEvaluator.score_many during the small run."""

    steps: int
    problem_digests: Tuple[str, ...]
    genome_count: int
    run_files_present: Tuple[str, ...]


@dataclass
class SmallUpdateRuleRun:
    output_directory: Path
    arguments: List[str]
    summary: Dict
    # (families, problems per family, seed) of every make_problem_suite call, in order
    problem_suite_calls: List[Tuple[List[str], int, int]]
    # the problems of each call, in the same order
    problem_suite_results: List[list]
    scoring_events: List[ScoringEvent]
    # what the run changed of the process state: handlers of the root logger, torch threads, random states
    root_logger_handlers_added: List
    torch_threads_before_and_after: Tuple[int, int]
    random_states_unchanged: bool


@pytest.fixture(scope="session")
def small_update_rule_run(tmp_path_factory) -> SmallUpdateRuleRun:
    """Run ``evolve_update_rules.main`` once with ``SMALL_UPDATE_RULE_RUN_ARGUMENTS`` (about 6 s).

    The run's calls of ``make_problem_suite`` and of ``RuleEvaluator.score_many`` are recorded: for every batch
    of rules scored, the steps, the digests of the problems and which files of the run existed at that moment.
    """
    import evolve_update_rules
    from update_rule_evaluation import RuleEvaluator

    output_directory = tmp_path_factory.mktemp("small_update_rule_run")
    problem_suite_calls: List[Tuple[List[str], int, int]] = []
    problem_suite_results: List[list] = []
    scoring_events: List[ScoringEvent] = []
    digest_by_problem_id: Dict[int, str] = {}
    original_make_problem_suite = evolve_update_rules.make_problem_suite

    def recording_make_problem_suite(families, problems_per_family, random_seed):
        problems = original_make_problem_suite(families, problems_per_family, random_seed)
        problem_suite_calls.append((list(families), problems_per_family, random_seed))
        problem_suite_results.append(problems)
        return problems

    def digest_of(problem) -> str:
        if id(problem) not in digest_by_problem_id:
            digest_by_problem_id[id(problem)] = evolve_update_rules.problem_digest(problem)
        return digest_by_problem_id[id(problem)]

    class RecordingRuleEvaluator(RuleEvaluator):
        def score_many(self, genomes):
            scoring_events.append(
                ScoringEvent(
                    steps=self.steps,
                    problem_digests=tuple(digest_of(problem) for problem in self.problems),
                    genome_count=len(genomes),
                    run_files_present=tuple(
                        name for name in evolve_update_rules.RUN_FILE_NAMES if (output_directory / name).exists()
                    ),
                )
            )
            return super().score_many(genomes)

    arguments = SMALL_UPDATE_RULE_RUN_ARGUMENTS + ["--output-dir", str(output_directory)]
    handlers_before = list(logging.getLogger().handlers)
    threads_before = torch.get_num_threads()
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    states_before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(evolve_update_rules, "make_problem_suite", recording_make_problem_suite)
        patch.setattr(evolve_update_rules, "RuleEvaluator", RecordingRuleEvaluator)
        summary = evolve_update_rules.main(arguments)
    states_after = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    random_states_unchanged = (
        states_before[0] == states_after[0]
        and all(np.array_equal(before, after) for before, after in zip(states_before[1][1:], states_after[1][1:]))
        and states_before[1][0] == states_after[1][0]
        and torch.equal(states_before[2], states_after[2])
    )
    return SmallUpdateRuleRun(
        output_directory=output_directory,
        arguments=arguments,
        summary=summary,
        problem_suite_calls=problem_suite_calls,
        problem_suite_results=problem_suite_results,
        scoring_events=scoring_events,
        root_logger_handlers_added=[
            handler for handler in logging.getLogger().handlers if handler not in handlers_before
        ],
        torch_threads_before_and_after=(threads_before, torch.get_num_threads()),
        random_states_unchanged=random_states_unchanged,
    )
