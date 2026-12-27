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

The encoder is ``--message-passing asynchronous`` by default; ``--message-passing attention`` selects the
encoder that GraphEncoder builds by default.

``--random-seed`` sets the problems and the rules, ``--training-seed`` (default: the random seed) the VAE's
initial weights, batch order and noise, and the draws after training: the noise of the proposals and the
one-mutation children of the mutation baseline, which thus changes with the training seed. The decoder starts
from the same weights whatever the encoder. Runs that share the random seed train on the same rules and can be
compared rule by rule (the ``..._by_rule`` lists of the summary).

By default a random fifth of the rules is held out. ``--split-by-graph`` draws the held-out fifth from the
rules whose VAE graph (node types and edges) and structure form no other rule has, so that no held-out rule has
a twin among the training rules. Two options add training items without a fitness target, which train the
encoder and the decoder but not the fitness head: ``--unscored-training-rules N`` adds N mutants of the tuned
seeds whose graphs and structure forms no scored rule has and whose graphs differ from each other (see
make_unscored_training_rules), ``--unscored-copies-per-training-rule K`` adds K copies of the graph of each
training rule. The summaries of training, reconstruction and prediction stay on the scored rules in either case.
``--stop-before-training`` ends the run once the rules, the split and the unscored training rules are recorded.

Before any work the script writes run_start.json to the output directory: the arguments, the start time, the
git commit and a SHA-256 of ``git diff HEAD`` (tracked files only; see git_state). After each stage it writes
partial_summary.json or partial_memorization.json. Every summary repeats the start time and the git state,
so that the files of an earlier run into the same directory can be told apart.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import logging
import math
import os
import random
import subprocess
import sys
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from typing import Collection, Dict, List, Optional, Sequence, Tuple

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
    MESSAGE_PASSING_SCHEMES,
    PIN_ROLE_ORDER,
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
from update_rule_problems import FAMILY_SEED_OFFSETS, PROBLEM_FAMILIES  # noqa: E402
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
# Uses of --training-seed, each with a seed of its own derived from it (see derived_seed): the decoder's
# initial weights, and the batch order and noise of the training.
DECODER_SEED_PURPOSE = 1
TRAINING_SEED_PURPOSE = 2
LARGEST_SEED = 2**32 - 1  # numpy's generator takes seeds from 0 to this
# make_unscored_training_rules seeds the random module with this plus --random-seed, so that the unscored
# training rules depend on the rule set alone.
EXTRA_RULE_SEED_BASE = 4_000_000
# The genome key of the unscored training rule made at attempt a (counted from 0) is UNSCORED_RULE_FIRST_KEY + a,
# apart from the keys of the scored rules (0 to 9 for the tuned seeds, 10 000 and up for their mutants).
UNSCORED_RULE_FIRST_KEY = 700_000
# (right decisions, decisions) of the teacher-forced counts of GraphDecoder.forward that decide the nodes and
# edges of a decoded graph: the stop, node-type and edge decisions.
STRUCTURE_DECISION_COUNTS = (
    ("stop_correct", "node_tokens"),
    ("node_type_correct", "node_type_tokens"),
    ("edge_correct", "edge_tokens"),
)


def seed_every_generator(seed: int) -> None:
    """Seed the generators of random, numpy and torch with ``seed``."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def derived_seed(training_seed: int, purpose: int) -> int:
    """The seed of one use (``purpose``) of ``training_seed``."""
    return int(np.random.SeedSequence([training_seed, purpose]).generate_state(1)[0])


def largest_random_seed(task_families: Sequence[str]) -> int:
    """The largest --random-seed whose problem seeds numpy's generator takes (at most LARGEST_SEED).

    A problem suite adds META_TRAIN_SEED_BASE or SELECTION_SEED_BASE to the random seed, and each family its
    entry of FAMILY_SEED_OFFSETS.
    """
    largest_family_offset = max(FAMILY_SEED_OFFSETS[family] for family in task_families)
    return LARGEST_SEED - max(META_TRAIN_SEED_BASE, SELECTION_SEED_BASE) - largest_family_offset


def run_seeds(args) -> Dict[str, int]:
    """--random-seed (problems and rules), --training-seed and the seeds derived from it."""
    return {
        "random_seed": args.random_seed,
        "training_seed": args.training_seed,
        "decoder_seed": derived_seed(args.training_seed, DECODER_SEED_PURPOSE),
        "seed_of_the_training_run": derived_seed(args.training_seed, TRAINING_SEED_PURPOSE),
    }


# ``git diff HEAD`` with the options fixed that these git settings of the user would otherwise set (path
# prefixes, colour, external diff tools, text conversion, abbreviated object names, diff algorithm and heuristic,
# context lines, renames, file order, relative paths, quoting of file names, blank context lines), so that these
# settings do not change the SHA-256. Other settings can, a clean filter in the user's git attributes for one.
# diff.autoRefreshIndex=false keeps git diff from rewriting the index of the checkout. A changed binary file
# shows as one line with the full object names of its two versions, which identify its content; a binary patch
# (--binary) is not taken, as its bytes depend on core.compression.
GIT_DIFF_ARGUMENTS = tuple(
    (
        "-c diff.autoRefreshIndex=false -c diff.suppressBlankEmpty=false -c core.quotePath=true diff --no-ext-diff"
        " --no-textconv --no-color --src-prefix=a/ --dst-prefix=b/ --full-index --diff-algorithm=myers"
        " --no-renames --unified=3 --inter-hunk-context=0 --indent-heuristic --no-relative -O/dev/null HEAD"
    ).split()
)
# Environment variables that change the output of git diff whatever its options.
GIT_DIFF_ENVIRONMENT_VARIABLES = ("GIT_DIFF_OPTS", "GIT_EXTERNAL_DIFF")


def git_state(repository_directory: Optional[str] = None) -> Dict[str, Optional[str]]:
    """Commit of the repository and SHA-256 of ``git diff HEAD``; None where git cannot tell or the tree is clean.

    The diff holds the staged and unstaged changes of the tracked files; untracked files are not covered. It
    is taken with GIT_DIFF_ARGUMENTS, so that the git settings it lists do not change the hash. Both values are
    None unless ``repository_directory`` (default: the repository of this script) is the top level of a git
    checkout; an untracked copy inside another repository would otherwise record that repository's commit.
    """
    if repository_directory is None:
        repository_directory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    environment = {name: value for name, value in os.environ.items() if name not in GIT_DIFF_ENVIRONMENT_VARIABLES}

    def git_output(*arguments: str) -> Optional[bytes]:
        try:
            completed = subprocess.run(
                ["git", *arguments],
                cwd=repository_directory,
                env=environment,
                capture_output=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return completed.stdout if completed.returncode == 0 else None

    top_level = git_output("rev-parse", "--show-toplevel")
    if top_level is None or os.path.realpath(os.fsdecode(top_level.strip())) != os.path.realpath(repository_directory):
        return {"git_commit": None, "git_diff_sha256": None}
    commit = git_output("rev-parse", "HEAD")
    difference = git_output(*GIT_DIFF_ARGUMENTS)
    return {
        "git_commit": commit.decode().strip() if commit else None,
        "git_diff_sha256": hashlib.sha256(difference).hexdigest() if difference else None,
    }


def write_json(path: str, content: Dict) -> None:
    """Write ``content`` to ``path`` as JSON through a temporary file that then replaces ``path``, so that a
    write that is interrupted leaves the file as it was."""
    temporary_path = path + ".tmp"
    try:
        with open(temporary_path, "w") as json_file:
            json.dump(content, json_file, indent=2, default=str)
            json_file.flush()
            os.fsync(json_file.fileno())
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def write_partial_summary(args, summary_file_name: str, summary: Dict) -> None:
    """Write what a run has measured so far, next to where its summary will be."""
    write_json(os.path.join(args.output_dir, "partial_" + summary_file_name), summary)


def run_start_record() -> Dict[str, Optional[str]]:
    """The start time of a run (UTC) and the git state of its code (see git_state)."""
    return {"start_time": datetime.now(timezone.utc).isoformat(), **git_state()}


@torch.no_grad()
def register_the_value_literals_of_training(model, graphs: Sequence) -> None:
    """Register, as value literals of the attribute vocabulary, every string that training can meet.

    The trainer's reconstruction loss reads string values through the attribute encoder: those of the
    training graphs and the pin roles that the decoder writes into decoded graphs. The vocabulary registers a
    string on first use and draws its embedding row from torch's generator, so during training these draws
    would come when a model first predicts a node type right, and two models would then see different batch
    orders and noise after the same seed. Registered here, before training is seeded, they draw nothing then.
    """
    strings = set(PIN_ROLE_ORDER)
    for graph in graphs:
        for attributes in graph.node_attributes:
            strings.update(value for value in (attributes or {}).values() if isinstance(value, str))
    for string in sorted(strings):
        model.attr_encoder.get_value_tensor(string)


def encoder_description(model, args) -> Dict:
    return {"message_passing": model.graph_encoder.message_passing, "hidden_dimension": args.encoder_hidden_dimension}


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


VaeGraph = Tuple[Tuple[int, ...], Tuple[Tuple[int, int], ...]]


def vae_graph_of_data(graph) -> VaeGraph:
    """The node types and the (sorted) edges of a graph in the VAE's format: what the decoder's structure
    decisions decide. Attributes (constants) are not part of it."""
    edges = sorted((int(source), int(target)) for source, target in graph.edge_index.t().tolist())
    return tuple(int(node_type) for node_type in graph.node_types.tolist()), tuple(edges)


def vae_graph(genome) -> VaeGraph:
    """The VAE graph of a genome (vae_graph_of_data of genome_to_graph_data)."""
    return vae_graph_of_data(genome_to_graph_data(genome))


def vae_graph_sha256(graph: VaeGraph) -> str:
    """SHA-256 of the node types and edges of a VAE graph, written as JSON."""
    node_types, edges = graph
    text = json.dumps({"node_types": list(node_types), "edges": [list(edge) for edge in edges]}, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def node_tokens(graph: VaeGraph) -> List[Tuple[int, Tuple[int, ...]]]:
    """One token per node of a VAE graph, in its node order: the node type and the sorted indices of the nodes
    with an edge into it."""
    node_types, edges = graph
    sources: Dict[int, List[int]] = {}
    for source, target in edges:
        sources.setdefault(target, []).append(source)
    return [(node_type, tuple(sorted(sources.get(index, ())))) for index, node_type in enumerate(node_types)]


def token_edit_distance(first: Sequence, second: Sequence) -> int:
    """Levenshtein distance between two sequences of node tokens: the fewest insertions, deletions and
    replacements of whole tokens that turn one into the other."""
    previous_row = list(range(len(second) + 1))
    for first_index, first_token in enumerate(first, start=1):
        row = [first_index]
        for second_index, second_token in enumerate(second, start=1):
            row.append(
                min(
                    previous_row[second_index] + 1,
                    row[second_index - 1] + 1,
                    previous_row[second_index - 1] + (first_token != second_token),
                )
            )
        previous_row = row
    return previous_row[-1]


def rules_eligible_for_a_held_out_graph(rules: Sequence) -> List[int]:
    """Indices of the rules whose VAE graph and structure form no other rule of ``rules`` has."""
    graphs = [vae_graph(genome) for genome in rules]
    forms = [structure_form(genome) for genome in rules]
    graph_counts, form_counts = Counter(graphs), Counter(forms)
    return [index for index in range(len(rules)) if graph_counts[graphs[index]] == 1 and form_counts[forms[index]] == 1]


def split_rule_indices(rules: Sequence, by_graph: bool) -> Tuple[List[int], List[int]]:
    """The indices of the held-out rules and of the training rules, drawn with the random module.

    A fifth of the rules is held out. By default the rules are shuffled and the first fifth is held out; the
    others train, in the shuffled order. With ``by_graph`` the rules of rules_eligible_for_a_held_out_graph
    are shuffled and the first fifth of all rules is taken from them, so that no held-out rule shares its VAE
    graph or its structure form with a training rule; the others train, in the order of ``rules``. ValueError
    when fewer rules than that are eligible.
    """
    test_size = max(1, len(rules) // 5)
    if not by_graph:
        order = list(range(len(rules)))
        random.shuffle(order)
        return order[:test_size], order[test_size:]
    eligible = rules_eligible_for_a_held_out_graph(rules)
    if len(eligible) < test_size:
        raise ValueError(
            f"--split-by-graph holds out {test_size} rules, but only {len(eligible)} of the {len(rules)} rules have"
            " a VAE graph and a structure form that no other rule has"
        )
    random.shuffle(eligible)
    held_out = eligible[:test_size]
    held_out_set = set(held_out)
    return held_out, [index for index in range(len(rules)) if index not in held_out_set]


def copy_of_the_genome_config(genome_config):
    """A deep copy of ``genome_config`` whose node counter goes on from where the config's counter stands.

    Mutating genomes with the copy leaves the config's counter (``node_indexer``, which build_seed_genomes sets
    and every new node advances) where it was. The counter is copied by hand, as copying an itertools.count is
    deprecated."""
    node_indexer = genome_config.node_indexer
    genome_config.node_indexer = None
    try:
        copied_config = copy.deepcopy(genome_config)
    finally:
        genome_config.node_indexer = node_indexer
    if node_indexer is not None:
        next_node_key = next(node_indexer)
        genome_config.node_indexer = itertools.count(next_node_key)
        copied_config.node_indexer = itertools.count(next_node_key)
    return copied_config


def make_unscored_training_rules(
    config, tuned_seeds: Dict, rules: Sequence, count: int, max_mutations: int, random_seed: int
) -> Tuple[List, int]:
    """``count`` mutants of the tuned seeds whose graphs are new to the VAE, to train it without a fitness target.

    They are made as build_rules makes rules: each attempt copies a random tuned seed, gives it the key
    UNSCORED_RULE_FIRST_KEY plus the number of earlier attempts and mutates it 1 to ``max_mutations`` times. A
    mutant is kept when its VAE graph differs from the graphs of all ``rules`` and of the mutants kept before it
    and its structure form from those of all ``rules``. The random module is seeded with EXTRA_RULE_SEED_BASE +
    ``random_seed`` and the mutations use copy_of_the_genome_config; the module's state and the config's node
    counter are restored afterwards, so the mutants depend only on the arguments, and the draws after them are
    those of a run without them. Returns the mutants and the attempts made; ValueError when 20 * ``count``
    attempts keep fewer than ``count``.
    """
    if count <= 0:
        return [], 0
    largest_attempts = 20 * count
    rule_keys = {genome.key for genome in rules}
    if any(UNSCORED_RULE_FIRST_KEY <= key < UNSCORED_RULE_FIRST_KEY + largest_attempts for key in rule_keys):
        raise ValueError("a scored rule has a key of the range of the unscored training rules")
    rule_graphs = {vae_graph(genome) for genome in rules}
    rule_forms = {structure_form(genome) for genome in rules}
    genome_config = copy_of_the_genome_config(config.genome_config)
    seed_list = list(tuned_seeds.values())
    mutants: List = []
    mutant_graphs = set()
    attempts = 0
    random_state = random.getstate()
    random.seed(EXTRA_RULE_SEED_BASE + random_seed)
    try:
        while len(mutants) < count and attempts < largest_attempts:
            child = copy.deepcopy(random.choice(seed_list))
            child.key = UNSCORED_RULE_FIRST_KEY + attempts
            attempts += 1
            for _ in range(random.randint(1, max_mutations)):
                child.mutate(genome_config)
            graph = vae_graph(child)
            if graph in rule_graphs or graph in mutant_graphs or structure_form(child) in rule_forms:
                continue
            mutants.append(child)
            mutant_graphs.add(graph)
    finally:
        random.setstate(random_state)
    if len(mutants) < count:
        raise ValueError(
            f"{attempts} attempts gave {len(mutants)} of the {count} unscored training rules: too few mutants of"
            " the tuned seeds have a graph and a structure form that no scored rule has"
        )
    return mutants, attempts


def rule_set_record(
    rules: Sequence,
    tuned_seeds: Dict,
    train_rules: Sequence,
    test_rules: Sequence,
    unscored_rules: Sequence,
    unscored_attempts: int,
    by_graph: bool,
    unscored_copies_per_training_rule: int = 0,
) -> Dict:
    """What the summary records about the split and the unscored training rules, besides the counts of rules.

    A held-out rule has a training graph twin when a training rule has its VAE graph. The edit distances are
    token_edit_distance between the node tokens (node_tokens) of each held-out rule and those of the nearest
    training rule, and of the nearest unscored training graph: a copy of a training rule's graph (with
    ``unscored_copies_per_training_rule`` above 0) or the graph of an unscored training rule; None without
    unscored training graphs.
    """
    train_graphs = [vae_graph(genome) for genome in train_rules]
    test_graphs = [vae_graph(genome) for genome in test_rules]
    unscored_graphs = [vae_graph(genome) for genome in unscored_rules]
    copied_graphs = train_graphs if unscored_copies_per_training_rule > 0 else []
    train_graph_set = set(train_graphs)
    twin_by_rule = [graph in train_graph_set for graph in test_graphs]

    def nearest_distances(graphs: Sequence[VaeGraph]) -> List[Optional[int]]:
        token_lists = [node_tokens(graph) for graph in dict.fromkeys(graphs)]
        return [
            min((token_edit_distance(node_tokens(graph), tokens) for tokens in token_lists), default=None)
            for graph in test_graphs
        ]

    return {
        "split": "by_graph" if by_graph else "random",
        "rules_eligible_for_the_split_by_graph": len(rules_eligible_for_a_held_out_graph(rules)),
        "test_rule_keys": [genome.key for genome in test_rules],
        "test_rule_graph_sha256": [vae_graph_sha256(graph) for graph in test_graphs],
        "test_rules_with_a_training_graph_twin": sum(twin_by_rule),
        "test_rule_has_a_training_graph_twin": twin_by_rule,
        "test_rule_distance_to_the_nearest_scored_training_graph": nearest_distances(train_graphs),
        "test_rule_distance_to_the_nearest_unscored_training_graph": nearest_distances(copied_graphs + unscored_graphs),
        "train_rule_keys": [genome.key for genome in train_rules],
        "train_rule_graph_sha256": [vae_graph_sha256(graph) for graph in train_graphs],
        "tuned_seed_keys": [genome.key for genome in tuned_seeds.values()],
        "tuned_seed_graph_sha256": [vae_graph_sha256(vae_graph(genome)) for genome in tuned_seeds.values()],
        "unscored_training_rules": len(unscored_rules),
        "unscored_training_rule_attempts": unscored_attempts,
        "unscored_training_rule_keys": [genome.key for genome in unscored_rules],
        "unscored_training_rule_graph_sha256": [vae_graph_sha256(graph) for graph in unscored_graphs],
    }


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
    message_passing: str = "asynchronous",
    encoder_hidden_dimension: int = 32,
    decoder_seed: Optional[int] = None,
):
    """Build the VAE; apart from the options, with the layer sizes of the pipeline at tag legacy-torchscript-pipeline.

    With ``decoder_seed``, torch's generator is seeded with it right before the decoder is built, so that
    VAEs with different encoders start from the same decoder.
    """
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
    graph_encoder = GraphEncoder(
        node_type_count,
        attribute_encoder,
        latent_dim=latent_dimension,
        hidden_dims=[encoder_hidden_dimension, encoder_hidden_dimension],
        message_passing=message_passing,
    )
    if decoder_seed is not None:
        torch.manual_seed(decoder_seed)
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


def geometric_learning_rate_decay(first_learning_rate: float, last_fraction: float, epochs: int):
    """Learning rate by epoch: from ``first_learning_rate`` down to ``last_fraction`` of it in the last epoch.

    With ``epochs`` 1 the single epoch runs at the first rate.
    """
    if not 0.0 < last_fraction <= 1.0:
        raise ValueError("the last learning rate must be a fraction of the first in (0, 1]")
    last_epoch_index = max(1, int(epochs) - 1)

    def learning_rate_of_epoch(epochs_trained_so_far: int) -> float:
        progress = min(1.0, max(0.0, epochs_trained_so_far / last_epoch_index))
        return first_learning_rate * last_fraction**progress

    return learning_rate_of_epoch


def training_items_record(trainer) -> Dict:
    """The trainer's items with a fitness target (``scored``) and without one (``unscored``), and the graphs of
    the last epoch of training: all of them and those whose fitness entered the fitness loss."""
    items = list(trainer.dataset) + list(trainer.invalid_dataset)
    unscored = sum(float(item.fitness_mask) == 0.0 for item in items)
    last_epoch = trainer.graph_count_history[-1] if trainer.graph_count_history else {}
    return {
        "scored": len(items) - unscored,
        "unscored": unscored,
        "graphs_of_the_last_epoch": last_epoch.get("graphs"),
        "graphs_in_the_fitness_loss_of_the_last_epoch": last_epoch.get("graphs_in_the_fitness_loss"),
    }


def train_vae(trainer, epochs: int, batch_size: int, kl_weight: float, prune: bool) -> int:
    """Train for ``epochs`` passes over the trainer's items and return the number of optimizer steps taken:
    ``epochs`` times the number of batches of ``batch_size`` that the items fill (the last may be smaller).

    Unless ``prune`` is set, no latent dimension is removed: the trainer prunes when the total loss has
    fallen by a tenth, which the fitness term brings about long before any graph is reconstructed.
    """
    active_dimensions = int(trainer.model.graph_latent_mask.sum().item())
    steps_before = trainer.optimizer_steps
    trainer.train(
        epochs=epochs,
        batch_size=batch_size,
        kl_weight=kl_weight,
        min_active_dims=5 if prune else active_dimensions,
        verbose=False,
    )
    return trainer.optimizer_steps - steps_before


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
    ``every_structure_decision_right_by_rule`` holds that outcome for each rule, in the order of ``rules``,
    whose genome keys ``rule_keys`` lists, so that two models can be compared rule by rule.
    ``structure_decisions_wrong_by_rule`` counts the wrong stop, node-type and edge decisions of each rule
    (decisions minus right decisions of STRUCTURE_DECISION_COUNTS) and ``structure_decisions_wrong`` adds them
    up. ``attribute_values_by_name`` splits the attribute values by attribute name (see attribute_value_summary).
    """
    latents = encode_rules(model, rules)
    total_counts: Dict[str, float] = {}
    value_counts_by_name: Dict[str, Dict[str, float]] = {}
    every_structure_decision_right_by_rule: List[bool] = []
    structure_decisions_wrong_by_rule: List[int] = []
    # The decoder reads its targets in training mode only, and no module of the model acts otherwise in training
    # mode (no dropout or normalization layer): test_the_model_holds_no_module_that_acts_otherwise_in_training_mode
    # in tests/test_evaluate_latent_guidance.py fails if one is added.
    model.decoder.train()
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
            for attribute_name, counts_of_name in counts.get("attr_values_by_name", {}).items():
                totals_of_name = value_counts_by_name.setdefault(attribute_name, {})
                for count_name, count in counts_of_name.items():
                    totals_of_name[count_name] = totals_of_name.get(count_name, 0) + count
            every_structure_decision_right_by_rule.append(
                counts.get("stop_correct", 0) == counts.get("node_tokens", -1)
                and counts.get("node_type_correct", 0) == counts.get("node_type_tokens", -1)
                and counts.get("edge_correct", 0) == counts.get("edge_tokens", -1)
            )
            structure_decisions_wrong_by_rule.append(
                sum(
                    int(counts.get(decision_key, 0)) - int(counts.get(right_key, 0))
                    for right_key, decision_key in STRUCTURE_DECISION_COUNTS
                )
            )
    finally:
        model.decoder.eval()
    summary: Dict = {
        "rules": len(rules),
        "rules_with_every_structure_decision_right": sum(every_structure_decision_right_by_rule),
        "structure_decisions_wrong": sum(structure_decisions_wrong_by_rule),
    }
    for name, rate in teacher_forced_decision_rates(total_counts).items():
        summary[name] = None if math.isnan(rate) else rate
    summary["rule_keys"] = [genome.key for genome in rules]
    summary["every_structure_decision_right_by_rule"] = every_structure_decision_right_by_rule
    summary["structure_decisions_wrong_by_rule"] = structure_decisions_wrong_by_rule
    summary["attribute_values_by_name"] = attribute_value_summary(
        value_counts_by_name, model.decoder.attr_value_tolerance
    )
    return summary


def attribute_value_summary(value_counts_by_name: Dict[str, Dict[str, float]], tolerance: float) -> Dict:
    """For each attribute name: the teacher-forced values scored, the share of them within ``tolerance`` of
    their targets, their mean absolute error, and the target values not scored because the decoded node type
    differed from the target type (the decoder then decodes no attribute of that node)."""
    summary = {}
    for attribute_name in sorted(value_counts_by_name):
        counts = value_counts_by_name[attribute_name]
        values_scored = int(counts.get("scored", 0))
        summary[attribute_name] = {
            "values_scored": values_scored,
            "share_within_tolerance": counts.get("close", 0) / values_scored if values_scored else None,
            "mean_absolute_error": counts.get("abs_error", 0.0) / values_scored if values_scored else None,
            "values_not_scored_for_type_mismatch": int(counts.get("not_scored_for_type_mismatch", 0)),
            "tolerance": tolerance,
        }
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
    training_graphs: Optional[Collection[VaeGraph]] = None,
) -> Dict:
    """Compare rules with what was decoded from their own latent means.

    ``same_structure_by_rule`` tells for each rule, in the order of ``originals`` (genome keys in
    ``rule_keys``), whether it was decoded with the same structure form; an unreadable graph counts as not.
    Structure forms leave out constants and cannot tell a computing node that feeds two live nodes from two
    copies of it (see ``structure_form``). So a decoded rule can have the structure form of its original and
    another VAE graph: a state output without input can be the constant zero in one rule and a node in the
    other, and a copied node adds nodes. ``same_graph_by_rule`` tells whether the decoded rule has the VAE graph
    of its original (vae_graph: node types and edges). It reads the graph of the decoded genome, so when two
    sources of a node compute the same expression, the decoded constants or keys can place them in the other
    order and give another graph (see the module docstring of update_rule_vae_bridge). ``same_graph`` and
    ``same_graph_without_repairs`` count those rules, the second only those that needed no repair. With
    ``training_graphs``, ``decoded_as_a_training_graph`` counts the rules decoded as one of these VAE graphs
    (``..._by_rule`` for each rule).
    """
    original_scores = evaluator.score_many(list(originals))
    decoded_scores = _score_readable(decoded, evaluator)
    readable = same_structure = same_structure_without_repairs = same_constants = 0
    same_graph = same_graph_without_repairs = 0
    decoded_valid = original_valid = 0
    value_differences = []
    same_structure_by_rule = []
    same_graph_by_rule = []
    decoded_as_a_training_graph_by_rule = []
    for original, genome, repairs, original_score, decoded_score in zip(
        originals, decoded, repair_counts, original_scores, decoded_scores
    ):
        original_valid += int(original_score.valid)
        if genome is None:
            same_structure_by_rule.append(False)
            same_graph_by_rule.append(False)
            decoded_as_a_training_graph_by_rule.append(False)
            continue
        readable += 1
        has_same_structure = structure_form(genome) == structure_form(original)
        same_structure_by_rule.append(has_same_structure)
        same_structure += int(has_same_structure)
        same_structure_without_repairs += int(has_same_structure and repairs == 0)
        decoded_graph = vae_graph(genome)
        has_same_graph = decoded_graph == vae_graph(original)
        same_graph_by_rule.append(has_same_graph)
        same_graph += int(has_same_graph)
        same_graph_without_repairs += int(has_same_graph and repairs == 0)
        decoded_as_a_training_graph_by_rule.append(training_graphs is not None and decoded_graph in training_graphs)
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
    summary = {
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
        "rule_keys": [genome.key for genome in originals],
        "same_structure_by_rule": same_structure_by_rule,
        "same_graph": same_graph,
        "same_graph_without_repairs": same_graph_without_repairs,
        "same_graph_by_rule": same_graph_by_rule,
    }
    if training_graphs is not None:
        summary["decoded_as_a_training_graph"] = sum(decoded_as_a_training_graph_by_rule)
        summary["decoded_as_a_training_graph_by_rule"] = decoded_as_a_training_graph_by_rule
    return summary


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


MEMORIZATION_FILE_NAME = "memorization.json"
SUMMARY_FILE_NAME = "summary.json"
RUN_START_FILE_NAME = "run_start.json"


def run_memorization_check(args, config, run_start: Dict) -> Dict:
    """Train on the first ``args.memorize`` seed rules alone and report whether decoding returns them.

    ``run_start`` (see run_start_record) is repeated in the summary.
    """
    seed_genomes = build_seed_genomes(config.genome_config)
    names = list(SEED_RULES)[: args.memorize]
    rules = [seed_genomes[name] for name in names]
    problems = make_problem_suite(args.task_families, args.meta_train_tasks, META_TRAIN_SEED_BASE + args.random_seed)
    seeds = run_seeds(args)
    with RuleEvaluator(problems, args.steps, args.workers) as evaluator:
        standardization = tune_seeds(config.genome_config, evaluator, args.selection_objective).standardization
        scores = evaluator.score_many(rules)
        seed_every_generator(args.training_seed)
        model, trainer = build_vae(
            args.latent_dimension,
            args.learning_rate,
            args.gdn_layers,
            args.edge_decoder,
            args.feed_node_types,
            args.message_passing,
            args.encoder_hidden_dimension,
            decoder_seed=seeds["decoder_seed"],
        )
        trainer.learning_rate_schedule = geometric_learning_rate_decay(
            args.learning_rate, args.last_learning_rate_fraction, args.epochs
        )
        training_graphs = [genome_to_graph_data(genome) for genome in rules]
        trainer.add_data(
            training_graphs,
            [fitness_dictionary(genome, score, standardization) for genome, score in zip(rules, scores)],
            invalid_flags=[not score.valid for score in scores],
        )
        register_the_value_literals_of_training(model, training_graphs)
        history, epochs_done, optimizer_steps = [], 0, 0
        summary: Dict = {
            "arguments": vars(args),
            "run_start": run_start,
            "seeds": seeds,
            "encoder": encoder_description(model, args),
            "rules": names,
            "history": history,
        }
        seed_every_generator(seeds["seed_of_the_training_run"])
        training_start = time.perf_counter()
        while epochs_done < args.epochs:
            epochs_now = min(args.check_every, args.epochs - epochs_done)
            optimizer_steps += train_vae(
                trainer, epochs_now, args.batch_size, args.kl_weight, args.prune_latent_dimensions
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
            write_partial_summary(args, MEMORIZATION_FILE_NAME, summary)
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
    summary.update(
        {
            "optimizer_steps": optimizer_steps,
            "seconds_training_the_vae": time.perf_counter() - training_start,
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
    )
    return summary


def run_evaluation(args, config, run_start: Dict) -> Dict:
    """Score rules, train the VAE on 80% of them and measure training, reconstruction, prediction and proposals.

    ``run_start`` (see run_start_record) is repeated in the summary.
    """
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

        test_indices, train_indices = split_rule_indices(rules, args.split_by_graph)
        test_size = len(test_indices)
        train_rules = [rules[index] for index in train_indices]
        test_rules = [rules[index] for index in test_indices]
        train_scores = [scores[index] for index in train_indices]
        test_scores = [scores[index] for index in test_indices]
        train_values = [values[index] for index in train_indices]
        test_values = [values[index] for index in test_indices]
        unscored_rules, unscored_attempts = make_unscored_training_rules(
            config,
            seed_tuning.tuned_seeds,
            rules,
            args.unscored_training_rules,
            args.max_mutations,
            args.random_seed,
        )
        seeds = run_seeds(args)
        summary: Dict = {
            "arguments": vars(args),
            "run_start": run_start,
            "seeds": seeds,
            "rules": {
                "total": len(rules),
                "valid": valid_count,
                "train": len(train_rules),
                "test": len(test_rules),
                **rule_set_record(
                    rules,
                    seed_tuning.tuned_seeds,
                    train_rules,
                    test_rules,
                    unscored_rules,
                    unscored_attempts,
                    args.split_by_graph,
                    args.unscored_copies_per_training_rule,
                ),
            },
            "seconds": {"scoring_all_rules": scoring_seconds},
        }
        write_partial_summary(args, SUMMARY_FILE_NAME, summary)
        if args.stop_before_training:
            return summary

        seed_every_generator(args.training_seed)
        model, trainer = build_vae(
            args.latent_dimension,
            args.learning_rate,
            args.gdn_layers,
            args.edge_decoder,
            args.feed_node_types,
            args.message_passing,
            args.encoder_hidden_dimension,
            decoder_seed=seeds["decoder_seed"],
        )
        trainer.learning_rate_schedule = geometric_learning_rate_decay(
            args.learning_rate, args.last_learning_rate_fraction, args.epochs
        )
        training_graphs = [genome_to_graph_data(genome) for genome in train_rules]
        trainer.add_data(
            training_graphs,
            [fitness_dictionary(genome, score, standardization) for genome, score in zip(train_rules, train_scores)],
            invalid_flags=[not score.valid for score in train_scores],
        )
        # graphs without a fitness target: copies of the training graphs, then the unscored training rules
        unscored_graphs = [
            graph for graph in training_graphs for _ in range(args.unscored_copies_per_training_rule)
        ] + [genome_to_graph_data(genome) for genome in unscored_rules]
        trainer.add_unscored_graphs(unscored_graphs)
        register_the_value_literals_of_training(model, training_graphs + unscored_graphs)
        seed_every_generator(seeds["seed_of_the_training_run"])
        training_start = time.perf_counter()
        optimizer_steps = train_vae(trainer, args.epochs, args.batch_size, args.kl_weight, args.prune_latent_dimensions)
        training_seconds = time.perf_counter() - training_start
        final_loss_terms = [float(value) for value in trainer.loss_history[-1]] if trainer.loss_history else []
        logger.info(
            "trained the VAE for %d epochs (%d optimizer steps) in %.0f s; last loss terms %s",
            args.epochs,
            optimizer_steps,
            training_seconds,
            final_loss_terms,
        )
        summary["encoder"] = encoder_description(model, args)
        summary["optimizer_steps"] = optimizer_steps
        summary["seconds"]["training_the_vae"] = training_seconds
        summary["active_latent_dimensions"] = int(model.graph_latent_mask.sum().item())
        summary["final_loss_terms"] = final_loss_terms
        summary["final_loss_parts"] = trainer.loss_part_history[-1] if trainer.loss_part_history else {}
        summary["training_items"] = training_items_record(trainer)
        write_partial_summary(args, SUMMARY_FILE_NAME, summary)

        # 1. Training
        reconstruction_train_rules = train_rules[:LARGEST_RECONSTRUCTION_SAMPLE]
        teacher_forced = {
            "train": teacher_forced_summary(model, reconstruction_train_rules),
            "test": teacher_forced_summary(model, test_rules),
        }
        logger.info("teacher-forced decisions: %s", teacher_forced)
        summary["teacher_forced_decisions"] = teacher_forced
        write_partial_summary(args, SUMMARY_FILE_NAME, summary)

        # 2. Reconstruction
        train_latents = encode_rules(model, train_rules)
        test_latents = encode_rules(model, test_rules)
        largest_decoded_graph = args.max_decoded_nodes or node_budget(train_rules)
        # the VAE graphs that the VAE trained on, with a fitness target or without
        all_training_graphs = {vae_graph_of_data(graph) for graph in training_graphs + unscored_graphs}
        reconstruction = {}
        for split_name, split_rules, split_latents in (
            ("train", reconstruction_train_rules, train_latents[:LARGEST_RECONSTRUCTION_SAMPLE]),
            ("test", test_rules, test_latents),
        ):
            decoded, repair_counts = decode_latents(
                model, split_latents, config.genome_config, first_genome_key=500_000, max_nodes=largest_decoded_graph
            )
            reconstruction[split_name] = reconstruction_summary(
                split_rules,
                decoded,
                repair_counts,
                evaluator,
                objective,
                standardization,
                training_graphs=all_training_graphs if split_name == "test" else None,
            )
        logger.info("reconstruction: %s", reconstruction)
        summary["reconstruction"] = reconstruction
        summary["latent_separation_of_training_rules"] = {
            name: value
            for name, value in latent_separation(
                train_latents, [f"training rule {rule_index}" for rule_index in range(len(train_rules))]
            ).items()
            if name != "nearest_rule"
        }
        write_partial_summary(args, SUMMARY_FILE_NAME, summary)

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
        summary["prediction"] = prediction
        write_partial_summary(args, SUMMARY_FILE_NAME, summary)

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

    summary["proposal"] = proposal
    return summary


def main(argv: Optional[Sequence[str]] = None) -> Dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", default="neat-config-update-rules")
    parser.add_argument("--rules", type=int, default=120, help="Scored rules; a fifth of them is held out.")
    parser.add_argument(
        "--split-by-graph",
        action="store_true",
        help="Hold out only rules whose VAE graph and structure form no other rule has (see split_rule_indices).",
    )
    parser.add_argument(
        "--unscored-training-rules",
        type=int,
        default=0,
        metavar="N",
        help="Train the VAE also on N mutants of the tuned seeds, without a fitness target, whose graphs and"
        " structure forms no scored rule has and whose graphs differ from each other (see"
        " make_unscored_training_rules).",
    )
    parser.add_argument(
        "--unscored-copies-per-training-rule",
        type=int,
        default=0,
        metavar="K",
        help="Train the VAE also on K copies of the graph of each training rule, without a fitness target.",
    )
    parser.add_argument(
        "--stop-before-training",
        action="store_true",
        help="Stop once the rules, the split and the unscored training rules are recorded, before the VAE is built.",
    )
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
    parser.add_argument(
        "--message-passing",
        choices=MESSAGE_PASSING_SCHEMES,
        default="asynchronous",
        help='How the encoder reads a graph (see GraphEncoder, whose default is "attention").',
    )
    parser.add_argument("--encoder-hidden-dimension", type=int, default=32, help="Units of the encoder's layers.")
    parser.add_argument(
        "--last-learning-rate-fraction",
        type=float,
        default=1.0,
        help="The learning rate falls geometrically over the epochs to this fraction of --learning-rate.",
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
    parser.add_argument("--random-seed", type=int, default=0, help="Seed of the problems and the rules.")
    parser.add_argument(
        "--training-seed",
        type=int,
        default=None,
        help="Seed of the VAE's initial weights, of its training (batch order and noise) and of the draws after"
        " it (the noise of the proposals and the one-mutation children of the baseline); default: --random-seed."
        " Runs with the same --random-seed and different training seeds train on the same rules.",
    )
    parser.add_argument("--output-dir", default="artifacts/latent_guidance")
    args = parser.parse_args(argv)
    if not 0 <= args.memorize <= len(SEED_RULES):
        parser.error(f"--memorize takes a number of seed rules between 0 and {len(SEED_RULES)}")
    if args.batch_size < 1 or args.epochs < 1 or args.check_every < 1:
        parser.error("--batch-size, --epochs and --check-every must be at least 1")
    if not (math.isfinite(args.learning_rate) and args.learning_rate > 0.0):
        parser.error("--learning-rate must be a finite number larger than 0")
    if not 0.0 < args.last_learning_rate_fraction <= 1.0:
        parser.error("--last-learning-rate-fraction must be larger than 0 and at most 1")
    if args.encoder_hidden_dimension < 1:
        parser.error("--encoder-hidden-dimension must be at least 1")
    if args.unscored_training_rules < 0 or args.unscored_copies_per_training_rule < 0:
        parser.error("--unscored-training-rules and --unscored-copies-per-training-rule must be at least 0")
    if args.memorize and (
        args.split_by_graph
        or args.unscored_training_rules
        or args.unscored_copies_per_training_rule
        or args.stop_before_training
    ):
        parser.error(
            "--memorize trains on seed rules alone and takes none of --split-by-graph, --unscored-training-rules,"
            " --unscored-copies-per-training-rule and --stop-before-training"
        )
    if args.training_seed is None:
        args.training_seed = args.random_seed
    random_seed_limit = largest_random_seed(args.task_families)
    if not 0 <= args.random_seed <= random_seed_limit:
        parser.error(
            f"--random-seed must be between 0 and {random_seed_limit} with these --task-families, so that the"
            f" seeds of their problems stay at most {LARGEST_SEED}"
        )
    if not 0 <= args.training_seed <= LARGEST_SEED:
        parser.error(f"--training-seed must be between 0 and {LARGEST_SEED}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    seed_every_generator(args.random_seed)
    os.makedirs(args.output_dir, exist_ok=True)
    run_start = run_start_record()
    write_json(os.path.join(args.output_dir, RUN_START_FILE_NAME), {"arguments": vars(args), **run_start})

    config = neat.Config(
        UpdateRuleGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        repository_file(args.config_file),
    )
    if args.memorize:
        summary, file_name = run_memorization_check(args, config, run_start), MEMORIZATION_FILE_NAME
    else:
        summary, file_name = run_evaluation(args, config, run_start), SUMMARY_FILE_NAME
    write_json(os.path.join(args.output_dir, file_name), summary)
    print(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    main()
