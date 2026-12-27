"""Exploratory record of which held-out rules the graph VAE of the two committed encoder comparisons gets right.

Not pre-registered. This analysis was made after the paired encoder comparison
(results/graph_vae/encoder_comparison_98ed5a2) and its replication (results/graph_vae/encoder_replication_6d00399)
had been run and reported, and it decides nothing about them. docs/exploration_vae_held_out.md reports it;
results/graph_vae/held_out_by_graph/README.md says which command wrote each data file. The groupings were chosen
after the data had been seen.

A rule's graph is what the VAE reads and writes: the node types and the edges that
``update_rule_vae_bridge.genome_to_graph_data`` gives. Every grouping here is by graph. The structure form
(``update_rule_vae_bridge.structure_form``) is what the reconstruction measure of scripts/evaluate_latent_guidance.py
compares ("decoded with the same structure"); it leaves out the constants, and two rules with one structure form can
have different graphs.

Commands
--------

graphs TREE --random-seed S --output FILE
    TREE is a source tree of the commit of a comparison's runs (for example ``git archive`` of that commit unpacked
    into an empty directory). Runs ``main`` of TREE/scripts/evaluate_latent_guidance.py with the options of the
    committed runs (``COMMITTED_RUN_OPTIONS``) and ``--random-seed S`` in a temporary output directory. A stub
    replaces ``run_start_record``, which would run git in TREE. ``build_vae``, the first call of ``run_evaluation``
    after the split, is replaced by a function that records the local variables of ``run_evaluation`` and stops
    the run. No VAE is built or trained; the seed rules are tuned and the rules scored as in the runs. The modules of
    TREE's top directory and ``TREE_MODULES`` (``modules_of_tree``) must come from TREE: graphs refuses to start in a
    process that has loaded a module of one of these names, and it refuses when one of them came from elsewhere,
    checked once the tree's evaluation script is loaded and again after the run, or when one of ``TREE_MODULES`` was
    not loaded. It also refuses a run with rule settings other than those of the committed runs or with a random
    seed other than S. Writes one JSON file with a line per rule, in the order of the split (the training rules,
    then the held-out rules): its key, its side, a SHA-256 of its graph (``graph_sha256``), a SHA-256 of its
    structure form, the name of the tuned seed when it is one, its node and edge counts and its validity. A run at
    the same tree and seed writes the same bytes.

tables RESULTS_DIRECTORY [--check NOTE]
    Computes every table and number of docs/exploration_vae_held_out.md from the 32 summaries of the two
    comparisons under RESULTS_DIRECTORY (results/graph_vae) and their data files under
    RESULTS_DIRECTORY/held_out_by_graph alone, and prints the generated blocks of the note (``BLOCKS``), each
    between its markers. It checks first that the data files have the rule keys, the split and the validity counts
    of the summaries. With --check it compares the blocks with those of NOTE and exits with status 1 when one
    differs or is missing.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import statistics
import sys
import tempfile
import textwrap
import time
from collections import Counter, defaultdict
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

REPOSITORY_DIRECTORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRAINING, HELD_OUT = "training", "held_out"

# --------------------------------------------------------------------------------------------------
# graphs
# --------------------------------------------------------------------------------------------------
# The options of the 32 committed runs (their summaries' ``arguments``) apart from --random-seed, --output-dir and,
# for the attention runs, --message-passing and --training-seed, which act only after the split.
COMMITTED_RUN_OPTIONS = (
    "--rules",
    "120",
    "--epochs",
    "100",
    "--batch-size",
    "8",
    "--learning-rate",
    "3e-3",
    "--kl-weight",
    "0",
    "--encoder-hidden-dimension",
    "32",
    "--last-learning-rate-fraction",
    "0.1",
    "--training-seed",
    "0",
    "--message-passing",
    "asynchronous",
)
# The arguments that decide the tuned seeds, the rules, their scores and the split, as the committed runs had them.
RULE_SETTINGS = {
    "config_file": "neat-config-update-rules",
    "rules": 120,
    "max_mutations": 4,
    "steps": 30,
    "task_families": ["teacher_student_streaming", "least_squares"],
    "meta_train_tasks": 8,
    "selection_objective": "final_validation",
    "memorize": 0,
}
# The modules of the update-rule search that the tree's evaluation script must load; graphs checks these and every
# other module of the tree's top directory (modules_of_tree).
TREE_MODULES = (
    "genes",
    "evolve_update_rules",
    "search_space_compression",
    "update_rule_evaluation",
    "update_rule_graph",
    "update_rule_vae_bridge",
    "utility",
)


class SplitReached(Exception):
    """Raised by the stand-in for ``build_vae``: ``run_evaluation`` has made the rules and the split."""


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def graph_sha256(node_type_names: Sequence[str], edges: Sequence[Sequence[int]]) -> str:
    """SHA-256 of the graph: the node type names in node order and the sorted list of edges, as compact JSON."""
    content = {"edges": sorted([int(source), int(target)] for source, target in edges), "node_types": node_type_names}
    return text_sha256(json.dumps(content, sort_keys=True, separators=(",", ":")))


def modules_of_tree(tree: str) -> List[str]:
    """The names of the modules of ``tree``'s top directory (its .py files) and of ``TREE_MODULES``, sorted."""
    file_modules = {name[: -len(".py")] for name in os.listdir(tree) if name.endswith(".py")}
    return sorted(file_modules | set(TREE_MODULES))


def rules_and_split_of_tree(tree: str, random_seed: int) -> Tuple[Dict, float]:
    """Make the rules and the split of the committed runs at ``random_seed`` with the code of ``tree``.

    Returns the content of the data file and the seconds the run of ``main`` took.
    """
    tree = os.path.realpath(tree)
    tree_modules = modules_of_tree(tree)
    already_loaded = [name for name in tree_modules if name in sys.modules]
    if already_loaded:
        raise RuntimeError(f"{', '.join(already_loaded)} are loaded already; run graphs in a process of its own")
    sys.path.insert(0, tree)
    specification = importlib.util.spec_from_file_location(
        "evaluate_latent_guidance", os.path.join(tree, "scripts", "evaluate_latent_guidance.py")
    )
    latent_guidance = importlib.util.module_from_spec(specification)
    sys.modules["evaluate_latent_guidance"] = latent_guidance
    specification.loader.exec_module(latent_guidance)
    not_loaded = [name for name in TREE_MODULES if name not in sys.modules]
    if not_loaded:
        raise RuntimeError(f"the tree's evaluation script did not load {', '.join(not_loaded)}")

    def refuse_modules_from_elsewhere():
        for name in tree_modules:
            if name not in sys.modules:
                continue
            module_file = getattr(sys.modules[name], "__file__", None)
            module_directory = os.path.dirname(os.path.realpath(module_file)) if module_file else None
            if module_directory != tree:
                raise RuntimeError(f"{name} was loaded from {module_directory}, not from the tree")

    refuse_modules_from_elsewhere()

    captured: Dict = {}

    def stop_after_the_split(*arguments, **keyword_arguments):
        caller = sys._getframe(1)
        if caller.f_code.co_name != "run_evaluation":
            raise RuntimeError(f"build_vae was called from {caller.f_code.co_name}, not from run_evaluation")
        captured.update(caller.f_locals)
        raise SplitReached()

    latent_guidance.run_start_record = lambda: {"start_time": None, "git_commit": None, "git_diff_sha256": None}
    latent_guidance.build_vae = stop_after_the_split
    working_directory = os.getcwd()
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as output_directory:
        # A relative --config-file names a file of the working directory if there is one (utility.repository_file).
        os.chdir(tree)
        try:
            latent_guidance.main(
                [*COMMITTED_RUN_OPTIONS, "--random-seed", str(random_seed), "--output-dir", output_directory]
            )
        except SplitReached:
            pass
        else:
            raise RuntimeError("run_evaluation ended without calling build_vae")
        finally:
            os.chdir(working_directory)
    seconds = time.perf_counter() - start
    refuse_modules_from_elsewhere()

    arguments = vars(captured["args"])
    expected_settings = {**RULE_SETTINGS, "random_seed": random_seed}
    differing = {name: arguments.get(name) for name, value in expected_settings.items() if arguments.get(name) != value}
    if differing:
        raise RuntimeError(
            f"the tree's run has other rule settings than the committed runs at --random-seed {random_seed}:"
            f" {differing}"
        )
    bridge = sys.modules["update_rule_vae_bridge"]
    type_name_by_index = {index: name for name, index in bridge.register_update_rule_vocabulary().items()}
    seed_name_by_rule = {id(genome): name for name, genome in captured["seed_tuning"].tuned_seeds.items()}
    validity_by_rule = {id(genome): bool(score.valid) for genome, score in zip(captured["rules"], captured["scores"])}
    rules = []
    for side, genomes in ((TRAINING, captured["train_rules"]), (HELD_OUT, captured["test_rules"])):
        for genome in genomes:
            graph = bridge.genome_to_graph_data(genome)
            node_type_names = [type_name_by_index[int(index)] for index in graph.node_types.tolist()]
            edges = graph.edge_index.t().tolist()
            rules.append(
                {
                    "key": int(genome.key),
                    "side": side,
                    "graph_sha256": graph_sha256(node_type_names, edges),
                    "structure_form_sha256": text_sha256(repr(bridge.structure_form(genome))),
                    "tuned_seed": seed_name_by_rule.get(id(genome)),
                    "nodes": len(node_type_names),
                    "edges": len(edges),
                    "valid": validity_by_rule[id(genome)],
                }
            )
    return {"random_seed": int(random_seed), "rules": rules}, seconds


def data_file_text(content: Dict) -> str:
    """The data file: a line per rule, so that a change shows as the lines of the rules it changes."""
    rule_lines = ",\n".join("    " + json.dumps(rule) for rule in content["rules"])
    return f'{{\n  "random_seed": {content["random_seed"]},\n  "rules": [\n{rule_lines}\n  ]\n}}\n'


def read_json_file(path: str):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


# --------------------------------------------------------------------------------------------------
# The committed runs
# --------------------------------------------------------------------------------------------------
# (directory under the results directory, the --random-seed of its runs, the commit of its runs)
COMPARISONS = (
    ("encoder_comparison_98ed5a2", 0, "98ed5a2"),
    ("encoder_replication_6d00399", 2, "6d00399"),
)
DATA_DIRECTORY_NAME = "held_out_by_graph"
# In the order of the columns of the README's encoder comparison tables.
ENCODERS = ("attention", "asynchronous")
TRAINING_SEEDS = tuple(range(8))
SPLITS = (("train", TRAINING), ("test", HELD_OUT))
# The decisions of the decoder under teacher forcing that make the structure of a graph: the rate that a summary
# records for each and the number of decisions that GraphDecoder.forward makes for a graph of n nodes when the
# graph has at least the decoder's minimum number of nodes (min_nodes, update_rule_vae_bridge.SMALLEST_NODE_COUNT,
# which every graph of the bridge has). It decides to go on or stop before each node and after the last one and
# gives each node a type; the pairwise edge decoder decides for each earlier node whether an edge goes from it to
# the new node. The rates are those of search_space_compression.TEACHER_FORCED_DECISIONS.
STRUCTURE_DECISIONS = (
    ("stop_accuracy", lambda nodes: nodes + 1),
    ("node_type_accuracy", lambda nodes: nodes),
    ("edge_accuracy", lambda nodes: nodes * (nodes - 1) // 2),
)
# A rate times its number of decisions differs from an integer by at most this when the numbers are right.
INTEGER_TOLERANCE = 1e-6

# The classes of held-out rules (docs/exploration_vae_held_out.md, Terms) and of training rules.
TWIN = "twin"
SEED_GRAPH = "seed graph"
OTHER_GRAPH = "other graph"
HELD_OUT_CLASSES = (TWIN, SEED_GRAPH, OTHER_GRAPH)
SEED_REPEATED = "seed graph, repeated"
SEED_ONCE = "seed graph, once"
OTHER_REPEATED = "other graph, repeated"
OTHER_ONCE = "other graph, once"
TRAINING_CLASSES = (SEED_REPEATED, SEED_ONCE, OTHER_REPEATED, OTHER_ONCE)


class Comparison:
    """The 16 summaries of one comparison and its data file."""

    def __init__(self, results_directory: str, name: str, random_seed: int, commit: str):
        self.name, self.random_seed, self.commit = name, random_seed, commit
        data = read_json_file(os.path.join(results_directory, DATA_DIRECTORY_NAME, f"{name}.json"))
        if data["random_seed"] != random_seed:
            raise ValueError(f"the data file of {name} is for --random-seed {data['random_seed']}")
        self.rules: List[Dict] = data["rules"]
        self.rule_by_key = {rule["key"]: rule for rule in self.rules}
        if len(self.rule_by_key) != len(self.rules):
            raise ValueError(f"the data file of {name} holds a key twice")
        self.keys = {
            side: [rule["key"] for rule in self.rules if rule["side"] == side] for side in (TRAINING, HELD_OUT)
        }
        self.summaries: Dict[Tuple[str, int], Dict] = {}
        for encoder in ENCODERS:
            for training_seed in TRAINING_SEEDS:
                path = os.path.join(results_directory, name, f"{encoder}_seed{training_seed}", "summary.json")
                summary = read_json_file(path)
                self.check_summary(summary, encoder, training_seed)
                self.summaries[(encoder, training_seed)] = summary
        self.training_graph_counts = Counter(self.graph(key) for key in self.keys[TRAINING])
        self.all_graph_counts = Counter(rule["graph_sha256"] for rule in self.rules)
        self.seed_names_by_graph: Dict[str, List[str]] = defaultdict(list)
        for rule in self.rules:
            if rule["tuned_seed"] is not None:
                self.seed_names_by_graph[rule["graph_sha256"]].append(rule["tuned_seed"])
        # Refuse the node counts unless they give whole numbers of decisions in every run and split.
        for encoder, training_seed in self.summaries:
            for side in (TRAINING, HELD_OUT):
                self.structure_decisions_wrong(encoder, training_seed, side)

    def check_summary(self, summary: Dict, encoder: str, training_seed: int) -> None:
        """Refuse a summary that does not belong to these rules, this split and these runs."""
        where = f"{self.name}/{encoder}_seed{training_seed}"
        arguments = summary["arguments"]
        expected_arguments = {
            **RULE_SETTINGS,
            "random_seed": self.random_seed,
            "training_seed": training_seed,
            "message_passing": encoder,
            "edge_decoder": "pairwise",
        }
        for name, value in expected_arguments.items():
            if arguments[name] != value:
                raise ValueError(f"{where}: argument {name} is {arguments[name]!r}, not {value!r}")
        if not str(summary["run_start"]["git_commit"]).startswith(self.commit):
            raise ValueError(f"{where}: the run is of commit {summary['run_start']['git_commit']}")
        valid = {side: sum(self.rule_by_key[key]["valid"] for key in self.keys[side]) for side in self.keys}
        expected_rules = {
            "total": len(self.rules),
            "valid": valid[TRAINING] + valid[HELD_OUT],
            "train": len(self.keys[TRAINING]),
            "test": len(self.keys[HELD_OUT]),
        }
        if summary["rules"] != expected_rules:
            raise ValueError(f"{where}: rules {summary['rules']}, the data file gives {expected_rules}")
        for split, side in SPLITS:
            teacher_forced = summary["teacher_forced_decisions"][split]
            reconstruction = summary["reconstruction"][split]
            # teacher_forced_summary and reconstruction_summary take the first 100 training rules, all 96 here
            for record in (teacher_forced, reconstruction):
                if record["rule_keys"] != self.keys[side]:
                    raise ValueError(f"{where}: the {split} rule keys differ from those of the data file")
            if sum(teacher_forced["every_structure_decision_right_by_rule"]) != (
                teacher_forced["rules_with_every_structure_decision_right"]
            ):
                raise ValueError(f"{where}: the {split} rules right under teacher forcing do not add up")
            if sum(reconstruction["same_structure_by_rule"]) != reconstruction["same_structure_ignoring_constants"]:
                raise ValueError(f"{where}: the {split} rules decoded with the same structure do not add up")
            if reconstruction["valid_originals"] != valid[side]:
                raise ValueError(f"{where}: {reconstruction['valid_originals']} valid {split} rules, not {valid[side]}")

    def graph(self, key: int) -> str:
        return self.rule_by_key[key]["graph_sha256"]

    def is_seed_graph(self, key: int) -> bool:
        return self.graph(key) in self.seed_names_by_graph

    def held_out_class(self, key: int) -> str:
        if self.training_graph_counts[self.graph(key)] > 0:
            return TWIN
        return SEED_GRAPH if self.is_seed_graph(key) else OTHER_GRAPH

    def training_class(self, key: int) -> str:
        repeated = self.training_graph_counts[self.graph(key)] > 1
        if self.is_seed_graph(key):
            return SEED_REPEATED if repeated else SEED_ONCE
        return OTHER_REPEATED if repeated else OTHER_ONCE

    def outcomes(self, encoder: str, training_seed: int, side: str, measure: str) -> Dict[int, bool]:
        """Per rule key of the side: right under teacher forcing ("teacher_forced") or decoded with the same
        structure ("same_structure") in one run."""
        split = "train" if side == TRAINING else "test"
        summary = self.summaries[(encoder, training_seed)]
        if measure == "teacher_forced":
            record = summary["teacher_forced_decisions"][split]
            values = record["every_structure_decision_right_by_rule"]
        else:
            record = summary["reconstruction"][split]
            values = record["same_structure_by_rule"]
        return dict(zip(record["rule_keys"], (bool(value) for value in values)))

    def runs_right(self, key: int, encoder: str, measure: str) -> int:
        side = self.rule_by_key[key]["side"]
        return sum(self.outcomes(encoder, seed, side, measure)[key] for seed in TRAINING_SEEDS)

    def structure_decisions_wrong(self, encoder: str, training_seed: int, side: str) -> int:
        """Structure decisions wrong under teacher forcing over the rules of a side, from the recorded rates."""
        split = "train" if side == TRAINING else "test"
        record = self.summaries[(encoder, training_seed)]["teacher_forced_decisions"][split]
        node_counts = [self.rule_by_key[key]["nodes"] for key in self.keys[side]]
        wrong = 0
        for rate_name, decisions_of in STRUCTURE_DECISIONS:
            decisions = sum(decisions_of(nodes) for nodes in node_counts)
            right = record[rate_name] * decisions
            if abs(right - round(right)) > INTEGER_TOLERANCE:
                raise ValueError(
                    f"{self.name} {encoder}_seed{training_seed} {split}: {rate_name} times {decisions} decisions"
                    f" is {right}, not an integer"
                )
            wrong += decisions - round(right)
        return wrong


def load_comparisons(results_directory: str) -> List[Comparison]:
    return [Comparison(results_directory, *description) for description in COMPARISONS]


# --------------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------------
def held_out_twin_distribution(group_sizes: Sequence[int], held_out_count: int) -> Dict[int, Fraction]:
    """The exact distribution of the number of held-out rules that have the graph of a training rule.

    ``group_sizes`` holds, for each graph, how many rules have it. A split holds out ``held_out_count`` rules, every
    subset of that size equally likely, as the first entries of a shuffled order are (random.shuffle). If k of the m
    rules of a graph are held out, they are k twins when k < m and none when k = m. A dynamic program over the
    graphs counts the subsets by the rules held out so far and the twins among them.
    """
    subsets_by_state: Dict[Tuple[int, int], int] = {(0, 0): 1}
    for group_size in group_sizes:
        next_subsets: Dict[Tuple[int, int], int] = defaultdict(int)
        for (held_out, twins), subsets in subsets_by_state.items():
            for taken in range(min(group_size, held_out_count - held_out) + 1):
                new_twins = twins + (taken if taken < group_size else 0)
                next_subsets[(held_out + taken, new_twins)] += subsets * math.comb(group_size, taken)
        subsets_by_state = next_subsets
    subset_count = math.comb(sum(group_sizes), held_out_count)
    distribution = {
        twins: Fraction(subsets, subset_count)
        for (held_out, twins), subsets in sorted(subsets_by_state.items())
        if held_out == held_out_count
    }
    if sum(distribution.values()) != 1:
        raise AssertionError("the subsets of the distribution do not add up to all subsets")
    return distribution


def smallest_two_sided_p(pair_count: int, tied_pairs: int) -> float:
    """The smallest two-sided p-value of update_rule_statistics.exact_signed_rank_test with ``tied_pairs`` of
    ``pair_count`` differences zero.

    Under the test's null hypothesis every sign assignment to the nonzero differences is equally likely, and only
    one assignment, all of one sign, reaches the largest rank sum of that sign, so no sample with these zeros
    gives a smaller p-value than one whose nonzero differences all have one sign.
    """
    if REPOSITORY_DIRECTORY not in sys.path:
        sys.path.insert(0, REPOSITORY_DIRECTORY)
    import update_rule_statistics

    differences = [float(index + 1) for index in range(pair_count - tied_pairs)] + [0.0] * tied_pairs
    return update_rule_statistics.exact_signed_rank_test(differences).two_sided_p_value


# --------------------------------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------------------------------
TEXT_WIDTH = 120


def joined(items: Sequence) -> str:
    """ "a", "a and b", "a, b and c"."""
    texts = [str(item) for item in items]
    if not texts:
        return "none"
    if len(texts) == 1:
        return texts[0]
    return ", ".join(texts[:-1]) + " and " + texts[-1]


def paragraph(text: str) -> str:
    return textwrap.fill(text, width=TEXT_WIDTH, break_long_words=False, break_on_hyphens=False)


def table(header: Sequence[str], rows: Sequence[Sequence]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def number_text(value: float) -> str:
    """An integer as an integer, anything else with up to three decimals."""
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.3f}".rstrip("0")


def median_text(values: Sequence[float]) -> str:
    return number_text(statistics.median(values))


def signed_text(value: int) -> str:
    return "0" if value == 0 else f"{value:+d}"


def short_number(value: float) -> str:
    """Two significant digits, with a short exponent: 1.4e-6 rather than 1.4e-06."""
    return re.sub(
        r"e([+-])0*(\d)", lambda match: "e" + match.group(1).replace("+", "") + match.group(2), f"{value:.2g}"
    )


def side_text(side: str) -> str:
    return "held out" if side == HELD_OUT else side


MEASURES = (("teacher_forced", "right under teacher forcing"), ("same_structure", "decoded with the same structure"))
MEASURE_COLUMNS = (
    ("TF attention", "attention", "teacher_forced"),
    ("TF asynchronous", "asynchronous", "teacher_forced"),
    ("decoded attention", "attention", "same_structure"),
    ("decoded asynchronous", "asynchronous", "same_structure"),
)


def held_out_keys_of_class(comparison: Comparison, held_out_class: str) -> List[int]:
    return [key for key in comparison.keys[HELD_OUT] if comparison.held_out_class(key) == held_out_class]


def training_keys_of_class(comparison: Comparison, training_class: str) -> List[int]:
    return [key for key in comparison.keys[TRAINING] if comparison.training_class(key) == training_class]


def runs_of_rules(comparison: Comparison, keys: Sequence[int], measure: str, encoders: Sequence[str] = ENCODERS) -> int:
    """Rule-runs of ``keys`` that are right by ``measure`` in the runs of ``encoders``."""
    return sum(comparison.runs_right(key, encoder, measure) for key in keys for encoder in encoders)


def rule_runs_text(comparison: Comparison, keys: Sequence[int], measure: str, encoders: Sequence[str]) -> str:
    if not keys:
        return "-"
    total = len(keys) * len(encoders) * len(TRAINING_SEEDS)
    return f"{runs_of_rules(comparison, keys, measure, encoders)}/{total}"


def node_range(comparison: Comparison, keys: Sequence[int]) -> str:
    if not keys:
        return "-"
    counts = [comparison.rule_by_key[key]["nodes"] for key in keys]
    return str(min(counts)) if min(counts) == max(counts) else f"{min(counts)} to {max(counts)}"


def measure_cells(comparison: Comparison, keys: Sequence[int]) -> List[str]:
    return [rule_runs_text(comparison, keys, measure, (encoder,)) for _, encoder, measure in MEASURE_COLUMNS]


def seed_names_text(comparison: Comparison, key: int) -> str:
    """The tuned seeds whose graph the rule has, or "-"."""
    names = comparison.seed_names_by_graph.get(comparison.graph(key), [])
    return joined(names) if names else "-"


def runs_by_encoder_text(comparison: Comparison, key: int, measure: str) -> str:
    return ", ".join(str(comparison.runs_right(key, encoder, measure)) for encoder in ENCODERS)


# --------------------------------------------------------------------------------------------------
# Blocks
# --------------------------------------------------------------------------------------------------
def block_rule_sets(comparisons: Sequence[Comparison]) -> str:
    def per_comparison(function) -> List[str]:
        return [str(function(comparison)) for comparison in comparisons]

    def shared_graphs(comparison: Comparison) -> str:
        shared = [graph for graph, count in comparison.all_graph_counts.items() if count > 1]
        seed_graphs = [graph for graph in shared if graph in comparison.seed_names_by_graph]
        return f"{len(shared)} ({len(seed_graphs)})"

    def held_out_seeds(comparison: Comparison) -> str:
        return joined(
            f"{key} ({comparison.rule_by_key[key]['tuned_seed']})"
            for key in comparison.keys[HELD_OUT]
            if comparison.rule_by_key[key]["tuned_seed"] is not None
        )

    def valid_rules(comparison: Comparison) -> str:
        return f"{len(comparison.rules)} ({sum(rule['valid'] for rule in comparison.rules)})"

    rows = [
        ["`--random-seed` of the 16 runs", *per_comparison(lambda comparison: comparison.random_seed)],
        ["rules (valid)", *per_comparison(valid_rules)],
        ["training rules", *per_comparison(lambda comparison: len(comparison.keys[TRAINING]))],
        ["held-out rules", *per_comparison(lambda comparison: len(comparison.keys[HELD_OUT]))],
        ["graphs of all rules", *per_comparison(lambda comparison: len(comparison.all_graph_counts))],
        [
            "structure forms of all rules",
            *per_comparison(lambda comparison: len({rule["structure_form_sha256"] for rule in comparison.rules})),
        ],
        ["graphs of the training rules", *per_comparison(lambda comparison: len(comparison.training_graph_counts))],
        ["graphs that more than one rule has (seed graphs among them)", *per_comparison(shared_graphs)],
        ["tuned seeds held out", *per_comparison(held_out_seeds)],
        ["held-out twins", *per_comparison(lambda comparison: len(held_out_keys_of_class(comparison, TWIN)))],
    ]
    return table(["", *(comparison.commit for comparison in comparisons)], rows)


def block_held_out_by_class(comparisons: Sequence[Comparison]) -> str:
    rows = [
        [comparison.commit, held_out_class, len(keys), node_range(comparison, keys), *measure_cells(comparison, keys)]
        for comparison in comparisons
        for held_out_class in HELD_OUT_CLASSES
        for keys in [held_out_keys_of_class(comparison, held_out_class)]
    ]
    return table(["commit", "class", "rules", "nodes", *(name for name, _, _ in MEASURE_COLUMNS)], rows)


def block_held_out_rules(comparisons: Sequence[Comparison]) -> str:
    rows = [
        [
            comparison.commit,
            key,
            comparison.held_out_class(key),
            seed_names_text(comparison, key),
            comparison.training_graph_counts[comparison.graph(key)],
            comparison.rule_by_key[key]["nodes"],
            runs_by_encoder_text(comparison, key, "teacher_forced"),
            runs_by_encoder_text(comparison, key, "same_structure"),
        ]
        for comparison in comparisons
        for key in comparison.keys[HELD_OUT]
        if comparison.held_out_class(key) != OTHER_GRAPH
    ]
    header = ["commit", "key", "class", "graph of seed", "training rules with the graph", "nodes", "TF", "decoded"]
    return table(header, rows)


def block_recall_facts(comparisons: Sequence[Comparison]) -> str:
    paragraphs = []
    for comparison in comparisons:
        keys_by_class = {
            held_out_class: held_out_keys_of_class(comparison, held_out_class) for held_out_class in HELD_OUT_CLASSES
        }
        for measure, measure_text in MEASURES:
            parts = []
            for held_out_class, description in (
                (TWIN, "held-out twins"),
                (SEED_GRAPH, "held-out rules with a seed graph and no training twin"),
                (OTHER_GRAPH, "held-out rules with another graph"),
            ):
                keys = keys_by_class[held_out_class]
                if not keys:
                    continue
                total = len(keys) * len(ENCODERS) * len(TRAINING_SEEDS)
                key_text = f" (keys {joined(keys)})" if held_out_class != OTHER_GRAPH else ""
                parts.append(
                    f"the {len(keys)} {description}{key_text} in {runs_of_rules(comparison, keys, measure)} of"
                    f" their {total} rule-runs"
                )
            paragraphs.append(f"{comparison.commit}, {measure_text}: {joined(parts)}.")
    for measure, measure_text in MEASURES:
        total = sum(runs_of_rules(comparison, comparison.keys[HELD_OUT], measure) for comparison in comparisons)
        twins, seed_graphs, others = (
            sum(
                runs_of_rules(comparison, held_out_keys_of_class(comparison, held_out_class), measure)
                for comparison in comparisons
            )
            for held_out_class in HELD_OUT_CLASSES
        )
        runs = len(comparisons) * len(ENCODERS) * len(TRAINING_SEEDS)
        paragraphs.append(
            f"Over the {runs} runs, held-out rules are {measure_text} in {total} rule-runs: {twins} of them are of"
            f" held-out twins, {seed_graphs} of held-out rules with a seed graph and no training twin and {others} of"
            " held-out rules with another graph."
        )
    return "\n\n".join(paragraph(text) for text in paragraphs)


def per_run_cell(comparison: Comparison, encoder: str, training_seed: int, measure: str) -> Tuple[int, int]:
    outcomes = comparison.outcomes(encoder, training_seed, HELD_OUT, measure)
    twins = sum(outcomes[key] for key in held_out_keys_of_class(comparison, TWIN))
    return twins, sum(outcomes.values()) - twins


def block_per_run(comparisons: Sequence[Comparison]) -> str:
    parts = []
    for comparison in comparisons:
        cells = {
            (name, seed): per_run_cell(comparison, encoder, seed, measure)
            for name, encoder, measure in MEASURE_COLUMNS
            for seed in TRAINING_SEEDS
        }
        rows = [
            [seed, *(f"{cells[(name, seed)][0]} + {cells[(name, seed)][1]}" for name, _, _ in MEASURE_COLUMNS)]
            for seed in TRAINING_SEEDS
        ]
        rows.append(
            [
                "median of each part",
                *(
                    f"{median_text([cells[(name, seed)][0] for seed in TRAINING_SEEDS])} +"
                    f" {median_text([cells[(name, seed)][1] for seed in TRAINING_SEEDS])}"
                    for name, _, _ in MEASURE_COLUMNS
                ),
            ]
        )
        # The median of the sums is the median that the README reports.
        rows.append(
            [
                "median of the sums",
                *(median_text([sum(cells[(name, seed)]) for seed in TRAINING_SEEDS]) for name, _, _ in MEASURE_COLUMNS),
            ]
        )
        parts.append(
            f"{comparison.commit}, held-out rules right in each run (twins + other held-out rules):\n\n"
            + table(["training seed", *(name for name, _, _ in MEASURE_COLUMNS)], rows)
        )
    return "\n\n".join(parts)


def block_training_by_class(comparisons: Sequence[Comparison]) -> str:
    rows = [
        [
            comparison.commit,
            training_class,
            len(keys),
            len({comparison.graph(key) for key in keys}),
            *measure_cells(comparison, keys),
        ]
        for comparison in comparisons
        for training_class in TRAINING_CLASSES
        for keys in [training_keys_of_class(comparison, training_class)]
    ]
    return table(["commit", "class", "rules", "graphs", *(name for name, _, _ in MEASURE_COLUMNS)], rows)


def block_training_rules(comparisons: Sequence[Comparison]) -> str:
    rows = [
        [
            comparison.commit,
            key,
            training_class,
            seed_names_text(comparison, key),
            runs_by_encoder_text(comparison, key, "teacher_forced"),
            runs_by_encoder_text(comparison, key, "same_structure"),
        ]
        for comparison in comparisons
        for training_class in (SEED_ONCE, OTHER_REPEATED)
        for key in training_keys_of_class(comparison, training_class)
    ]
    return table(["commit", "key", "class", "graph of seed", "TF", "decoded"], rows)


def block_split_null(comparisons: Sequence[Comparison]) -> str:
    rows = []
    for comparison in comparisons:
        distribution = held_out_twin_distribution(
            list(comparison.all_graph_counts.values()), len(comparison.keys[HELD_OUT])
        )
        observed = len(held_out_keys_of_class(comparison, TWIN))
        mean = sum(twins * probability for twins, probability in distribution.items())
        at_most_observed = sum(probability for twins, probability in distribution.items() if twins <= observed)
        rows.append(
            [
                comparison.commit,
                len(comparison.rules),
                len(comparison.keys[HELD_OUT]),
                len(comparison.all_graph_counts),
                observed,
                f"{float(mean):.3f}",
                f"{float(at_most_observed):.3g}",
            ]
        )
    header = ["commit", "rules", "held out", "graphs", "held-out twins X", "mean of X", "P(X <= held-out twins)"]
    return table(header, rows)


def structure_form_groups(comparison: Comparison) -> List[List[int]]:
    """The keys of the rules of each structure form that rules with more than one graph have, in the data file's
    order of the first rule of each form."""
    keys_by_form: Dict[str, List[int]] = defaultdict(list)
    for rule in comparison.rules:
        keys_by_form[rule["structure_form_sha256"]].append(rule["key"])
    return [keys for keys in keys_by_form.values() if len({comparison.graph(key) for key in keys}) > 1]


def block_structure_form_groups(comparisons: Sequence[Comparison]) -> str:
    rows = []
    for comparison in comparisons:
        for form_number, keys in enumerate(structure_form_groups(comparison), start=1):
            for key in sorted(keys, key=lambda key: (comparison.graph(key), key)):
                rule = comparison.rule_by_key[key]
                rows.append(
                    [comparison.commit, form_number, key, side_text(rule["side"]), rule["nodes"], rule["edges"]]
                )
    return table(["commit", "structure form", "key", "side", "nodes", "edges"], rows)


def block_structure_form_counts(comparisons: Sequence[Comparison]) -> str:
    rows = []
    for comparison in comparisons:
        for side in (TRAINING, HELD_OUT):
            decoded = decoded_but_wrong = right_but_not_decoded = 0
            for encoder in ENCODERS:
                for seed in TRAINING_SEEDS:
                    right = comparison.outcomes(encoder, seed, side, "teacher_forced")
                    same = comparison.outcomes(encoder, seed, side, "same_structure")
                    decoded += sum(same.values())
                    decoded_but_wrong += sum(same[key] and not right[key] for key in same)
                    right_but_not_decoded += sum(right[key] and not same[key] for key in same)
            rows.append([comparison.commit, side_text(side), decoded, decoded_but_wrong, right_but_not_decoded])
    header = ["commit", "rules", "decoded with the same structure", "of them wrong under TF", "right under TF only"]
    return table(header, rows)


def block_structure_form_keys(comparisons: Sequence[Comparison]) -> str:
    rows = [
        [comparison.commit, key, comparison.held_out_class(key), decoded, right]
        for comparison in comparisons
        for key in comparison.keys[HELD_OUT]
        for decoded, right in [
            (runs_of_rules(comparison, [key], "same_structure"), runs_of_rules(comparison, [key], "teacher_forced"))
        ]
        if decoded != right
    ]
    return table(
        ["commit", "held-out key", "class", "runs decoded with the same structure", "runs right under TF"], rows
    )


def block_decisions_wrong(comparisons: Sequence[Comparison]) -> str:
    parts = []
    for comparison in comparisons:
        wrong = {
            (encoder, seed): comparison.structure_decisions_wrong(encoder, seed, HELD_OUT)
            for encoder in ENCODERS
            for seed in TRAINING_SEEDS
        }
        differences = [wrong[("asynchronous", seed)] - wrong[("attention", seed)] for seed in TRAINING_SEEDS]
        rows = [
            [seed, wrong[("attention", seed)], wrong[("asynchronous", seed)], signed_text(difference)]
            for seed, difference in zip(TRAINING_SEEDS, differences)
        ]
        rows.append(["mean", "", "", f"{statistics.mean(differences):+.2f}"])
        rows.append(["standard deviation", "", "", f"{statistics.stdev(differences):.2f}"])
        node_counts = [comparison.rule_by_key[key]["nodes"] for key in comparison.keys[HELD_OUT]]
        decisions = sum(decisions_of(nodes) for nodes in node_counts for _, decisions_of in STRUCTURE_DECISIONS)
        parts.append(
            f"{comparison.commit}, structure decisions wrong under teacher forcing on the"
            f" {len(comparison.keys[HELD_OUT])} held-out rules, of {decisions} in a run:"
            + "\n\n"
            + table(["training seed", "attention", "asynchronous", "asynchronous minus attention"], rows)
        )
    return "\n\n".join(parts)


def block_smallest_p(comparisons: Sequence[Comparison]) -> str:
    pair_count = len(TRAINING_SEEDS)
    tied = range(0, pair_count // 2 + 1)
    return table(
        [f"tied pairs of {pair_count}", *(str(count) for count in tied)],
        [["smallest two-sided p", *(f"{smallest_two_sided_p(pair_count, count):g}" for count in tied)]],
    )


TRAINING_RULE_NAME = re.compile(r"^training rule (\d+)$")


def block_closest_pairs(comparisons: Sequence[Comparison]) -> str:
    rows = []
    for comparison in comparisons:
        twin_distances, others = [], []
        for encoder in ENCODERS:
            for seed in TRAINING_SEEDS:
                separation = comparison.summaries[(encoder, seed)]["latent_separation_of_training_rules"]
                # "training rule i" is the i-th training rule in the order of the split (run_evaluation)
                first, second = (
                    comparison.keys[TRAINING][int(TRAINING_RULE_NAME.match(name).group(1))]
                    for name in separation["closest_pair"]
                )
                distance = separation["smallest_distance_relative_to_median"]
                if comparison.graph(first) == comparison.graph(second):
                    twin_distances.append(distance)
                else:
                    others.append(f"{encoder} {seed}: {first} and {second}, {short_number(distance)}")
        rows.append(
            [
                comparison.commit,
                len(twin_distances),
                f"{short_number(min(twin_distances))} to {short_number(max(twin_distances))}"
                if twin_distances
                else "-",
                joined(others),
            ]
        )
    header = ["commit", "runs whose closest pair are twins", "their distances", "other closest pairs, distance"]
    return table(header, rows)


BLOCKS = (
    ("rule-sets", block_rule_sets),
    ("held-out-by-class", block_held_out_by_class),
    ("held-out-rules", block_held_out_rules),
    ("recall-facts", block_recall_facts),
    ("per-run", block_per_run),
    ("training-by-class", block_training_by_class),
    ("training-rules", block_training_rules),
    ("split-null", block_split_null),
    ("structure-forms", block_structure_form_groups),
    ("structure-counts", block_structure_form_counts),
    ("structure-keys", block_structure_form_keys),
    ("decisions-wrong", block_decisions_wrong),
    ("smallest-p", block_smallest_p),
    ("closest-pairs", block_closest_pairs),
)
TABLES_COMMAND = "scripts/explore_vae_held_out.py tables results/graph_vae"
BLOCK_BEGIN = "<!-- begin {name}. Generated by " + TABLES_COMMAND + "; do not edit. -->"
BLOCK_END = "<!-- end {name} -->"
BLOCK_PATTERN = re.compile(
    r"<!-- begin (?P<name>[a-z0-9-]+)\. Generated by [^\n]*-->\n(?P<content>.*?)<!-- end (?P=name) -->", re.DOTALL
)


def generated_blocks(results_directory: str) -> Dict[str, str]:
    comparisons = load_comparisons(results_directory)
    return {name: function(comparisons) for name, function in BLOCKS}


def formatted_block(name: str, content: str) -> str:
    return f"{BLOCK_BEGIN.format(name=name)}\n\n{content}\n\n{BLOCK_END.format(name=name)}"


def blocks_of_note(note_text: str) -> Dict[str, str]:
    blocks: Dict[str, str] = {}
    for match in BLOCK_PATTERN.finditer(note_text):
        if match.group("name") in blocks:
            raise ValueError(f"the note holds the block {match.group('name')} twice")
        blocks[match.group("name")] = match.group(0)
    return blocks


def run_tables(results_directory: str, note_path: Optional[str]) -> int:
    blocks = generated_blocks(results_directory)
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
        print(f"all {len(blocks)} generated blocks of {note_path} agree with the committed runs")
    return 1 if problems else 0


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------
def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    graphs_parser = commands.add_parser("graphs", help="write the data file of a comparison from its source tree")
    graphs_parser.add_argument("tree", help="a source tree of the commit of the comparison's runs")
    graphs_parser.add_argument("--random-seed", type=int, required=True, help="the --random-seed of the runs")
    graphs_parser.add_argument("--output", required=True)
    tables_parser = commands.add_parser("tables", help="compute the tables and numbers of the note")
    tables_parser.add_argument("results_directory", help="results/graph_vae")
    tables_parser.add_argument("--check", default=None, help="the note whose generated blocks are compared")
    return parser


def main(argument_list: Optional[Sequence[str]] = None) -> int:
    args = build_argument_parser().parse_args(argument_list)
    if args.command == "graphs":
        content, seconds = rules_and_split_of_tree(args.tree, args.random_seed)
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(data_file_text(content))
        held_out = [rule for rule in content["rules"] if rule["side"] == HELD_OUT]
        print(
            f"{len(content['rules'])} rules ({sum(rule['valid'] for rule in content['rules'])} valid),"
            f" {len(held_out)} held out, in {seconds:.1f} s"
        )
        return 0
    if args.command == "tables":
        return run_tables(args.results_directory, args.check)
    raise AssertionError(args.command)


if __name__ == "__main__":
    sys.exit(main())
