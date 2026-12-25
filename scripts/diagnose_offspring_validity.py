"""Measure how often the genome-to-optimizer compiler yields an optimizer that updates parameters.

For every seed optimizer in ``computation_graphs/optimizers`` this script reports three rates:

* ``seed``: the seed's own TorchScript module, as loaded from disk;
* ``identity``: a child made by crossing the seed with itself, with no mutation, compiled from its
  genes by ``OptimizerGenome.compile_optimizer`` (``graph_builder.rebuild_and_script``);
* ``mutated``: ``--mutations-per-seed`` children made the way ``GuidedReproduction`` makes its NEAT
  offspring (self-crossover, then ``mutate``, then compile).

"Active" is the verdict of ``GuidedPopulation._optimizer_updates_parameters``, the same check
reproduction applies to offspring. The ``identity`` rate isolates the compiler: a seed that is active
as loaded but inactive after an unmutated round trip through its genes cannot be the ancestor of any
working child, whatever the mutation rates are.

Run from the repository root:

    python scripts/diagnose_offspring_validity.py --mutations-per-seed 20
"""

import argparse
import copy
import csv
import logging
import os
import random
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import neat  # noqa: E402
import torch  # noqa: E402

from genome import OptimizerGenome  # noqa: E402
from main import load_guided_population_overrides, override_initial_population  # noqa: E402
from population import GuidedPopulation  # noqa: E402
from relative_rank_stagnation import RelativeRankStagnation  # noqa: E402
from reproduction import GuidedReproduction  # noqa: E402
from utility import repository_file  # noqa: E402


def build_population(config_file: str) -> tuple[GuidedPopulation, neat.Config]:
    config_file = repository_file(config_file)
    config = neat.Config(
        OptimizerGenome, GuidedReproduction, neat.DefaultSpeciesSet, RelativeRankStagnation, config_file
    )
    for key, value in load_guided_population_overrides(config_file).items():
        if value is not None:
            setattr(config, key, value)
    population = GuidedPopulation(config)
    override_initial_population(population, config)
    return population, config


def is_active(population: GuidedPopulation, optimizer) -> bool:
    if optimizer is None:
        return False
    try:
        return bool(population._optimizer_updates_parameters(optimizer))
    except Exception:
        return False


def compile_child(seed_genome: OptimizerGenome, config: neat.Config, child_key: int, mutate: bool):
    """Return (optimizer or None, failure label or None) for one child of ``seed_genome``."""
    parent = copy.deepcopy(seed_genome)
    parent.fitness = 0.0
    child = config.genome_type(child_key)
    child.configure_crossover(parent, parent, config.genome_config)
    if mutate:
        child.mutate(config.genome_config)
    try:
        child.compile_optimizer(config.genome_config)
    except Exception as error:
        return None, f"compile_error:{type(error).__name__}"
    return getattr(child, "optimizer", None), None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", default="neat-config")
    parser.add_argument("--mutations-per-seed", type=int, default=20)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--output-csv", default=None, help="Optional path for the per-seed table.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    warnings.simplefilter("ignore")
    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    population, config = build_population(args.config_file)
    rows = []
    next_child_key = 10_000
    for seed_key, seed_genome in sorted(population.population.items()):
        seed_name = os.path.basename(getattr(seed_genome, "optimizer_path", "") or f"genome_{seed_key}")
        seed_active = is_active(population, getattr(seed_genome, "optimizer", None))

        identity_optimizer, identity_failure = compile_child(seed_genome, config, next_child_key, mutate=False)
        next_child_key += 1
        identity_active = is_active(population, identity_optimizer)

        mutated_active_count = 0
        mutated_compile_error_count = 0
        for _ in range(args.mutations_per_seed):
            mutated_optimizer, mutated_failure = compile_child(seed_genome, config, next_child_key, mutate=True)
            next_child_key += 1
            if mutated_failure is not None:
                mutated_compile_error_count += 1
            elif is_active(population, mutated_optimizer):
                mutated_active_count += 1

        rows.append(
            {
                "seed": seed_name,
                "gene_nodes": len(seed_genome.nodes),
                "gene_connections": len(seed_genome.connections),
                "seed_active": seed_active,
                "identity_active": identity_active,
                "identity_failure": identity_failure or "",
                "mutated_children": args.mutations_per_seed,
                "mutated_active": mutated_active_count,
                "mutated_compile_errors": mutated_compile_error_count,
            }
        )
        print(
            f"{seed_name:36s} genes={len(seed_genome.nodes):4d}n/{len(seed_genome.connections):4d}c "
            f"seed_active={seed_active!s:5s} identity_active={identity_active!s:5s} "
            f"{identity_failure or '':28s} mutated_active={mutated_active_count}/{args.mutations_per_seed} "
            f"compile_errors={mutated_compile_error_count}",
            flush=True,
        )

    seed_count = len(rows)
    total_mutated = sum(row["mutated_children"] for row in rows)
    print(
        f"\nseeds active as loaded:            {sum(row['seed_active'] for row in rows)}/{seed_count}\n"
        f"active after unmutated round trip: {sum(row['identity_active'] for row in rows)}/{seed_count}\n"
        f"active after one mutate() call:    {sum(row['mutated_active'] for row in rows)}/{total_mutated}"
    )
    if args.output_csv:
        with open(args.output_csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
