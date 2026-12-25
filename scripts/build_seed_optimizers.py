"""Build the TorchScript file (.pt) of every seed optimizer in computation_graphs/optimizers.

    python scripts/build_seed_optimizers.py                      # writes next to the sources, where main.py reads
    python scripts/build_seed_optimizers.py --output-dir /tmp/x  # writes elsewhere

Each source file saves its optimizer when it is run as a script. This program runs all of them in one process,
from any working directory, and exits with status 1 and the name of every source that failed.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import pathlib
import runpy
import sys
import time
import warnings
from typing import List, Optional, Sequence, Tuple

import torch

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[1]
SEED_OPTIMIZER_SOURCE_DIRECTORY = REPOSITORY_ROOT / "computation_graphs" / "optimizers"


def seed_optimizer_names(source_directory: pathlib.Path = SEED_OPTIMIZER_SOURCE_DIRECTORY) -> List[str]:
    """Names of the seed optimizers: the stems of the source files, sorted."""
    return sorted(source_path.stem for source_path in source_directory.glob("*.py"))


def build_seed_optimizers(
    output_directory: pathlib.Path, source_directory: pathlib.Path = SEED_OPTIMIZER_SOURCE_DIRECTORY
) -> Tuple[List[str], List[str]]:
    """Run every seed source as a script with ``torch.jit.save`` writing into ``output_directory``.

    Returns the names that were built and one message for every source that failed or wrote no file.
    """
    output_directory.mkdir(parents=True, exist_ok=True)
    original_save = torch.jit.save
    built_names: List[str] = []
    failure_messages: List[str] = []

    saved_file_names = set()  # a file left by an earlier build must not hide a failure of this one

    def save_into_output_directory(module, target, *args, **kwargs):
        file_name = pathlib.Path(target).name
        result = original_save(module, str(output_directory / file_name), *args, **kwargs)
        saved_file_names.add(file_name)
        return result

    torch.jit.save = save_into_output_directory
    try:
        for name in seed_optimizer_names(source_directory):
            source_path = source_directory / f"{name}.py"
            try:
                with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                    warnings.simplefilter("ignore")
                    runpy.run_path(str(source_path), run_name="__main__")
            except Exception as error:  # every failing source is reported, not only the first
                failure_messages.append(f"{source_path.name}: {type(error).__name__}: {error}")
                continue
            if f"{name}.pt" in saved_file_names:
                built_names.append(name)
            else:
                failure_messages.append(f"{source_path.name}: ran without an error but saved no {name}.pt")
    finally:
        torch.jit.save = original_save
    return built_names, failure_messages


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", type=pathlib.Path, default=SEED_OPTIMIZER_SOURCE_DIRECTORY)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None, help="Default: the source directory.")
    args = parser.parse_args(argv)
    start = time.perf_counter()
    built_names, failure_messages = build_seed_optimizers(args.output_dir or args.source_dir, args.source_dir)
    print(f"built {len(built_names)} seed optimizers in {time.perf_counter() - start:.1f} s")
    for failure_message in failure_messages:
        print(f"FAILED {failure_message}", file=sys.stderr)
    return 1 if failure_messages or not built_names else 0


if __name__ == "__main__":
    sys.exit(main())
