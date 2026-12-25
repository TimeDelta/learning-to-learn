"""Test configuration helpers for pytest."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


def _ensure_project_root_on_path() -> None:
    """Guarantee the repository root is importable for test modules."""

    project_root = Path(__file__).resolve().parents[1]
    project_root_str = str(project_root)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)


_ensure_project_root_on_path()

# The models in these tests have at most a few thousand parameters, so intra-op threads cannot speed them
# up, and on a machine whose cores are busy they slow every small tensor operation down by two orders of
# magnitude (measured: 3.9 s against 0.017 s for ten training steps on two problems).
torch.set_num_threads(1)
