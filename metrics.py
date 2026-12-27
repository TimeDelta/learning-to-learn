from typing import Literal, Sequence

import torch


class Metric:
    name: str
    objective: Literal["min", "max"]
    # Numeric target viewed as "perfect" performance for this metric.
    best_value: float = 0.0
    # Weight of the metric in the surrogate's fitness loss (OnlineTrainer.train).
    guidance_weight: float = 1.0


class MSELoss(Metric):
    name = "MSE"
    objective = "min"
    best_value = 0.0
    guidance_weight = 1.0


class AreaUnderTaskMetrics(Metric):
    name = "Area Under Task Metrics"
    objective = "min"
    best_value = 0.0
    guidance_weight = 1.0


class TimeCost(Metric):
    name = "Time Cost"
    objective = "min"
    best_value = 0.0
    guidance_weight = 1.0


def sort_metrics_by_name(metrics: Sequence[Metric]):
    """Return a list of metrics sorted deterministically by their name."""
    return sorted(metrics, key=lambda metric: metric.name)


def canonical_log_distance(values: torch.Tensor, best_values: torch.Tensor) -> torch.Tensor:
    """Return signed log-distance between values and their best targets."""
    if not isinstance(best_values, torch.Tensor):
        best_values = torch.as_tensor(best_values, dtype=values.dtype, device=values.device)
    else:
        best_values = best_values.to(device=values.device, dtype=values.dtype)
    while best_values.dim() < values.dim():
        best_values = best_values.unsqueeze(0)
    if best_values.size(0) == 1 and values.size(0) > 1:
        best_values = best_values.expand(values.size(0), -1)
    delta = values - best_values
    return torch.sign(delta) * torch.log1p(delta.abs())
