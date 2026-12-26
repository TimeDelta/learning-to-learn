"""Q1: do the ten seed rules compute what the named algorithms compute?

Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
          /tmp/claude-0/s/053510900313/scratchpad/audit/core/q1_seeds.py
"""
import math
import sys

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core")
from common import *  # noqa: F401,F403
from common import (
    build_seed_genomes,
    make_config,
    max_absolute_difference,
    max_relative_difference,
    quadratic_loss,
    run_reference,
    run_rule,
    run_torch,
)

import torch

config = make_config()
genome_config = config.genome_config
seeds = build_seed_genomes(genome_config)


# ---------------------------------------------------------------------------------------------------
# Hand-written references from the published update equations
# ---------------------------------------------------------------------------------------------------
def sign_sgd_reference(learning_rate):
    def step(state, parameter, gradient, step_index):
        return parameter - learning_rate * torch.sign(gradient)

    return step


def adabelief_reference(learning_rate, beta1=0.9, beta2=0.999, epsilon=1e-8, epsilon_in_second_moment=True):
    """Zhuang et al. 2020, Algorithm 2: s_t = b2 s_{t-1} + (1-b2)(g_t-m_t)^2 + eps; update m^/(sqrt(s^)+eps)."""

    def step(state, parameter, gradient, step_index):
        m = state.get("m", torch.zeros_like(parameter))
        s = state.get("s", torch.zeros_like(parameter))
        m = beta1 * m + (1 - beta1) * gradient
        s = beta2 * s + (1 - beta2) * (gradient - m) ** 2
        if epsilon_in_second_moment:
            s = s + epsilon
        state["m"], state["s"] = m, s
        m_hat = m / (1 - beta1**step_index)
        s_hat = s / (1 - beta2**step_index)
        return parameter - learning_rate * m_hat / (torch.sqrt(s_hat) + epsilon)

    return step


def lion_reference(learning_rate, beta1=0.9, beta2=0.99, weight_decay=0.0):
    """Chen et al. 2023, Algorithm 1 (Lion)."""

    def step(state, parameter, gradient, step_index):
        m = state.get("m", torch.zeros_like(parameter))
        c = beta1 * m + (1 - beta1) * gradient
        new_parameter = parameter - learning_rate * (torch.sign(c) + weight_decay * parameter)
        state["m"] = beta2 * m + (1 - beta2) * gradient
        return new_parameter

    return step


TORCH_REFERENCES = {
    "sgd": lambda parameters: torch.optim.SGD(parameters, lr=0.1),
    "momentum": lambda parameters: torch.optim.SGD(parameters, lr=0.01, momentum=0.9),
    "nesterov": lambda parameters: torch.optim.SGD(parameters, lr=0.01, momentum=0.9, nesterov=True),
    "adagrad": lambda parameters: torch.optim.Adagrad(parameters, lr=0.01, eps=1e-10),
    "rmsprop": lambda parameters: torch.optim.RMSprop(parameters, lr=0.01, alpha=0.99, eps=1e-8),
    "adam": lambda parameters: torch.optim.Adam(parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8),
    "adamw": lambda parameters: torch.optim.AdamW(
        parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    ),
}
HAND_REFERENCES = {
    "sign_sgd": sign_sgd_reference(0.01),
    "adabelief (paper, eps inside s_t)": adabelief_reference(0.001),
    "adabelief (no eps inside s_t)": adabelief_reference(0.001, epsilon_in_second_moment=False),
    "lion": lion_reference(0.0001),
}


def displacement_error(initial_values, expected, actual):
    """Max over tensors of |actual - expected| / max|expected - initial| (error relative to distance moved)."""
    worst = 0.0
    for start, expected_value, actual_value in zip(initial_values, expected, actual):
        moved = float((expected_value.double() - start.double()).abs().max())
        error = float((expected_value.double() - actual_value.double()).abs().max())
        worst = max(worst, error / max(moved, 1e-300))
    return worst


def report(label, initial_values, expected, actual):
    print(
        f"  {label:44s} max|diff|={max_absolute_difference(expected, actual):.3e}"
        f"  diff/displacement={displacement_error(initial_values, expected, actual):.3e}"
        f"  allclose(rtol=1e-4,atol=1e-6)="
        f"{all(torch.allclose(e, a.to(e.dtype), rtol=1e-4, atol=1e-6) for e, a in zip(expected, actual))}"
        f"  dtypes={[str(a.dtype).replace('torch.', '') for a in actual]}"
    )


def initial(dtype=torch.float32, zero_dimensional=False):
    torch.manual_seed(0)
    values = [torch.randn(3, 2), torch.randn(4)]
    if zero_dimensional:
        values.append(torch.randn(()))
    return [value.to(dtype) for value in values]


print("=== A. sign_sgd, adabelief, lion against hand-written references (float32, quadratic) ===")
for step_count in (12, 300):
    print(f" steps={step_count}")
    for label, reference in HAND_REFERENCES.items():
        seed_name = label.split(" ")[0]
        start = initial()
        expected = run_reference(reference, start, step_count)
        actual = run_rule(seeds[seed_name], genome_config, start, step_count)
        report(f"{seed_name} vs {label}", start, expected, actual)

print("\n=== B. seven torch-tested seeds: 12 and 300 steps, float32 / float64 / with a 0-dim parameter ===")
for dtype in (torch.float32, torch.float64):
    for zero_dimensional in (False, True):
        for step_count in (12, 300):
            print(f" dtype={str(dtype)[6:]} zero_dim_param={zero_dimensional} steps={step_count}")
            for seed_name, make_optimizer in TORCH_REFERENCES.items():
                start = initial(dtype, zero_dimensional)
                expected = run_torch(make_optimizer, start, step_count)
                actual = run_rule(seeds[seed_name], genome_config, start, step_count)
                report(seed_name, start, expected, actual)

print("\n=== C. gradients that are exactly zero on some coordinates (masked quadratic), 50 steps ===")
mask_a = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
mask_b = torch.tensor([0.0, 0.0, 1.0, 1.0])


def masked_loss(parameters):
    masks = [mask_a, mask_b]
    return sum(
        (((parameter - 0.5) ** 2) * mask.to(parameter.dtype) * (index + 1)).sum()
        for index, (parameter, mask) in enumerate(zip(parameters, masks))
    )


for seed_name, make_optimizer in TORCH_REFERENCES.items():
    start = initial()
    expected = run_torch(make_optimizer, start, 50, loss_function=masked_loss)
    actual = run_rule(seeds[seed_name], genome_config, start, 50, loss_function=masked_loss)
    report(seed_name, start, expected, actual)
for label, reference in HAND_REFERENCES.items():
    seed_name = label.split(" ")[0]
    start = initial()
    expected = run_reference(reference, start, 50, loss_function=masked_loss)
    actual = run_rule(seeds[seed_name], genome_config, start, 50, loss_function=masked_loss)
    report(f"{seed_name} vs {label}", start, expected, actual)

print("\n=== D. a parameter whose gradient is None after it had a gradient (torch skips it; the rule sees 0) ===")
call_counter = {"n": 0}


def make_loss_with_late_unused():
    counter = {"n": 0}

    def loss_function(parameters):
        counter["n"] += 1
        if counter["n"] <= 3:  # first three steps: both parameters used
            return quadratic_loss(parameters)
        return ((parameters[0] - 0.5) ** 2).sum()  # afterwards parameter 1 has no gradient

    return loss_function


for seed_name, make_optimizer in TORCH_REFERENCES.items():
    start = initial()
    # torch reference: grad of the unused parameter is None after zero_grad(set_to_none=True) -> skipped
    expected = run_torch(make_optimizer, start, 10, loss_function=make_loss_with_late_unused())
    actual = run_rule(seeds[seed_name], genome_config, start, 10, loss_function=make_loss_with_late_unused())
    moved_expected = float((expected[1] - start[1]).abs().max())
    moved_actual = float((actual[1] - start[1]).abs().max())
    print(
        f"  {seed_name:10s} unused parameter: max|torch - rule|={float((expected[1] - actual[1]).abs().max()):.3e}"
        f"   displacement torch={moved_expected:.3e} rule={moved_actual:.3e}"
    )

print("\n=== E. float32 precision of the bias correction 1 - exp(step*ln(decay)) used by the Adam seeds ===")
for decay in (0.9, 0.999):
    worst = 0.0
    worst_step = 0
    for step in range(1, 1001):
        step_value = torch.tensor(float(step))
        graph_value = 1.0 + (-1.0) * torch.exp(torch.clamp(step_value * math.log(decay), min=-30.0, max=30.0))
        exact = 1.0 - decay**step
        relative = abs(float(graph_value) - exact) / exact
        if relative > worst:
            worst, worst_step = relative, step
    print(f"  decay={decay}: worst relative error of (1 - decay**step) over steps 1..1000 = {worst:.3e} at step {worst_step}")
