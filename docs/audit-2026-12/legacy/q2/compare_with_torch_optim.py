"""Compare the TorchScript seed optimizers (.pt files used by main.py) with torch.optim, step by step.

For every seed with a torch.optim counterpart the hyperparameters are read from the loaded module and passed to
torch.optim, both start from the same float64 model, and the largest absolute parameter difference is recorded
after every step.  Run from the repository root.
"""
import copy
import math
import sys

import torch
import torch.nn as nn

torch.set_num_threads(1)
OPT_DIR = "computation_graphs/optimizers"
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 60


def make_problem(seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(48, 4, generator=g, dtype=torch.float64)
    w = torch.randn(4, 1, generator=g, dtype=torch.float64)
    y = torch.tanh(x @ w) + 0.1 * torch.randn(48, 1, generator=g, dtype=torch.float64)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1)).double()
    return x, y, model


def reference(name, seed_module, params):
    m = seed_module
    if name == "gradient_descent":
        return torch.optim.SGD(params, lr=m.step_size)
    if name == "momentum_sgd":
        return torch.optim.SGD(params, lr=m.step_size, momentum=m.momentum)
    if name == "nesterov_sgd":
        return torch.optim.SGD(params, lr=m.step_size, momentum=m.momentum, nesterov=True)
    if name == "adagrad":
        return torch.optim.Adagrad(params, lr=m.step_size, eps=m.eps)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=m.step_size, alpha=m.alpha, eps=m.eps)
    if name == "adam":
        return torch.optim.Adam(params, lr=m.step_size, betas=(m.beta1, m.beta2), eps=m.eps)
    if name == "adamw":
        return torch.optim.AdamW(
            params, lr=m.step_size, betas=(m.beta1, m.beta2), eps=m.eps, weight_decay=m.weight_decay
        )
    if name == "radam":
        return torch.optim.RAdam(params, lr=m.step_size, betas=(m.beta1, m.beta2), eps=m.eps)
    if name == "rprop":
        return torch.optim.Rprop(
            params, lr=m.step_init, etas=(m.eta_minus, m.eta_plus), step_sizes=(m.step_min, m.step_max)
        )
    raise KeyError(name)


def hyperparameters(module):
    out = {}
    for key in ("step_size", "step_init", "momentum", "alpha", "beta1", "beta2", "eps", "weight_decay",
                "eta_plus", "eta_minus", "step_min", "step_max"):
        if hasattr(module, key):
            value = getattr(module, key)
            if isinstance(value, (int, float)):
                out[key] = value
    return out


def run(name, problem_seed):
    x, y, model_seed = make_problem(problem_seed)
    model_ref = copy.deepcopy(model_seed)
    seed_opt = torch.jit.load(f"{OPT_DIR}/{name}_backprop.pt")
    ref_opt = reference(name, seed_opt, model_ref.parameters())
    prev_loss = torch.zeros((), dtype=torch.float64)
    diffs, losses_seed, losses_ref = [], [], []
    for step in range(1, STEPS + 1):
        loss = torch.mean((model_seed(x) - y) ** 2)
        named = list(model_seed.named_parameters())
        new_values = seed_opt(loss, prev_loss, named)
        model_seed.load_state_dict({k: v.detach() for k, v in new_values.items()})
        prev_loss = loss.detach()
        losses_seed.append(float(loss))

        ref_opt.zero_grad()
        ref_loss = torch.mean((model_ref(x) - y) ** 2)
        ref_loss.backward()
        ref_opt.step()
        losses_ref.append(float(ref_loss))

        diff = max(
            float((a.detach() - b.detach()).abs().max())
            for a, b in zip(model_seed.parameters(), model_ref.parameters())
        )
        diffs.append(diff)
    return diffs, losses_seed, losses_ref, hyperparameters(seed_opt)


names = ["gradient_descent", "momentum_sgd", "nesterov_sgd", "adagrad", "rmsprop", "adam", "adamw", "radam", "rprop"]
print(f"steps={STEPS}, float64, model Linear(4,8)-Tanh-Linear(8,1), 48 samples; max|param_seed - param_torch|")
for name in names:
    for problem_seed in (0, 1):
        diffs, ls, lr, hp = run(name, problem_seed)
        first_bad = next((i + 1 for i, d in enumerate(diffs) if d > 1e-9), None)
        marks = {k: diffs[k - 1] for k in (1, 4, 5, 6, 10, 30, STEPS) if k <= STEPS}
        print(
            f"{name:17s} problem={problem_seed} hp={hp}\n"
            f"    first step with |diff|>1e-9: {first_bad};  "
            + "  ".join(f"step{k}={v:.3e}" for k, v in marks.items())
            + f"\n    final loss seed={ls[-1]:.6f} torch={lr[-1]:.6f}"
        )
