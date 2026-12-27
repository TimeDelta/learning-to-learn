"""Reviewer: step the TorchScript seed optimizers (.pt files main.py loads) next to torch.optim.

float64, Linear(3,6)-Tanh-Linear(6,2), 32 samples, full batch, N steps, 3 random problems.
Hyperparameters are read from the loaded .pt modules.
"""
import copy
import sys
import warnings

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
REPO = "/home/user/learning-to-learn"
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 60


def load(name):
    return torch.jit.load(f"{REPO}/computation_graphs/optimizers/{name}_backprop.pt")


def counterpart(name, module, params):
    g = lambda attr: getattr(module, attr)  # noqa: E731
    if name == "gradient_descent":
        return torch.optim.SGD(params, lr=g("step_size")), dict(lr=g("step_size"))
    if name == "momentum_sgd":
        return torch.optim.SGD(params, lr=g("step_size"), momentum=g("momentum")), dict(lr=g("step_size"), momentum=g("momentum"))
    if name == "nesterov_sgd":
        return (torch.optim.SGD(params, lr=g("step_size"), momentum=g("momentum"), nesterov=True),
                dict(lr=g("step_size"), momentum=g("momentum"), nesterov=True))
    if name == "adagrad":
        return torch.optim.Adagrad(params, lr=g("step_size"), eps=g("eps")), dict(lr=g("step_size"), eps=g("eps"))
    if name == "rmsprop":
        return (torch.optim.RMSprop(params, lr=g("step_size"), alpha=g("alpha"), eps=g("eps")),
                dict(lr=g("step_size"), alpha=g("alpha"), eps=g("eps")))
    if name == "adam":
        return (torch.optim.Adam(params, lr=g("step_size"), betas=(g("beta1"), g("beta2")), eps=g("eps")),
                dict(lr=g("step_size"), betas=(g("beta1"), g("beta2")), eps=g("eps")))
    if name == "adamw":
        return (torch.optim.AdamW(params, lr=g("step_size"), betas=(g("beta1"), g("beta2")), eps=g("eps"),
                                  weight_decay=g("weight_decay")),
                dict(lr=g("step_size"), betas=(g("beta1"), g("beta2")), eps=g("eps"), weight_decay=g("weight_decay")))
    if name == "radam":
        return (torch.optim.RAdam(params, lr=g("step_size"), betas=(g("beta1"), g("beta2")), eps=g("eps")),
                dict(lr=g("step_size"), betas=(g("beta1"), g("beta2")), eps=g("eps")))
    if name == "rprop":
        return (torch.optim.Rprop(params, lr=g("step_init"), etas=(g("eta_minus"), g("eta_plus")),
                                  step_sizes=(g("step_min"), g("step_max"))),
                dict(lr=g("step_init"), etas=(g("eta_minus"), g("eta_plus")), step_sizes=(g("step_min"), g("step_max"))))
    raise KeyError(name)


def problem(seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(32, 3, generator=gen)
    y = torch.stack([torch.sin(x[:, 0] * 2.0) + 0.3 * x[:, 1], x[:, 2] ** 2 - 0.5], dim=1)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(3, 6), nn.Tanh(), nn.Linear(6, 2))
    return x, y, model


NAMES = ["gradient_descent", "momentum_sgd", "nesterov_sgd", "adagrad", "rmsprop", "adam", "adamw", "radam", "rprop"]
print("torch", torch.__version__, "steps", STEPS)
for name in NAMES:
    for seed in (11, 12, 13):
        x, y, base = problem(seed)
        model_a, model_b = copy.deepcopy(base), copy.deepcopy(base)
        module = load(name)
        optimizer, hyper = counterpart(name, module, model_b.parameters())
        prev = torch.zeros(1)
        first_diff_step, diff_trace = None, []
        for step in range(1, STEPS + 1):
            loss_a = ((model_a(x) - y) ** 2).mean().reshape(1)
            new_state = module(loss_a, prev, list(model_a.named_parameters()))
            model_a.load_state_dict({k: v.detach() for k, v in new_state.items()})
            prev = loss_a.detach()
            optimizer.zero_grad()
            loss_b = ((model_b(x) - y) ** 2).mean()
            loss_b.backward()
            optimizer.step()
            diff = max(float((pa - pb).abs().max()) for pa, pb in zip(model_a.parameters(), model_b.parameters()))
            diff_trace.append(diff)
            if first_diff_step is None and diff > 1e-7:
                first_diff_step = step
        final_a = float(((model_a(x) - y) ** 2).mean())
        final_b = float(((model_b(x) - y) ** 2).mean())
        print("%-17s problem %d: max|dparam| step1=%.2e step5=%.2e step%d=%.2e first step with diff>1e-7: %s | "
              "final loss seed=%.6f torch=%.6f | %s" % (
                  name, seed, diff_trace[0], diff_trace[min(4, STEPS - 1)], STEPS, diff_trace[-1], first_diff_step,
                  final_a, final_b, hyper if seed == 11 else ""))
