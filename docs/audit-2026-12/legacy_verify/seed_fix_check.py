"""Reviewer: do the two changes proposed in legacy-6 make the RAdam and Rprop seeds agree with torch.optim?
The seed sources are read from the repository, patched in memory, and run as plain (unscripted) modules. float64."""
import copy, sys, warnings
import torch, torch.nn as nn
warnings.filterwarnings("ignore")
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
REPO = "/home/user/learning-to-learn/computation_graphs/optimizers/"

def build(fname, cls, replacements):
    src = open(REPO + fname).read()
    for old, new in replacements:
        assert src.count(old) == 1, (fname, old, src.count(old))
        src = src.replace(old, new)
    ns = {"__name__": "patched_" + fname}
    exec(compile(src, fname, "exec"), ns)
    return ns[cls]

variants = {
    "radam as shipped": (build("radam_backprop.py", "RAdamBackprop", []), "radam"),
    "radam with rho_t > 5": (build("radam_backprop.py", "RAdamBackprop", [("if rho_t > 4:", "if rho_t > 5:")]), "radam"),
    "rprop as shipped": (build("rprop_backprop.py", "RPropBackprop", []), "rprop"),
    "rprop storing zeroed gradient": (build("rprop_backprop.py", "RPropBackprop", [
        ("            self.prev_grad[name] = grad\n", "            self.prev_grad[name] = torch.where(sign < 0, torch.zeros_like(grad), grad)\n")]), "rprop"),
}

def problem(seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(32, 3, generator=gen)
    y = torch.stack([torch.sin(x[:, 0] * 2.0) + 0.3 * x[:, 1], x[:, 2] ** 2 - 0.5], dim=1)
    torch.manual_seed(seed)
    return x, y, nn.Sequential(nn.Linear(3, 6), nn.Tanh(), nn.Linear(6, 2))

STEPS = 60
for label, (cls, kind) in variants.items():
    out = []
    for seed in (11, 12, 13):
        x, y, base = problem(seed)
        model_a, model_b = copy.deepcopy(base), copy.deepcopy(base)
        module = cls()
        if kind == "radam":
            opt = torch.optim.RAdam(model_b.parameters(), lr=module.step_size, betas=(module.beta1, module.beta2), eps=module.eps)
        else:
            opt = torch.optim.Rprop(model_b.parameters(), lr=module.step_init, etas=(module.eta_minus, module.eta_plus), step_sizes=(module.step_min, module.step_max))
        prev = torch.zeros(1); trace = []
        for step in range(STEPS):
            loss_a = ((model_a(x) - y) ** 2).mean().reshape(1)
            new_state = module(loss_a, prev, list(model_a.named_parameters()))
            model_a.load_state_dict({k: v.detach() for k, v in new_state.items()})
            prev = loss_a.detach()
            opt.zero_grad(); ((model_b(x) - y) ** 2).mean().backward(); opt.step()
            trace.append(max(float((pa - pb).abs().max()) for pa, pb in zip(model_a.parameters(), model_b.parameters())))
        out.append("%.2e (step 20: %.2e)" % (trace[-1], trace[19]))
    print("%-32s max|dparam| vs torch.optim after 60 steps, 3 problems: %s" % (label, "; ".join(out)))
