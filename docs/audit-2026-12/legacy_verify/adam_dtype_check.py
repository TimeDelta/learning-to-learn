"""Reviewer: adam seed vs torch.optim.Adam with float64 parameters, under process default dtype float32 and float64."""
import copy, sys, warnings
import torch, torch.nn as nn
warnings.filterwarnings("ignore"); torch.set_num_threads(1)
REPO = "/home/user/learning-to-learn"
for default in (torch.float32, torch.float64):
    torch.set_default_dtype(default)
    gen = torch.Generator().manual_seed(11)
    x = torch.randn(32, 3, generator=gen, dtype=torch.float64)
    y = torch.stack([torch.sin(x[:, 0] * 2.0) + 0.3 * x[:, 1], x[:, 2] ** 2 - 0.5], dim=1)
    torch.manual_seed(11)
    base = nn.Sequential(nn.Linear(3, 6), nn.Tanh(), nn.Linear(6, 2)).double()
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    module = torch.jit.load(REPO + "/computation_graphs/optimizers/adam_backprop.pt")
    opt = torch.optim.Adam(b.parameters(), lr=module.step_size, betas=(module.beta1, module.beta2), eps=module.eps)
    prev = torch.zeros(1, dtype=torch.float64); trace = []
    for step in range(60):
        la = ((a(x) - y) ** 2).mean().reshape(1)
        new = module(la, prev, list(a.named_parameters()))
        a.load_state_dict({k: v.detach() for k, v in new.items()}); prev = la.detach()
        opt.zero_grad(); ((b(x) - y) ** 2).mean().backward(); opt.step()
        trace.append(max(float((pa - pb).abs().max()) for pa, pb in zip(a.parameters(), b.parameters())))
    print("default dtype %-13s parameter dtype %s: max|dparam| step1=%.2e step60=%.2e" % (default, next(a.parameters()).dtype, trace[0], trace[-1]))
