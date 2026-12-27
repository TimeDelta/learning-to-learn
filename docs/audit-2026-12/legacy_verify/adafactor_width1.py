"""Reviewer: does the adafactor seed fail on ManyLossMinimaModel when the task has one input feature?"""
import sys, warnings
warnings.filterwarnings("ignore")
REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
import torch
torch.set_num_threads(1)
from models import ManyLossMinimaModel
for width in (1, 2, 5):
    torch.manual_seed(0)
    opt = torch.jit.load(REPO + "/computation_graphs/optimizers/adafactor_backprop.pt")
    model = ManyLossMinimaModel(width)
    x = torch.randn(16, width); y = torch.randn(16, 1)
    msg = "ok"
    try:
        prev = torch.zeros(1)
        for step in range(3):
            loss = ((model(x) - y) ** 2).mean()
            new = opt(loss, prev, list(model.named_parameters()))
            with torch.no_grad():
                for n, p in model.named_parameters():
                    p.copy_(new[n])
            prev = loss.detach()
    except Exception as exc:  # noqa: BLE001
        msg = "step %d: %s" % (step, str(exc).strip().splitlines()[-1])
    print("input width %d, shapes %s -> %s" % (width, [tuple(p.shape) for _, p in model.named_parameters()], msg))
