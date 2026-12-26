"""Do the .pt files main.py loads correspond to the current .py sources?  And are .pt files tracked by git?"""
import importlib.util
import sys
from pathlib import Path

import torch

torch.set_num_threads(1)
OPT = Path("/home/user/learning-to-learn/computation_graphs/optimizers")
stale, same = [], 0
for py in sorted(OPT.glob("*_backprop.py")):
    spec = importlib.util.spec_from_file_location(py.stem, py)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    classes = [obj for obj in vars(module).values() if isinstance(obj, type) and issubclass(obj, torch.nn.Module)
               and obj.__module__ == module.__name__]
    scripted = torch.jit.script(classes[0]())
    loaded = torch.jit.load(str(py.with_suffix(".pt")))
    if scripted.code == loaded.code:
        same += 1
    else:
        stale.append(py.stem)
print("seed .pt files whose forward code equals the freshly scripted .py:", same, "of", same + len(stale))
print("stale:", stale)
