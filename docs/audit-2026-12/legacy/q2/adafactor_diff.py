import difflib, importlib.util, torch
from pathlib import Path
py = Path("/home/user/learning-to-learn/computation_graphs/optimizers/adafactor_backprop.py")
spec = importlib.util.spec_from_file_location(py.stem, py); module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
classes = [o for o in vars(module).values() if isinstance(o, type) and issubclass(o, torch.nn.Module) and o.__module__ == module.__name__]
print([c.__name__ for c in classes])
a = torch.jit.script(classes[0]()).code.splitlines(); b = torch.jit.load(str(py.with_suffix(".pt"))).code.splitlines()
d = list(difflib.unified_diff(a, b, "scripted_from_py", "loaded_pt", lineterm="", n=0))
print(len(a), len(b), len(d)); print("\n".join(x[:160] for x in d[:24]))
