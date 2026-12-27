"""Run scripts/visualize_final_population.py with torch.load(weights_only=False) to see whether anything else fails."""
import functools
import runpy
import sys

import torch

REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
torch.set_num_threads(1)
_orig = torch.load
torch.load = functools.partial(_orig, weights_only=False)
sys.argv = [REPO + "/scripts/visualize_final_population.py"] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
