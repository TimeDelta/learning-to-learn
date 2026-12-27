"""Reviewer: run scripts/visualize_final_population.py with torch.load(weights_only=False) on a snapshot my own run wrote."""
import functools, runpy, sys
REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
import torch
_orig = torch.load
torch.load = functools.partial(_orig, weights_only=False)
sys.argv = [REPO + "/scripts/visualize_final_population.py"] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
