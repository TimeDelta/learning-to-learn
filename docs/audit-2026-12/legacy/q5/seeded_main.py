"""Run the repository's main.py with fixed RNG seeds (main.py has no --seed option).

usage: python seeded_main.py SEED [main.py arguments...]
The working directory must hold `computation_graphs/` (symlink to the repository) and `neat-config`.
"""
import random
import runpy
import sys

import numpy as np
import torch

REPO = "/home/user/learning-to-learn"
seed = int(sys.argv[1])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(1)
sys.argv = [REPO + "/main.py"] + sys.argv[2:]
sys.path.insert(0, REPO)
runpy.run_path(REPO + "/main.py", run_name="__main__")
