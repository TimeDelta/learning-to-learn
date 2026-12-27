"""Reviewer: run the repository's main.py unchanged after seeding the three RNGs. usage: seed_only_main.py SEED [main.py args]"""
import random, runpy, sys
import numpy as np, torch
REPO = "/home/user/learning-to-learn"
seed = int(sys.argv[1])
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
sys.path.insert(0, REPO)
sys.argv = [REPO + "/main.py"] + sys.argv[2:]
runpy.run_path(REPO + "/main.py", run_name="__main__")
