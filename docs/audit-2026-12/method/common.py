"""Shared helpers for the method audit scripts. Run with cwd=/home/user/learning-to-learn."""
import os
import sys

sys.path.insert(0, "/home/user/learning-to-learn")
import random

import neat
import numpy as np
import torch

torch.set_num_threads(1)

import evolve_update_rules as eur
from update_rule_graph import UpdateRuleGenome

REPO = "/home/user/learning-to-learn"
SCRATCH = os.path.dirname(os.path.abspath(__file__))


def make_config(config_file=os.path.join(REPO, "neat-config-update-rules")):
    return neat.Config(
        UpdateRuleGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_file,
    )


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
