"""Verifier's shared helpers (independent of the auditor's common.py). cwd must be the repository."""
import os
import sys

REPO = "/home/user/learning-to-learn"
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
import random

import numpy as np
import torch

torch.set_num_threads(1)
import neat

import evolve_update_rules as eur
import update_rule_graph as urg


def new_config(path=os.path.join(REPO, "neat-config-update-rules")):
    return neat.Config(urg.UpdateRuleGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation, path)


def seed_like_main(run):
    random.seed(run)
    np.random.seed(run)
    torch.manual_seed(run)


def problems_like_main(run, meta=8, held=40):
    return eur.make_problems(meta, random_seed=1_000 + run), eur.make_problems(held, random_seed=2_000_000 + run)


def gm(logs):
    return float(np.exp(np.mean(logs)))
