"""Reviewer: emulate proposed change (3) of legacy-7 from outside: call reporters.post_evaluate after eval_genomes.
Stops the run right after the generation-0 evaluation. usage: post_eval_main.py SEED [main.py args]"""
import random, runpy, sys
import numpy as np, torch
REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
seed = int(sys.argv[1])
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
import population
GP = population.GuidedPopulation
_orig = GP.eval_genomes
def _eval(self, genomes, config, *a, **k):
    out = _orig(self, genomes, config, *a, **k)
    best = max(self.population.values(), key=self._fitness_value)
    self.reporters.post_evaluate(self.config, self.population, self.species, best)   # the proposed call
    print("[post-eval] post_evaluate called after generation %s evaluation" % self.generation, flush=True)
    raise SystemExit(0)
GP.eval_genomes = _eval
sys.argv = [REPO + "/main.py"] + sys.argv[2:]
runpy.run_path(REPO + "/main.py", run_name="__main__")
