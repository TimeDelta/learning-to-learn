"""Which repository modules does the update-rule path import?  (run with cwd = repository root)"""
import importlib
import os
import sys

REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/scripts")
import torch  # noqa: E402

torch.set_num_threads(1)
for name in ("update_rule_graph", "evolve_update_rules", "update_rule_vae_bridge", "search_space_compression",
             "evaluate_latent_guidance"):
    before = set(sys.modules)
    importlib.import_module(name)
    new = sorted(m for m in set(sys.modules) - before
                 if getattr(sys.modules[m], "__file__", None) and sys.modules[m].__file__.startswith(REPO + "/"))
    print(f"import {name:26s} -> newly loaded repository modules: {new}")
repo_modules = sorted(m for m in sys.modules
                      if getattr(sys.modules[m], "__file__", None) and sys.modules[m].__file__.startswith(REPO + "/"))
print("all repository modules loaded by the update-rule path:", repo_modules)
legacy = ["population", "reproduction", "main", "genome", "graph_builder", "graph_ir", "loop_blocks",
          "torchscript_utils", "attributes", "genes", "novelty", "relative_rank_stagnation", "population_visualizer"]
print("legacy modules among them:", [m for m in legacy if m in sys.modules])
print("torch.jit.script referenced by loaded repo modules:",
      [m for m in repo_modules if "torch.jit" in open(sys.modules[m].__file__).read()])
