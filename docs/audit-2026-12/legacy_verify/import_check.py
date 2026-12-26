"""Reviewer: which repository modules does the update-rule path load, and do any of them mention torch.jit?"""
import importlib, importlib.util, os, sys, warnings
warnings.filterwarnings("ignore")
REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
LEGACY = {"population", "reproduction", "main", "genome", "graph_builder", "graph_ir", "loop_blocks", "torchscript_utils",
          "population_visualizer", "debug_guided_offspring", "genes", "attributes", "novelty", "relative_rank_stagnation"}
for name in ("update_rule_graph", "evolve_update_rules", "update_rule_vae_bridge", "search_space_compression"):
    importlib.import_module(name)
spec = importlib.util.spec_from_file_location("evaluate_latent_guidance", REPO + "/scripts/evaluate_latent_guidance.py")
mod = importlib.util.module_from_spec(spec); sys.modules["evaluate_latent_guidance"] = mod; spec.loader.exec_module(mod)
repo_mods = {}
for name, m in list(sys.modules.items()):
    f = getattr(m, "__file__", None)
    if f and os.path.abspath(f).startswith(REPO + "/") and "site-packages" not in f and os.path.exists(f):
        repo_mods[name] = os.path.abspath(f)
print("repository modules loaded (%d): %s" % (len(repo_mods), sorted(repo_mods)))
print("legacy-set modules among them:", sorted(set(repo_mods) & LEGACY))
jit = []
for name, f in sorted(repo_mods.items()):
    src = open(f).read()
    if "torch.jit" in src or "jit." in src:
        jit.append((name, src.count("torch.jit"), src.count("jit.")))
print("loaded repository modules whose source contains 'torch.jit' (name, count 'torch.jit', count 'jit.'):", jit)
import torch
print("torch.jit submodules imported as a side effect is normal; torch", torch.__version__)
