"""Reviewer: which [GuidedPopulation] keys of neat-config reach the config object and the population?"""
import ast, configparser, logging, re, sys, warnings
REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
import neat, torch
torch.set_num_threads(1)
import main as legacy_main
from genome import OptimizerGenome
from population import GuidedPopulation
from relative_rank_stagnation import RelativeRankStagnation
from reproduction import GuidedReproduction

parser = configparser.ConfigParser(); parser.read("neat-config")
section = parser["GuidedPopulation"]
keys = list(section.keys())
print("[GuidedPopulation] keys in neat-config:", len(keys))
print("GUIDED_POPULATION_FIELDS:", len(legacy_main.GUIDED_POPULATION_FIELDS), sorted(legacy_main.GUIDED_POPULATION_FIELDS))
config = neat.Config(OptimizerGenome, GuidedReproduction, neat.DefaultSpeciesSet, RelativeRankStagnation, "neat-config")
overrides = legacy_main.load_guided_population_overrides("neat-config")
applied = []
for key in legacy_main.GUIDED_POPULATION_FIELDS:            # same loop as main.py:911-919
    value = overrides.get(key)
    if value is None and hasattr(config, "reproduction_config"):
        value = getattr(config.reproduction_config, key, None)
    if value is not None:
        setattr(config, key, value); applied.append(key)
setattr(config, "test_mode", True); setattr(config, "trainer_max_batch_size", 256)
print("keys set on config by main.py's loop:", len(applied), applied)
print("  of them present in the [GuidedPopulation] section:", [k for k in applied if k in keys])
pop = GuidedPopulation(config)
effective = {
    "guided_debug_dump_enabled": pop.guided_debug_dump_enabled,
    "guided_invalid_viz_enabled": pop.guided_invalid_viz_enabled,
    "guided_invalid_viz_limit": pop.guided_invalid_viz_limit,
    "teacher_force_epochs": pop.teacher_force_epochs_base,
    "teacher_force_epochs_max": pop.teacher_force_epochs_max,
    "teacher_force_weight": pop.teacher_force_weight_base,
    "teacher_force_weight_max": pop.teacher_force_weight_max,
    "teacher_force_verbose": pop.teacher_force_verbose,
    "trainer_dataset_max_samples": pop.trainer.dataset_max_samples,
    "trainer_dataset_valid_ratio": pop.trainer.dataset_valid_ratio,
    "trainer_seed_generations": getattr(pop.trainer, "dataset_seed_generations", getattr(pop.trainer, "seed_generations", "?")),
}
ignored = [k for k in keys if not hasattr(config, k)]
print("keys of the section NOT set on config:", len(ignored))
for k in ignored:
    raw = section.get(k)
    caster_ok = ""
    if "#" in raw:
        try: int(raw); caster_ok = "int() ok"
        except ValueError: caster_ok = "int(raw) raises ValueError"
        try: float(raw)
        except ValueError: caster_ok += "; float(raw) raises ValueError"
    print("   %-30s raw=%-62r effective=%-6r %s" % (k, raw, effective.get(k, "?"), caster_ok))
print("trainer attributes:", {a: getattr(pop.trainer, a) for a in dir(pop.trainer) if a.startswith("dataset_") and not callable(getattr(pop.trainer, a))})

# names read through getattr(config, "...", default) in population.py and reproduction.py
names = set()
per_file = {}
for fname in ("population.py", "reproduction.py"):
    src = open(REPO + "/" + fname).read()
    tree = ast.parse(src)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            tgt = node.args[0]
            tgt_src = ast.unparse(tgt)
            if isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str) and tgt_src in ("config", "self.config", "cfg", "self.reproduction_config", "config.reproduction_config"):
                found.add(node.args[1].value)
    per_file[fname] = found; names |= found
print("distinct names read by getattr(<config>, name[, default]):", {k: len(v) for k, v in per_file.items()}, "union:", len(names))
settable = set(legacy_main.GUIDED_POPULATION_FIELDS) | {"test_mode", "max_evaluation_steps", "trainer_max_batch_size"}
print("names main.py sets on config (7 fields + test_mode, max_evaluation_steps, trainer_max_batch_size):", len(settable), "; of them read by the two modules:", len(settable & names), sorted(settable & names))
print("guided_start_generation / guided_max_fraction on reproduction_config:", hasattr(config.reproduction_config, "guided_start_generation"), hasattr(config.reproduction_config, "guided_max_fraction"),
      "| reproduction object values:", pop.reproduction.guided_start_generation if hasattr(pop.reproduction, "guided_start_generation") else "?", getattr(pop.reproduction, "guided_max_fraction", "?"))
