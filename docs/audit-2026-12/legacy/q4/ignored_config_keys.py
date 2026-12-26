"""Which [GuidedPopulation] keys of neat-config reach GuidedPopulation?"""
import configparser
import logging
import sys
import warnings

REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/scripts")
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
import torch

torch.set_num_threads(1)
import main  # noqa: E402
from diagnose_offspring_validity import build_population  # noqa: E402

parser = configparser.ConfigParser()
parser.read("neat-config")
file_keys = dict(parser["GuidedPopulation"])
loaded_names = [field if isinstance(field, str) else field[0] for field in main.GUIDED_POPULATION_FIELDS]
print("keys in [GuidedPopulation] of neat-config:", len(file_keys))
print("keys main.load_guided_population_overrides knows:", len(loaded_names), loaded_names)
overrides = main.load_guided_population_overrides("neat-config")
print("overrides returned:", overrides)
population, config = build_population("neat-config")
attr_of = {
    "guided_debug_dump_enabled": "guided_debug_dump_enabled",
    "guided_invalid_viz_enabled": "guided_invalid_viz_enabled",
    "guided_invalid_viz_limit": "guided_invalid_viz_limit",
    "teacher_force_epochs": "teacher_force_epochs_base",
    "teacher_force_epochs_max": "teacher_force_epochs_max",
    "teacher_force_weight": "teacher_force_weight_base",
    "teacher_force_weight_max": "teacher_force_weight_max",
    "teacher_force_verbose": "teacher_force_verbose",
    "trainer_dataset_max_samples": None,
    "trainer_dataset_valid_ratio": None,
    "trainer_seed_generations": None,
}
print("\nkey                              value in neat-config          on neat.Config        value GuidedPopulation uses")
for key, raw in file_keys.items():
    if key in loaded_names:
        continue
    attribute = attr_of.get(key)
    used = getattr(population, attribute, "<no such attribute>") if attribute else "?"
    if attribute is None:
        trainer = population.trainer
        candidates = {name: getattr(trainer, name) for name in dir(trainer)
                      if any(part in name for part in ("max_samples", "valid_ratio", "seed_generations")) and not callable(getattr(trainer, name))}
        used = candidates
    print("%-32s %-29s %-21s %s" % (key, raw[:28], getattr(config, key, "<not set>"), used))
