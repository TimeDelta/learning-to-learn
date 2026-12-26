"""Re-save one of the auditor's unmodified-code checkpoints in the verifier's format (model + the seed rules it was
trained on), so that the verifier's own diagnosis can be applied to the auditor's trained model."""
import sys

import torch

from vcommon import neat_config, register_update_rule_vocabulary, seeds

register_update_rule_vocabulary()
state = torch.load(sys.argv[1], weights_only=False)
print("flags:", state["flags"], "| epochs:", state["epochs_done"], "| names:", state["names"])
assert not any(bool(v) for k, v in state["flags"].items() if k != "no_prune"), "only unmodified-code checkpoints"
config = neat_config()
names, rules = seeds(config)
chosen = [rules[names.index(n)] for n in state["names"]]
torch.save({"model": state["model"], "train_rules": chosen, "names": list(state["names"]), "codes": None,
            "epoch": state["epochs_done"], "steps": None}, sys.argv[2])
