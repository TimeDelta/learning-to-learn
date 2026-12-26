"""Re-save any of the auditor's checkpoints (including ones with the auditor's prototype classes, which need the
auditor's common.py on the path to unpickle) in the verifier's format, so that the verifier's own diagnosis can be
applied to the auditor's trained weights. No training happens here."""
import sys

import torch

from vcommon import neat_config, register_update_rule_vocabulary, seeds

register_update_rule_vocabulary()
state = torch.load(sys.argv[1], weights_only=False)
print("flags:", state["flags"], "| epochs:", state["epochs_done"], "| names:", state["names"], "| args:", state["args"])
config = neat_config()
names, rules = seeds(config)
chosen = [rules[names.index(n)] for n in state["names"]]
codes = state.get("codes") if state["flags"].get("oracle_latent") else None
torch.save({"model": state["model"], "train_rules": chosen, "names": list(state["names"]), "codes": codes,
            "epoch": state["epochs_done"], "steps": None,
            "auditor_flags": {k: bool(v) for k, v in state["flags"].items()
                              if k in ("gdn_identity", "oracle_latent", "name_conditioned_values", "positional_structure")}},
           sys.argv[2])
