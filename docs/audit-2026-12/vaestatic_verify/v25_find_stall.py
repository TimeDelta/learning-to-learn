"""Replay the sampled decodes of v23 (same seed and order) with a time limit around every decode and report the
state of the decoder when one does not return."""
import signal
import sys
import time

import torch

import vpatch  # noqa: F401
from vcommon import decode_row, genome_to_graph_data, latent_means, register_update_rule_vocabulary, set_seed, ssc

set_seed(int(sys.argv[2]))
register_update_rule_vocabulary()
state = torch.load(sys.argv[1], weights_only=False)
model, rules, names = state["model"], state["train_rules"], state["names"]
graphs = [genome_to_graph_data(g) for g in rules]
means, _ = latent_means(model, graphs)
model.eval()
decoder = model.decoder
seen = {"name_calls": 0, "argmax": []}
decoder.attr_name_rnn.register_forward_hook(lambda *a: seen.__setitem__("name_calls", seen["name_calls"] + 1))
original_mask = ssc.GraphDecoder._mask_logits_for_type


def recording_mask(self, node_type_idx, logits):
    masked = original_mask(self, node_type_idx, logits)
    seen["last"] = (node_type_idx, [round(float(v), 2) if v > -1e30 else "masked" for v in masked.tolist()])
    return masked


ssc.GraphDecoder._mask_logits_for_type = recording_mask


class TooSlow(Exception):
    pass


def alarm(_s, _f):
    raise TooSlow()


signal.signal(signal.SIGALRM, alarm)
stalls = 0
for name, latent in zip(names, means):
    for draw in range(int(sys.argv[3])):
        seen["name_calls"] = 0
        signal.alarm(6)
        try:
            decode_row(model, latent)
            signal.alarm(0)
        except TooSlow:
            stalls += 1
            node_type_idx, logits = seen["last"]
            import genes
            type_name = genes.NODE_TYPE_OPTIONS[node_type_idx] if node_type_idx is not None and node_type_idx < len(genes.NODE_TYPE_OPTIONS) else None
            print("STALL: rule %s draw %d | name-GRU calls in 6 s: %d | node type index %s (%s) | canonical attribute names for that type: %s"
                  % (name, draw, seen["name_calls"], node_type_idx, type_name, list(genes.canonical_attribute_names_for_kind(type_name)) if type_name else None), flush=True)
            print("       masked name logits at the last step, by vocabulary index %s: %s" % (list(model.shared_attr_vocab.name_to_index), logits), flush=True)
            if stalls >= 3:
                raise SystemExit
print("no further stalls")
