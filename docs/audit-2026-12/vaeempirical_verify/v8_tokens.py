"""Finding 3 in real training: how many attribute tokens get a loss per optimizer step (three seeds, script defaults),
for the repo decoder and for the proposed change (attribute decoding moved into the per-graph loop).

usage: v8_tokens.py <repo|p3|p1p2p3> [epochs]
"""
import sys

from vcommon import *  # noqa: F401,F403

variant = sys.argv[1]
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 200
patches = {"repo": (), "p3": ("p3",), "p1p2p3": ("p1", "p2", "p3")}[variant]
names = ["sgd", "sign_sgd", "momentum"]
seed_all(0)
cfg, seeds, names, genomes, graphs, fitness = seed_data(names)
module = ssc_variant(*patches)
seed_all(0)
model, trainer = build_vae(module, 16, 1e-3)
trainer.add_data(graphs, fitness)
records = []
real_forward = model.decoder.forward


def recording_forward(*args, **kwargs):
    out = real_forward(*args, **kwargs)
    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict) and model.decoder.training:
        aux = out[1]
        records.append(dict(graphs=len(out[0]), name_tokens=int(aux.get("attribute_tokens", 0) or 0), value_tokens=int(aux.get("attr_value_tokens", 0) or 0),
                            skips=int(aux.get("attr_type_mismatch_skips", 0) or 0), type_tokens=int(aux.get("node_type_tokens", 0) or 0),
                            last_nodes=len(out[0][-1]["node_attributes"]) if out[0] else None))
    return out


model.decoder.forward = recording_forward
terms = {}
trainer.set_progress_callback(lambda **kwargs: terms.__setitem__(kwargs["epoch"], [round(v, 4) for v in kwargs["loss_terms"].values()][:4]))
start = time.process_time()
trainer.train(epochs=epochs, batch_size=16, kl_weight=0.01, fitness_weight=1.5, min_active_dims=5, verbose=False)
cpu = time.process_time() - start
expected_names = 115
name_tokens = [r["name_tokens"] for r in records]
print(f"{variant}: {len(records)} teacher-forced decoder calls in {epochs} epochs ({cpu:.0f} CPU s, {cpu / max(1, len(records)):.2f} s per step);"
      f" graphs returned per call {sorted(set(r['graphs'] for r in records))}")
print(f"  attribute-name tokens that received a loss per step (of {expected_names} in the batch): min {min(name_tokens)}, median {sorted(name_tokens)[len(name_tokens) // 2]}, max {max(name_tokens)};"
      f" mean over all steps {sum(name_tokens) / len(name_tokens):.1f}; last 50 steps: min {min(name_tokens[-50:])}, max {max(name_tokens[-50:])}, mean {sum(name_tokens[-50:]) / 50:.1f}")
print(f"  share of the batch's attribute tokens supervised over the whole run: {sum(name_tokens) / (expected_names * len(name_tokens)):.3f}; type-mismatch skips per step: mean {sum(r['skips'] for r in records) / len(records):.1f}")
print(f"  loss terms [adj, attr, kl*w, fit*w] at epoch 1 {terms.get(1)}, 100 {terms.get(100)}, {epochs} {terms.get(epochs)}")
totals, per_graph = evaluate(module, model, names, graphs, genomes, cfg.genome_config, samples=10)
show_totals(totals, f"after {epochs} epochs")
