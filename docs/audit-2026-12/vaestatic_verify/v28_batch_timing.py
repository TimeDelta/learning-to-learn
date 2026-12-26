"""Finding 1, timing claim: CPU seconds per epoch of OnlineTrainer.train on the ten README training rules at
batch size 16 (1 optimizer step per epoch) and at batch size 1 (10 steps per epoch). Unmodified code, real fitness
targets, process CPU time so that other agents' load does not distort the comparison."""
import sys
import time

import torch

from vcommon import elg, genome_to_graph_data, set_seed, ssc

print("module in use:", ssc.__file__)

items = torch.load("/tmp/claude-0/s/053510900313/scratchpad/audit/vaestatic_verify/out/rules.pt", weights_only=False)["by_seed_order"]
graphs = [genome_to_graph_data(i["genome"]) for i in items]
epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
for batch_size in (16, 1, 16, 1):
    set_seed(0)
    model, trainer = elg.build_vae(16, 1e-3)
    trainer.add_data(graphs, [i["fitness"] for i in items], invalid_flags=[not i["valid"] for i in items])
    steps = {"n": 0}
    original_step = trainer.optimizer.step

    def counting_step(*a, **k):
        steps["n"] += 1
        return original_step(*a, **k)

    trainer.optimizer.step = counting_step
    tokens = {"name": 0, "value": 0, "calls": 0}
    original_forward = model.decoder.forward

    def counting_forward(*a, **k):
        out = original_forward(*a, **k)
        if isinstance(out, tuple) and isinstance(out[1], dict):
            tokens["name"] += int(out[1].get("attribute_tokens", 0) or 0)
            tokens["value"] += int(out[1].get("attribute_value_tokens", 0) or 0)
            tokens["calls"] += 1
            tokens["graphs"] = len(out[0])
        return out

    model.decoder.forward = counting_forward
    cpu, wall = time.process_time(), time.perf_counter()
    trainer.train(epochs=epochs, batch_size=batch_size, kl_weight=0.01, verbose=False)
    cpu, wall = time.process_time() - cpu, time.perf_counter() - wall
    print("batch size %2d | %d epochs | optimizer steps %3d | CPU %.1f s = %.2f s per epoch = %.2f s per step | wall %.1f s"
          % (batch_size, epochs, steps["n"], cpu, cpu / epochs, cpu / max(1, steps["n"]), wall),
          "| attribute-name tokens per epoch %.0f | graphs returned by the last decoder call %s" % (tokens["name"] / epochs, tokens.get("graphs")), flush=True)
