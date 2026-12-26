"""Finding 7(b): the vocabulary embedding that replaced the one held by Adam is never zeroed. How large does its
accumulated gradient get relative to the global norm that OnlineTrainer._clip_gradients clips at 5.0?
Unmodified code, three smallest README training rules with real fitness targets, batch size 1."""
import sys

import torch

from vcommon import elg, genome_to_graph_data, set_seed

items = torch.load("/tmp/claude-0/s/053510900313/scratchpad/audit/vaestatic_verify/out/rules.pt", weights_only=False)["by_seed_order"]
items = [i for n in ("sgd", "sign_sgd", "momentum") for i in items if i["name"] == n]
graphs = [genome_to_graph_data(i["genome"]) for i in items]
epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 134
batch_size = int(sys.argv[2]) if len(sys.argv) > 2 else 1
set_seed(0)
model, trainer = elg.build_vae(16, 1e-3)
trainer.add_data(graphs, [i["fitness"] for i in items], invalid_flags=[not i["valid"] for i in items])
held_before = any(p is model.shared_attr_vocab.embedding.weight for g in trainer.optimizer.param_groups for p in g["params"])
rows_before = model.shared_attr_vocab.embedding.num_embeddings
step = {"n": 0}
report_at = {1, 2, 5, 10, 25, 50, 100, 150, 200, 300, 400, 600, 800, 1000}
original_clip = trainer._clip_gradients


def clip_with_report():
    step["n"] += 1
    weight = model.shared_attr_vocab.embedding.weight
    held = any(p is weight for g in trainer.optimizer.param_groups for p in g["params"])
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    total = torch.sqrt(sum(g.pow(2).sum() for g in grads)).item()
    stale = weight.grad.norm().item() if weight.grad is not None else 0.0
    without = max(total ** 2 - (0.0 if held else stale ** 2), 0.0) ** 0.5
    if step["n"] in report_at:
        factor = lambda n: min(1.0, 5.0 / (n + 1e-6))
        print("step %4d | embedding rows %2d held by optimizer %-5s | accumulated embedding grad norm %8.4f | global grad norm %8.3f "
              "(without the embedding %8.3f) | clip factor %.4f (would be %.4f)"
              % (step["n"], weight.size(0), held, stale, total, without, factor(total), factor(without)), flush=True)
    return original_clip()


trainer._clip_gradients = clip_with_report
initial = None
trainer.train(epochs=1, batch_size=batch_size, kl_weight=0.01, verbose=False)
initial = model.shared_attr_vocab.embedding.weight.detach().clone()
trainer.train(epochs=epochs - 1, batch_size=batch_size, kl_weight=0.01, verbose=False)
final = model.shared_attr_vocab.embedding.weight.detach()
print("embedding rows before training %d (held by Adam: %s) | after the first epoch %d | at the end %d | rows unchanged since the "
      "first epoch: %d of %d | steps %d"
      % (rows_before, held_before, initial.size(0), final.size(0),
         int((final[: initial.size(0)] == initial).all(dim=1).sum()), initial.size(0), step["n"]))
