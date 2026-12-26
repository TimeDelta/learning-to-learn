"""Finding 7(b), proposed remedy: when does the attribute vocabulary grow (and replace its embedding Parameter)?"""
import torch

from vcommon import elg, genome_to_graph_data, set_seed

items = torch.load("/tmp/claude-0/s/053510900313/scratchpad/audit/vaestatic_verify/out/rules.pt", weights_only=False)["by_seed_order"]
graphs = [genome_to_graph_data(i["genome"]) for i in items]
set_seed(0)
model, trainer = elg.build_vae(16, 1e-3)
vocab = model.shared_attr_vocab


def state(label):
    weight = vocab.embedding.weight
    held = any(p is weight for g in trainer.optimizer.param_groups for p in g["params"])
    print("%-34s rows %2d | held by Adam %-5s | names %s" % (label, weight.size(0), held, list(vocab.name_to_index)))


state("after build_vae")
trainer.add_data(graphs, [i["fitness"] for i in items], invalid_flags=[not i["valid"] for i in items])
state("after add_data (ten rules)")
step = {"n": 0}
original_step = trainer.optimizer.step


def counting_step(*a, **k):
    step["n"] += 1
    out = original_step(*a, **k)
    if step["n"] <= 3:
        state("after optimizer step %d" % step["n"])
    return out


trainer.optimizer.step = counting_step
trainer.train(epochs=3, batch_size=16, kl_weight=0.01, verbose=False)
