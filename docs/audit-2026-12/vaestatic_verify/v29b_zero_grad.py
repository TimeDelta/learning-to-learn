"""Finding 7(b): is the gradient of the replaced vocabulary embedding left untouched by optimizer.zero_grad()?"""
import torch

from vcommon import elg, genome_to_graph_data, set_seed

items = torch.load("/tmp/claude-0/s/053510900313/scratchpad/audit/vaestatic_verify/out/rules.pt", weights_only=False)["by_seed_order"]
items = [i for n in ("sgd", "sign_sgd", "momentum") for i in items if i["name"] == n]
graphs = [genome_to_graph_data(i["genome"]) for i in items]
set_seed(0)
model, trainer = elg.build_vae(16, 1e-3)
trainer.add_data(graphs, [i["fitness"] for i in items], invalid_flags=[not i["valid"] for i in items])
log = []
original_zero = trainer.optimizer.zero_grad
original_clip = trainer._clip_gradients
state = {"after_zero": None, "id": None}


def zero_grad(*a, **k):
    weight = model.shared_attr_vocab.embedding.weight
    before = None if weight.grad is None else weight.grad.clone()
    out = original_zero(*a, **k)
    after = None if weight.grad is None else weight.grad.clone()
    state["after_zero"], state["id"] = after, id(weight)
    log.append(("zero_grad", id(weight), None if before is None else before.norm().item(), None if after is None else after.norm().item(),
                None if before is None or after is None else bool(torch.equal(before, after))))
    return out


def clip():
    weight = model.shared_attr_vocab.embedding.weight
    grad = weight.grad
    same_param = state["id"] == id(weight)
    carried = state["after_zero"]
    # if the gradient is accumulated, this step's own gradient is grad - carried
    own = None if grad is None else (grad - carried if (carried is not None and same_param and carried.shape == grad.shape) else grad)
    log.append(("backward", id(weight), None if grad is None else grad.norm().item(), None if own is None else own.norm().item(), same_param))
    return original_clip()


trainer.optimizer.zero_grad = zero_grad
trainer._clip_gradients = clip
trainer.train(epochs=14, batch_size=1, kl_weight=0.01, verbose=False)
ids = []
for row in log:
    if row[1] not in ids:
        ids.append(row[1])
step = 0
for row in log:
    if row[0] == "zero_grad":
        step += 1
        if step in (1, 2, 3, 4, 5, 10, 20, 30, 40):
            print("step %2d zero_grad | embedding object #%d | grad norm before %s after %s | unchanged by zero_grad: %s"
                  % (step, ids.index(row[1]), row[2] if row[2] is None else round(row[2], 5), row[3] if row[3] is None else round(row[3], 5), row[4]))
    elif step in (1, 2, 3, 4, 5, 10, 20, 30, 40):
        print("step %2d backward  | embedding object #%d | accumulated grad norm %.5f | this step's own gradient norm %.5f | same Parameter as at zero_grad: %s"
              % (step, ids.index(row[1]), row[2] or 0.0, row[3] or 0.0, row[4]))
unchanged = [row[4] for row in log if row[0] == "zero_grad" and row[4] is not None]
print("zero_grad calls with an existing embedding gradient: %d | left unchanged: %d" % (len(unchanged), sum(unchanged)))
