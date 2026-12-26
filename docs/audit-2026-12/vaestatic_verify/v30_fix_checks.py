"""Scratch-copy checks of two proposed one-line changes: finding 7(a) (old = self.node_hidden_state_init) and
finding 6 change 1 (loss_adj = loss_adj / denom + extra_adj_loss). PYTHONPATH decides which module is imported."""
import torch
from torch_geometric.data import Batch

from vcommon import elg, genome_to_graph_data, set_seed, ssc

print("module in use:", ssc.__file__)
items = torch.load("/tmp/claude-0/s/053510900313/scratchpad/audit/vaestatic_verify/out/rules.pt", weights_only=False)["by_seed_order"]
three = [i for n in ("sgd", "sign_sgd", "momentum") for i in items if i["name"] == n]
graphs = [genome_to_graph_data(i["genome"]) for i in three]
set_seed(0)
model, trainer = elg.build_vae(16, 1e-3)
trainer.add_data(graphs, [i["fitness"] for i in three], invalid_flags=[not i["valid"] for i in three])

# --- finding 6, change 1: contribution of the stop and edge terms at batch 3
captured = {}
original = trainer._compute_reconstruction_losses


def capture(*args, **kwargs):
    out = original(*args, **kwargs)
    aux = kwargs.get("decoder_aux")
    if aux is None:
        aux = next((a for a in args if isinstance(a, dict) and "node_tokens" in a), None)
    captured["loss_adj"] = float(out[0])
    if aux:
        captured["stop"] = float(aux["node_loss"]) / max(1, aux["node_tokens"])
        captured["edge"] = float(aux["edge_loss"]) / max(1, aux["edge_tokens"])
    return out


trainer._compute_reconstruction_losses = capture
trainer.train(epochs=1, batch_size=16, kl_weight=0.01, verbose=False)
print("batch of 3 | mean stop BCE %.4f + mean edge BCE %.4f = %.4f | loss_adj returned %.4f"
      % (captured.get("stop", float("nan")), captured.get("edge", float("nan")), captured.get("stop", 0) + captured.get("edge", 0), captured["loss_adj"]))
trainer._compute_reconstruction_losses = original

# --- finding 7(a): prune one dimension, then resize
with torch.no_grad():
    model.log_alpha_g[3] = 2.0
model.prune_latent_dims(1)
print("active dims after one prune:", int(model.graph_latent_mask.sum()), "of", model.graph_latent_mask.numel())
try:
    trainer.resize_bottleneck()
    print("trainer.resize_bottleneck(): ok | encoder lin_mu out %d | decoder init in %d | mask %d | log_alpha %d | decoder.latent_dim %s | model attr latent dims: %s"
          % (model.graph_encoder.lin_mu.out_features, model.decoder.node_hidden_state_init.in_features, model.graph_latent_mask.numel(),
             model.log_alpha_g.numel(), model.decoder.latent_dim, getattr(model, "latent_dim", "n/a")))
except Exception as error:  # noqa: BLE001
    print("trainer.resize_bottleneck() raised %s: %s" % (type(error).__name__, error))
try:
    trainer.train(epochs=2, batch_size=16, kl_weight=0.01, verbose=False)
    print("two more epochs after the resize: ok | optimizer holds the new decoder layer:",
          any(p is model.decoder.node_hidden_state_init.weight for g in trainer.optimizer.param_groups for p in g["params"]))
    model.eval()
    mu, _ = model.encode(graphs[0].node_types, graphs[0].edge_index, [graphs[0].node_attributes],
                         torch.zeros(graphs[0].node_types.numel(), dtype=torch.long), num_graphs=1)
    with torch.no_grad():
        out = model.decode(mu * model.graph_latent_mask)
    out = out[0] if isinstance(out, tuple) else out
    print("decode after the resize: ok |", len(out), "graph | latent width", mu.shape[1])
except Exception as error:  # noqa: BLE001
    import traceback

    traceback.print_exc()
    print("after the resize: %s: %s" % (type(error).__name__, error))
