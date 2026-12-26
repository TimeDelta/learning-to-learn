"""Train through OnlineTrainer.train exactly as scripts/evaluate_latent_guidance.py does (build_vae, add_data,
one train call, kl_weight 0.01) on a subset of the README's ten tuned training rules with their real fitness
targets. Optional verifier prototypes come from vpatch.py.

usage: v20_trainer_run.py OUT.pt --subset sgd,sign_sgd,momentum --epochs 1000 [--batch-size 16]
       [--oracle] [--no-prune] [--skip-gdn] [--name-values] [--positional] [--seed 0] [--log-every 100]
"""
import argparse
import time

import torch

import vpatch
from vcommon import SNAPSHOT_CALLS, elg, genome_to_graph_data, set_seed

parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("--rules", default="/tmp/claude-0/s/053510900313/scratchpad/audit/vaestatic_verify/out/rules.pt")
parser.add_argument("--subset", default="all")
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--oracle", action="store_true")
parser.add_argument("--no-prune", action="store_true")
parser.add_argument("--skip-gdn", action="store_true")
parser.add_argument("--name-values", action="store_true")
parser.add_argument("--positional", action="store_true")
parser.add_argument("--no-noise", action="store_true", help="train the decoder on the latent mean")
parser.add_argument("--residual-gdn", action="store_true", help="finding 2, change 2 as proposed (residual, deg^-0.5, self loops)")
parser.add_argument("--log-every", type=int, default=100)
parser.add_argument("--save-at", default="")
parser.add_argument("--resume", default=None, help="checkpoint written by this script; continues the same trainer")
args = parser.parse_args()

items = torch.load(args.rules, weights_only=False)["by_seed_order"]
if args.subset != "all":
    wanted = args.subset.split(",")
    items = [item for name in wanted for item in items if item["name"] == name]
names = [item["name"] for item in items]
rules = [item["genome"] for item in items]
graphs = [genome_to_graph_data(g) for g in rules]

set_seed(args.seed)
epoch_offset = 0
if args.resume:
    from vcommon import register_update_rule_vocabulary

    register_update_rule_vocabulary()
    previous = torch.load(args.resume, weights_only=False)
    trainer, codes = previous["trainer"], previous["codes"]
    model = trainer.model
    assert previous["names"] == names, (previous["names"], names)
    epoch_offset = previous["epoch"]
    # train() restarts its epoch counter at 1 while last_prune_epoch persists (finding 6, item 5). Shift it so that
    # the resumed call prunes at the epochs a single uninterrupted call would have used.
    trainer.last_prune_epoch -= previous["args"]["epochs"]
    set_seed(args.seed + epoch_offset)
else:
    model, trainer = elg.build_vae(16, 1e-3)
    trainer.add_data(graphs, [item["fitness"] for item in items], invalid_flags=[not item["valid"] for item in items])
    codes = None
    extra_parameters = []
    if args.skip_gdn:
        vpatch.skip_refinement(model)
    if args.residual_gdn:
        assert not args.skip_gdn
        vpatch.residual_refinement(model)
    if args.name_values:
        extra_parameters += vpatch.condition_values_on_name(model)
    if args.positional:
        extra_parameters += vpatch.positional_structure(model)
    if args.oracle:
        codes = 2.0 * torch.randn(len(graphs), 16, generator=torch.Generator().manual_seed(977))
        vpatch.oracle_latents(model, graphs, codes)
        assert args.batch_size == 1
    elif args.no_prune:
        model.__class__ = vpatch.NoPruneVAE
    if args.no_noise:
        assert not args.oracle and not args.no_prune
        model.__class__ = vpatch.MeanLatentVAE
    if extra_parameters:
        trainer.optimizer.add_param_group({"params": extra_parameters})

decoder = model.decoder
calls = []
history = list(previous["history"]) if args.resume else []
steps = {"n": previous["steps"] if args.resume else 0}


def record(_module, _inputs, output):
    if isinstance(output, tuple):
        calls.append({k: (float(v) if torch.is_tensor(v) else v) for k, v in output[1].items()})
        steps["n"] += 1


handle = decoder.register_forward_hook(record)
start = time.perf_counter()
save_at = {int(v) for v in args.save_at.split(",") if v}


def save(path, epoch):
    global handle
    handle.remove()
    callback, trainer.progress_callback = trainer.progress_callback, None
    vpatch.clear_transient_state(model)
    torch.save({"model": model, "trainer": trainer, "train_rules": rules, "names": names, "codes": codes, "epoch": epoch,
                "steps": steps["n"], "args": vars(args), "history": history}, path)
    trainer.progress_callback = callback
    handle = decoder.register_forward_hook(record)


def on_epoch(**info):
    summary = {}
    for call in calls:
        for key, value in call.items():
            summary[key] = summary.get(key, 0.0) + value
    calls.clear()
    mean = lambda loss, tokens: summary.get(loss, 0.0) / max(1.0, summary.get(tokens, 0.0))
    info = dict(info, epoch=info["epoch"] + epoch_offset)
    row = {
        "epoch": info["epoch"], "steps": steps["n"], "stop": mean("node_loss", "node_tokens"),
        "type": mean("node_type_loss", "node_type_tokens"), "edge": mean("edge_loss", "edge_tokens"),
        "name_tokens": summary.get("attribute_tokens", 0), "name_ce": mean("loss", "attribute_tokens"),
        "value_tokens": summary.get("attr_value_tokens", 0), "value_mse": mean("attr_value_loss", "attr_value_tokens"),
        "skips": summary.get("attr_type_mismatch_skips", 0), "dims": int(model.graph_latent_mask.sum().item()),
        "terms": dict(info["loss_terms"]), "seconds": time.perf_counter() - start,
    }
    history.append(row)
    if info["epoch"] % args.log_every == 0 or info["epoch"] == epoch_offset + 1:
        terms = row["terms"]
        print(
            "epoch %4d steps %5d | stop %.3f type %.3f edge %.3f | name tok %4d ce %.3f | value tok %4d mse %.3f | skips %3d"
            " | dims %2d | adj %.3f attr %.3f kl*b %.4f fit*w %.3f | %.0fs"
            % (row["epoch"], row["steps"], row["stop"], row["type"], row["edge"], row["name_tokens"], row["name_ce"],
               row["value_tokens"], row["value_mse"], row["skips"], row["dims"], terms["adjacency_recon"],
               terms["attribute_recon"], terms["graph_kl"], terms["fitness"], row["seconds"]),
            flush=True,
        )
    if info["epoch"] in save_at:
        save(args.out.replace(".pt", "_e%d.pt" % info["epoch"]), info["epoch"])
        model.train()


trainer.set_progress_callback(on_epoch)
trainer.train(epochs=args.epochs, batch_size=args.batch_size, kl_weight=0.01, verbose=False)
trainer.set_progress_callback(None)
save(args.out, args.epochs + epoch_offset)
handle.remove()
print("saved %s | %d epochs = %d optimizer steps in total; this process %.0f s | snapshot calls intercepted %d"
      % (args.out, args.epochs + epoch_offset, steps["n"], time.perf_counter() - start, len(SNAPSHOT_CALLS)), flush=True)
