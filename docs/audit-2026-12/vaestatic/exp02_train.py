"""Exp 02: train the VAE as scripts/evaluate_latent_guidance.py does (build_vae, one trainer.train call) on the
ten seed rules and save a checkpoint. Optional interventions are applied by monkeypatching only.

usage: exp02_train.py OUT.pt --epochs 100 [--batch-size 16] [--resume IN.pt] [--subset 0,1,2]
       [--no-noise] [--gdn-identity] [--kl-weight 0.01] [--lr 1e-3] [--no-prune]
"""
import argparse
import time

import torch

from common import (
    add_rules,
    build,
    install_interventions,
    make_config,
    remove_interventions,
    seed_everything,
    seed_rules,
)
from update_rule_vae_bridge import genome_to_graph_data

parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--resume", default=None)
parser.add_argument("--subset", default=None)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--kl-weight", type=float, default=0.01)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--no-noise", action="store_true", help="decode from the latent mean during training")
parser.add_argument("--gdn-identity", action="store_true", help="skip the GraphDeconvNet refinement")
parser.add_argument("--no-prune", action="store_true", help="never prune latent dimensions")
parser.add_argument("--oracle-latent", action="store_true", help="fixed distinct code per graph instead of the encoder")
parser.add_argument("--fitness-weight", type=float, default=1.5)
parser.add_argument("--per-graph-decode", action="store_true", help="emulate the attribute block inside the per-graph loop")
parser.add_argument("--name-conditioned-values", action="store_true", help="prototype: condition attribute values on the attribute name")
parser.add_argument("--positional-structure", action="store_true", help="prototype: step-index input for the node GRU, source-node embedding input for the edge GRU")
parser.add_argument("--log-every", type=int, default=20)
args = parser.parse_args()

seed_everything(args.seed)
config = make_config()
names, rules = seed_rules(config)
if args.subset:
    keep = [int(x) for x in args.subset.split(",")]
    names, rules = [names[i] for i in keep], [rules[i] for i in keep]

if args.resume:
    state = torch.load(args.resume, weights_only=False)
    model, trainer, log = state["model"], state["trainer"], state["log"]
    epochs_done = state["epochs_done"]
    # train() restarts its local epoch counter at 1 but keeps trainer.last_prune_epoch; shift it so the
    # "epochs since last prune" test behaves as in one uninterrupted call.
    trainer.last_prune_epoch -= state["epochs_this_call"]
else:
    model, trainer = build(learning_rate=args.lr)
    add_rules(trainer, rules)
    log, epochs_done = [], 0

flags = {
    "no_noise": args.no_noise,
    "gdn_identity": args.gdn_identity,
    "no_prune": args.no_prune,
    "oracle_latent": args.oracle_latent,
    "per_graph_decode": args.per_graph_decode,
    "name_conditioned_values": args.name_conditioned_values,
    "positional_structure": args.positional_structure,
}
graphs = [genome_to_graph_data(g) for g in rules]
codes = torch.Generator().manual_seed(1234)
codes = torch.randn(len(graphs), model.graph_latent_mask.numel(), generator=codes) * 2.0
if args.resume and state.get("codes") is not None:
    codes = state["codes"]
install_interventions(model, flags, graphs, codes, trainer)

decoder = model.decoder
original_forward = decoder.forward  # bound original, or the per-graph emulation
calls = []


def recording_forward(*a, **k):
    out = original_forward(*a, **k)
    if isinstance(out, tuple):
        calls.append({key: (float(v) if torch.is_tensor(v) else v) for key, v in out[1].items()})
    return out


decoder.forward = recording_forward
start = time.perf_counter()


def on_epoch(**info):
    summary = {}
    for call in calls:
        for key, value in call.items():
            summary[key] = summary.get(key, 0.0) + value
    calls.clear()
    summary["loss_terms"] = dict(info["loss_terms"])
    summary["active_dims"] = int(model.graph_latent_mask.sum().item())
    log.append(summary)
    done = epochs_done + info["epoch"]
    if done % args.log_every == 0 or info["epoch"] == 1:
        tok = lambda name: int(summary.get(name, 0))
        per = lambda loss, tokens: (summary.get(loss, 0.0) / max(1.0, summary.get(tokens, 0.0)))
        terms = summary["loss_terms"]
        print(
            "epoch %3d | stop_bce %.3f type_ce %.3f edge_bce %.3f | attr-name tok %4d ce %.3f | value tok %4d mse %.3f"
            " | type-mismatch skips %3d | active dims %2d | adj %.3f attr %.3f kl*b %.4f fit %.3f | %.0fs"
            % (
                done,
                per("node_loss", "node_tokens"),
                per("node_type_loss", "node_type_tokens"),
                per("edge_loss", "edge_tokens"),
                tok("attribute_tokens"),
                per("loss", "attribute_tokens"),
                tok("attr_value_tokens"),
                per("attr_value_loss", "attr_value_tokens"),
                tok("attr_type_mismatch_skips"),
                summary["active_dims"],
                terms["adjacency_recon"],
                terms["attribute_recon"],
                terms["graph_kl"],
                terms["fitness"],
                time.perf_counter() - start,
            ),
            flush=True,
        )


trainer.set_progress_callback(on_epoch)
trainer.train(
    epochs=args.epochs,
    batch_size=args.batch_size,
    kl_weight=args.kl_weight,
    fitness_weight=args.fitness_weight,
    verbose=False,
)
trainer.set_progress_callback(None)

remove_interventions(model)
torch.save(
    {
        "model": model,
        "trainer": trainer,
        "log": log,
        "epochs_done": epochs_done + args.epochs,
        "epochs_this_call": args.epochs,
        "names": names,
        "args": vars(args),
        "flags": flags,
        "codes": codes,
    },
    args.out,
)
print("saved", args.out, "after", epochs_done + args.epochs, "epochs; seconds", round(time.perf_counter() - start, 1))
