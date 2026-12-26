"""README setting, real pipeline: the lines of scripts/evaluate_latent_guidance.main() up to and including
trainer.train(), with --rules 12 (10 training rules) and --epochs 200, real scores as fitness targets.
Only instrumentation is added (a forward hook on the decoder, a wrapper that records prune events).

usage: v10_readme_run.py OUT_PREFIX [--rules 12] [--epochs 200] [--batch-size 16]
"""
import argparse
import json
import random
import time

import numpy as np
import torch

from vcommon import SNAPSHOT_CALLS, elg, genome_to_graph_data, latent_means, neat, ssc
from evolve_update_rules import make_problems, tune_seed_learning_rates
from update_rule_graph import UpdateRuleGenome

parser = argparse.ArgumentParser()
parser.add_argument("out_prefix")
parser.add_argument("--rules", type=int, default=12)
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--checkpoints", default="100,200")
args = parser.parse_args()
checkpoints = {int(v) for v in args.checkpoints.split(",") if v}

# --- evaluate_latent_guidance.main(), lines 266-297 ---
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
config = neat.Config(
    UpdateRuleGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation,
    "/home/user/learning-to-learn/neat-config-update-rules",
)
problems = make_problems(8, random_seed=0)
tuned_seeds, _ = tune_seed_learning_rates(config.genome_config, problems, 30)
start = time.perf_counter()
rules, scores = elg.build_scored_rules(config, tuned_seeds, problems, 30, args.rules, 4)
print("scored %d rules in %.1f s (%d valid)" % (len(rules), time.perf_counter() - start, sum(s.valid for s in scores)), flush=True)
order = list(range(len(rules)))
random.shuffle(order)
test_size = max(1, len(order) // 5)
test_indices, train_indices = order[:test_size], order[test_size:]
train_rules = [rules[i] for i in train_indices]
test_rules = [rules[i] for i in test_indices]
train_scores = [scores[i] for i in train_indices]
names = [getattr(g, "seed_name", None) or "mutant_%d" % g.key for g in train_rules]
print("training rules:", names, "| test rules:", [getattr(g, "seed_name", None) or "mutant_%d" % g.key for g in test_rules], flush=True)

model, trainer = elg.build_vae(16, 1e-3)
embedding_before = model.shared_attr_vocab.embedding.weight
held_before = any(p is embedding_before for group in trainer.optimizer.param_groups for p in group["params"])
graphs = [genome_to_graph_data(g) for g in train_rules]
fitness = [elg.fitness_dictionary(g, s) for g, s in zip(train_rules, train_scores)]
print("fitness targets:", [[round(v, 3) for v in d.values()] for d in fitness], flush=True)
print("graph sizes (nodes, edges):", [(int(g.node_types.numel()), int(g.edge_index.size(1))) for g in graphs], flush=True)
trainer.add_data(graphs, fitness, invalid_flags=[not s.valid for s in train_scores])
print("trainer dataset: %d valid + %d invalid samples -> %d optimizer step(s) per epoch at batch size %d"
      % (len(trainer.dataset), len(trainer.invalid_dataset),
         -(-(len(trainer.dataset) + len(trainer.invalid_dataset)) // args.batch_size), args.batch_size), flush=True)

# --- instrumentation ---
decoder = model.decoder
calls, log, prunes = [], [], []
steps = {"n": 0}


def record(_module, _inputs, output):
    if isinstance(output, tuple):
        calls.append({k: (float(v) if torch.is_tensor(v) else v) for k, v in output[1].items()})
        steps["n"] += 1


def per_dimension_kl():
    was_training = model.training
    model.eval()
    mus, logvars = [], []
    with torch.no_grad():
        for graph in graphs:
            batch_vector = torch.zeros(graph.node_types.numel(), dtype=torch.long)
            mu, logvar = model.encode(graph.node_types, graph.edge_index, [graph.node_attributes], batch_vector, num_graphs=1)
            mus.append(mu[0])
            logvars.append(ssc._sanitize_logvar(logvar[0]))
        mu, logvar = torch.stack(mus), torch.stack(logvars)
        log_alpha = ssc._sanitize_log_alpha(model.log_alpha_g.detach())
        kl = 0.5 * (-log_alpha - logvar + torch.exp(log_alpha) * (torch.exp(logvar) + mu.pow(2)) - 1)
    model.train(was_training)
    return kl.mean(dim=0), mu, logvar


original_prune = model.prune_latent_dims


def recording_prune(num_prune=1):
    before = model.graph_latent_mask.clone()
    kl, _mu, _logvar = per_dimension_kl()
    original_prune(num_prune=num_prune)
    removed = (before.bool() & ~model.graph_latent_mask.bool()).nonzero().view(-1).tolist()
    active = before.bool().nonzero().view(-1).tolist()
    ranked = sorted(active, key=lambda d: float(kl[d]))
    prunes.append({
        "epoch": len(log),
        "removed": removed,
        "kl_rank_of_removed_among_active(0=smallest)": [ranked.index(d) for d in removed],
        "active_before": len(active),
        "smallest_kl_dim": ranked[0],
        "log_alpha_removed": [round(float(model.log_alpha_g[d]), 4) for d in removed],
    })


def install():
    handle = decoder.register_forward_hook(record)
    model.prune_latent_dims = recording_prune
    return handle


def latent_statistics():
    means, sigmas = latent_means(model, graphs)
    model.train()
    active = model.graph_latent_mask.bool()
    distances = torch.cdist(means, means)
    off = distances[~torch.eye(len(graphs), dtype=torch.bool)]
    noise = sigmas[:, active].pow(2).sum(dim=1).sqrt()
    return {
        "active_dims": int(active.sum()),
        "pair_distance_min": float(off.min()), "pair_distance_median": float(off.median()), "pair_distance_max": float(off.max()),
        "noise_norm_mean": float(noise.mean()), "centroid_norm": float(means.mean(dim=0).norm()),
        "distance_matrix": [[round(float(v), 3) for v in row] for row in distances],
    }


handle = install()
latent_log = {0: latent_statistics()}
print("latent statistics before training:", {k: v for k, v in latent_log[0].items() if k != "distance_matrix"}, flush=True)
train_start = time.perf_counter()


def on_epoch(**info):
    global handle
    summary = {}
    for call in calls:
        for key, value in call.items():
            summary[key] = summary.get(key, 0.0) + value
    calls.clear()
    summary["loss_terms"] = dict(info["loss_terms"])
    summary["active_dims"] = int(model.graph_latent_mask.sum().item())
    summary["optimizer_steps_so_far"] = steps["n"]
    log.append(summary)
    epoch = info["epoch"]
    mean = lambda loss, tokens: summary.get(loss, 0.0) / max(1.0, summary.get(tokens, 0.0))
    if epoch % 10 == 0 or epoch == 1:
        terms = summary["loss_terms"]
        print(
            "epoch %3d steps %4d | stop %.3f type %.3f edge %.3f | name tok %4d ce %.3f | value tok %4d mse %.3f | skips %3d"
            " | dims %2d | adj %.3f attr %.3f kl*b %.4f fit*w %.3f total %.3f | %.0fs"
            % (epoch, steps["n"], mean("node_loss", "node_tokens"), mean("node_type_loss", "node_type_tokens"),
               mean("edge_loss", "edge_tokens"), summary.get("attribute_tokens", 0), mean("loss", "attribute_tokens"),
               summary.get("attr_value_tokens", 0), mean("attr_value_loss", "attr_value_tokens"),
               summary.get("attr_type_mismatch_skips", 0), summary["active_dims"], terms["adjacency_recon"],
               terms["attribute_recon"], terms["graph_kl"], terms["fitness"], info["total_loss"], time.perf_counter() - train_start),
            flush=True,
        )
    if epoch in checkpoints or epoch in (50, 150):
        latent_log[epoch] = latent_statistics()
        print("latent statistics at epoch %d:" % epoch, {k: v for k, v in latent_log[epoch].items() if k != "distance_matrix"}, flush=True)
    if epoch in checkpoints:
        handle.remove()
        model.__dict__.pop("prune_latent_dims", None)
        callback, trainer.progress_callback = trainer.progress_callback, None
        torch.save({"model": model, "train_rules": train_rules, "test_rules": test_rules, "names": names, "epoch": epoch},
                   "%s_e%d.pt" % (args.out_prefix, epoch))
        trainer.progress_callback = callback
        handle = install()
        model.train()


trainer.set_progress_callback(on_epoch)
# --- evaluate_latent_guidance.main(), line 299 ---
trainer.train(epochs=args.epochs, batch_size=args.batch_size, kl_weight=0.01, verbose=False)
training_seconds = time.perf_counter() - train_start
trainer.set_progress_callback(None)
handle.remove()
model.__dict__.pop("prune_latent_dims", None)
print("trained %d epochs = %d optimizer steps in %.0f s" % (args.epochs, steps["n"], training_seconds), flush=True)
print("prune events:", json.dumps(prunes), flush=True)
embedding_after = model.shared_attr_vocab.embedding.weight
held_after = any(p is embedding_after for group in trainer.optimizer.param_groups for p in group["params"])
print("attribute embedding: rows before %d held by optimizer %s | rows after %d same Parameter %s held by optimizer %s"
      % (embedding_before.shape[0], held_before, embedding_after.shape[0], embedding_after is embedding_before, held_after), flush=True)
print("vocabulary:", list(model.shared_attr_vocab.name_to_index), flush=True)

# --- the script's own reconstruction measurement on the training rules (sampled decode) ---
train_latents = elg.encode_rules(model, train_rules)
decoded, repair_counts = elg.decode_latents(model, train_latents, config.genome_config, first_genome_key=500_000)
from update_rule_vae_bridge import canonical_form

same = sum(1 for original, genome in zip(train_rules, decoded)
           if genome is not None and canonical_form(genome, weight_decimals=0)[0] is not None
           and elg._structure_only(genome) == elg._structure_only(original))
readable = [g for g in decoded if g is not None]
print("script metric on training rules: rules %d readable %d same_structure %d mean_repairs %s"
      % (len(train_rules), len(readable), same,
         None if not readable else round(float(np.mean([c for c in repair_counts if c is not None])), 2)), flush=True)
print("pin-debug snapshot calls intercepted:", len(SNAPSHOT_CALLS), flush=True)
with open(args.out_prefix + "_log.json", "w") as handle_file:
    json.dump({"log": log, "prunes": prunes, "latent": latent_log, "names": names, "training_seconds": training_seconds,
               "steps": steps["n"]}, handle_file, default=str)
