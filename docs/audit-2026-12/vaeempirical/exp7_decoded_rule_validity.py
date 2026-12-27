"""Is the rule decoded from a structurally perfect memorization of the SGD seed a valid optimizer?
Unpatched decoder vs decoder with the two in-process patches (same settings, 300 steps)."""
from harness import *  # noqa: F401,F403
from harness import run
from update_rule_graph import describe_update_rule

problems = elg.make_problems(8, random_seed=0)
for label, patches in (("sgd1_nopatch_300", ()), ("sgd1_valuefix_nogdn_300", ("name_conditioned_values", "no_gdn"))):
    result, model = run(label, ["sgd"], epochs=300, batch_size=1, kl_weight=0.0, min_active_dims=16, learning_rate=3e-3,
                        patches=patches, samples=2, verbose=False)
    config = neat_config()
    seeds = seed_genomes(config)
    graph = bridge.genome_to_graph_data(seeds["sgd"])
    latent, _ = encode_mean(model, graph)
    with greedy_bernoulli():
        decoded = free_decode(model, latent)
    genome, report = to_genome(decoded, config.genome_config)
    totals = result["totals"]
    print(f"\n{label}: greedy types+edges exact {totals['greedy_types_and_edges_exact']}/1, attr_value mse {totals['teacher_forced_pooled']['attr_value']['mean_loss']}, mae {totals['teacher_forced_pooled']['attr_value']['mean_abs_error']}")
    print("  decoded attribute values per node:", [{k: round(attr_float(v), 3) for k, v in a.items() if not k.startswith('pin_')} for a in decoded["node_attributes"][8:]])
    if genome is None:
        print("  not readable:", report)
        continue
    print("  repairs:", dict(report.repairs))
    print("  decoded rule:", describe_update_rule(genome).replace("\n", " ; ") or "(no output has an input)")
    score = elg.score_rule(genome, config.genome_config, problems, 30)
    reference = elg.score_rule(seeds["sgd"], config.genome_config, problems, 30)
    print(f"  decoded rule valid={score.valid} final-validation log ratio={score.final_validation_log_ratio:.3f} training-area log ratio={score.training_area_log_ratio:.3f}"
          f" | SGD seed: valid={reference.valid} {reference.final_validation_log_ratio:.3f} {reference.training_area_log_ratio:.3f}")
print("\nseed rule:", describe_update_rule(seed_genomes(neat_config())["sgd"]))
