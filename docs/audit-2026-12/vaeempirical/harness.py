"""Train the script's VAE (scripts/evaluate_latent_guidance.build_vae) on a few seed rules and localize
where a rule decoded from its own latent mean departs from the rule that was encoded.

Process-local patches only (monkeypatches listed in ``PATCHES``); the repository is not edited.
"""
from __future__ import annotations

from common import *  # noqa: F401,F403
from common import RECORDER, bridge, elg, ssc

SCORES_CACHE = os.path.join(SCRATCH, "seed_scores.json")


def seed_fitness(config, seeds):
    """Real scores of the ten default seeds (8 meta-train tasks, 30 steps), cached."""
    if os.path.exists(SCORES_CACHE):
        with open(SCORES_CACHE) as handle:
            cached = json.load(handle)
    else:
        problems = elg.make_problems(8, random_seed=0)
        cached = {}
        for name, genome in seeds.items():
            score = elg.score_rule(genome, config.genome_config, problems, 30)
            cached[name] = {
                "valid": bool(score.valid),
                "final": float(score.final_validation_log_ratio),
                "area": float(score.training_area_log_ratio),
            }
        with open(SCORES_CACHE, "w") as handle:
            json.dump(cached, handle, indent=1)
    return {
        name: {
            elg.FinalValidationLoss: math.exp(cached[name]["final"]),
            elg.TrainingLossArea: math.exp(cached[name]["area"]),
            elg.RuleComplexity: float(rule_complexity(seeds[name])),
        }
        for name in seeds
    }


# ------------------------------------------------------------------------------------------------
# Process-local decoder patches used as interventions
# ------------------------------------------------------------------------------------------------
class NameConditionedValueRNN(torch.nn.Module):
    """Wraps decoder.attr_val_rnn so the value of an attribute depends on WHICH attribute is decoded.

    GraphDecoder.forward.add_attribute starts attr_val_rnn from the node embedding for every attribute and
    never passes the attribute name, so all scalar attributes of one node get the same value. The decoder
    calls shared_attr_vocab.ensure_index(name) immediately before add_attribute; this wrapper remembers that
    index and adds a learned projection of the name embedding to the initial hidden state.
    """

    def __init__(self, inner, vocabulary, hidden_dim):
        super().__init__()
        self.inner = inner
        self.vocabulary_ref = [vocabulary]  # not registered as a submodule (already owned by the model)
        self.name_projection = torch.nn.Linear(vocabulary.embedding.embedding_dim, hidden_dim)
        self.current_name_index = None
        real_ensure_index = vocabulary.ensure_index

        def ensure_index(name):
            index = real_ensure_index(name)
            self.current_name_index = index
            return index

        vocabulary.ensure_index = ensure_index

    def forward(self, value_input, value_hidden):
        vocabulary = self.vocabulary_ref[0]
        if self.current_name_index is not None and self.current_name_index < vocabulary.embedding.num_embeddings:
            name_vector = vocabulary.embedding.weight[self.current_name_index].detach()
            value_hidden = value_hidden + self.name_projection(name_vector).view(1, 1, -1)
        return self.inner(value_input, value_hidden)


class ResidualGDN(torch.nn.Module):
    """x + GDN(x): keeps each node's own embedding (which carries the latent) through the refinement."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, edge_index, x):
        return x + self.inner(edge_index, x)


def apply_patches(model, trainer, patches, learning_rate):
    decoder = model.decoder
    if "name_conditioned_values" in patches:
        decoder.attr_val_rnn = NameConditionedValueRNN(
            decoder.attr_val_rnn, model.shared_attr_vocab, decoder.node_head.out_features
        )
    if "residual_gdn" in patches:
        decoder.gdns = torch.nn.ModuleList([ResidualGDN(gdn) for gdn in decoder.gdns])
    if "no_gdn" in patches:
        decoder.gdns = torch.nn.ModuleList([])
    if patches:
        trainer.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        trainer._module_param_groups = trainer._build_module_param_groups()


# ------------------------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------------------------
def exact_sample_probability(records, minimum_nodes):
    """P(a Bernoulli-sampled decode has the target node count and the target edge set | latent).

    Valid because node types are an argmax, the stop and edge probabilities do not depend on earlier
    samples (node_rnn has no input; edge_rnn is fed the previous edge PROBABILITY), and the first
    ``minimum_nodes`` continue decisions are forced.
    """
    log_probability = 0.0
    for step, (logit, target, _) in enumerate(records.get("stop", [])):
        if step < minimum_nodes:
            continue
        probability_stop = 1.0 / (1.0 + math.exp(-logit))
        probability_right = probability_stop if target > 0.5 else 1.0 - probability_stop
        log_probability += math.log(max(probability_right, 1e-300))
    stop_log_probability = log_probability
    for logit, target, _ in records.get("edge", []):
        probability_edge = 1.0 / (1.0 + math.exp(-logit))
        probability_right = probability_edge if target > 0.5 else 1.0 - probability_edge
        log_probability += math.log(max(probability_right, 1e-300))
    return math.exp(stop_log_probability), math.exp(log_probability)


def evaluate(model, graph_names, graphs, genomes, genome_config, samples=20, verbose=True, posterior_samples=5):
    minimum_nodes = model.decoder._min_required_nodes
    per_graph = {}
    pooled = defaultdict(list)
    pooled_sampled = defaultdict(list)
    repair_categories = Counter()
    latents = []
    posterior_std = []
    for name, graph, genome in zip(graph_names, graphs, genomes):
        latent, logvar = encode_mean(model, graph)
        latents.append(latent[0])
        posterior_std.append(torch.exp(0.5 * logvar[0]))
        # --- teacher-forced pass from the latent mean
        with recording() as recorder:
            _, aux = teacher_forced_pass(model, graph, latent)
            records = {site: list(rows) for site, rows in recorder.records.items()}
            teacher = recorder.summary()
        for site, rows in records.items():
            pooled[site].extend(rows)
        for _ in range(posterior_samples):
            noisy = (latent + torch.randn_like(latent) * torch.exp(0.5 * logvar)) * model.graph_latent_mask
            with recording() as recorder:
                teacher_forced_pass(model, graph, noisy)
                for site, rows in recorder.records.items():
                    pooled_sampled[site].extend(rows)
        stop_probability, exact_probability = exact_sample_probability(records, minimum_nodes)
        expected_attribute_tokens = sum(len(a) + 1 for a in graph.node_attributes)
        all_types_right = all(p == t for p, t, _ in records.get("node_type", []))
        all_edges_right = all((l > 0) == (t > 0.5) for l, t, _ in records.get("edge", []))
        all_stops_right = all((l > 0) == (t > 0.5) for l, t, _ in records.get("stop", [])[minimum_nodes:])
        # --- free-running sampled decodes
        target_structure = elg._structure_only(genome)
        target_form = bridge.canonical_form(genome)
        sampled = Counter()
        node_counts, repairs, signatures = [], [], set()
        first_differences = []
        for _ in range(samples):
            decoded = free_decode(model, latent)
            comparison = compare_graphs(graph, decoded)
            node_counts.append(comparison["decoded_nodes"])
            first_differences.append(comparison["first_type_difference"])
            signatures.add(
                (tuple(torch.as_tensor(decoded["node_types"]).tolist()), tuple(sorted(edge_set(decoded["edge_index"]))))
            )
            sampled["node_count_right"] += int(comparison["decoded_nodes"] == comparison["target_nodes"])
            sampled["types_and_edges_exact"] += int(comparison["exact_types_and_edges"])
            decoded_genome, report = to_genome(decoded, genome_config)
            if decoded_genome is None:
                continue
            sampled["readable"] += 1
            repairs.append(sum(report.repairs.values()))
            repair_categories.update(report.repairs)
            try:
                sampled["same_structure"] += int(
                    bridge.canonical_form(decoded_genome, weight_decimals=0)[0] is not None
                    and elg._structure_only(decoded_genome) == target_structure
                )
                sampled["same_rule_with_constants"] += int(bridge.canonical_form(decoded_genome) == target_form)
                sampled["same_rule_constants_to_1_decimal"] += int(
                    bridge.canonical_form(decoded_genome, weight_decimals=1) == bridge.canonical_form(genome, weight_decimals=1)
                )
            except Exception:
                pass
        # --- greedy decode (threshold every Bernoulli at 0.5)
        with greedy_bernoulli():
            greedy = free_decode(model, latent)
            greedy_again = free_decode(model, latent)
        greedy_comparison = compare_graphs(graph, greedy)
        greedy_deterministic = compare_graphs(graph, greedy_again) == greedy_comparison
        greedy_genome, greedy_report = to_genome(greedy, genome_config)
        greedy_result = {"readable": greedy_genome is not None, "deterministic": greedy_deterministic}
        if greedy_genome is not None:
            greedy_result["repairs"] = dict(greedy_report.repairs)
            try:
                greedy_result["same_structure"] = bool(
                    bridge.canonical_form(greedy_genome, weight_decimals=0)[0] is not None
                    and elg._structure_only(greedy_genome) == target_structure
                )
                greedy_result["same_rule_with_constants"] = bool(bridge.canonical_form(greedy_genome) == target_form)
                greedy_result["same_rule_constants_to_1_decimal"] = bool(
                    bridge.canonical_form(greedy_genome, weight_decimals=1) == bridge.canonical_form(genome, weight_decimals=1)
                )
            except Exception as error:
                greedy_result["error"] = str(error)
        else:
            greedy_result["error"] = greedy_report
        # how many nodes of the greedy decode have all their attribute values identical?
        multi_attribute_nodes = identical_value_nodes = 0
        for attributes in greedy["node_attributes"]:
            values = [attr_float(v) for k, v in attributes.items() if not k.startswith("pin_")]
            if len(values) >= 2:
                multi_attribute_nodes += 1
                identical_value_nodes += int(max(values) - min(values) < 1e-6)
        per_graph[name] = {
            "teacher_forced": {
                site: {k: v for k, v in entry.items() if k in ("n", "accuracy", "mean_abs_error", "recall_positive")}
                for site, entry in teacher.items()
            },
            "teacher_forced_all_right": {"types": all_types_right, "edges": all_edges_right, "stops": all_stops_right},
            "attribute_tokens_supervised": f"{teacher.get('attr_name', {}).get('n', 0)}/{expected_attribute_tokens}",
            "type_mismatch_skips": aux.get("attr_type_mismatch_skips", 0),
            "p_sampled_node_count_right": stop_probability,
            "p_sampled_node_count_and_edges_right": exact_probability,
            "sampled": dict(sampled),
            "sampled_decodes": samples,
            "sampled_distinct_outputs": len(signatures),
            "sampled_node_counts_min_median_max": [min(node_counts), float(np.median(node_counts)), max(node_counts)],
            "sampled_mean_repairs_when_readable": float(np.mean(repairs)) if repairs else None,
            "greedy": greedy_result,
            "greedy_vs_target": greedy_comparison,
            "greedy_nodes_with_all_attribute_values_identical": f"{identical_value_nodes}/{multi_attribute_nodes}",
        }
    RECORDER.records = pooled
    pooled_summary = RECORDER.summary()
    RECORDER.records = pooled_sampled
    pooled_sampled_summary = RECORDER.summary()
    RECORDER.reset()
    latents = torch.stack(latents)
    posterior_std = torch.stack(posterior_std)
    active = model.graph_latent_mask.bool()
    if len(graphs) > 1:
        pairwise = torch.cdist(latents, latents)
        off_diagonal = pairwise[~torch.eye(len(graphs), dtype=torch.bool)]
        mean_distance = float(off_diagonal.mean())
        min_distance = float(off_diagonal.min())
    else:
        mean_distance = min_distance = None
    count = len(graphs)
    totals = {
        "graphs": count,
        "teacher_forced_pooled": pooled_summary,
        "teacher_forced_from_posterior_samples": pooled_sampled_summary,
        "sampled_repair_categories_total": dict(repair_categories),
        "teacher_forced_graphs_all_types_right": sum(v["teacher_forced_all_right"]["types"] for v in per_graph.values()),
        "teacher_forced_graphs_all_edges_right": sum(v["teacher_forced_all_right"]["edges"] for v in per_graph.values()),
        "teacher_forced_graphs_all_stops_right": sum(v["teacher_forced_all_right"]["stops"] for v in per_graph.values()),
        "sampled_decodes": count * samples,
        "sampled_node_count_right": sum(v["sampled"].get("node_count_right", 0) for v in per_graph.values()),
        "sampled_types_and_edges_exact": sum(v["sampled"].get("types_and_edges_exact", 0) for v in per_graph.values()),
        "sampled_readable": sum(v["sampled"].get("readable", 0) for v in per_graph.values()),
        "sampled_same_structure": sum(v["sampled"].get("same_structure", 0) for v in per_graph.values()),
        "sampled_same_rule_with_constants": sum(v["sampled"].get("same_rule_with_constants", 0) for v in per_graph.values()),
        "greedy_types_and_edges_exact": sum(v["greedy_vs_target"]["exact_types_and_edges"] for v in per_graph.values()),
        "greedy_readable": sum(v["greedy"]["readable"] for v in per_graph.values()),
        "greedy_same_structure": sum(bool(v["greedy"].get("same_structure")) for v in per_graph.values()),
        "greedy_same_rule_with_constants": sum(bool(v["greedy"].get("same_rule_with_constants")) for v in per_graph.values()),
        "greedy_deterministic": all(v["greedy"]["deterministic"] for v in per_graph.values()),
        "active_latent_dimensions": int(active.sum()),
        "latent_mean_pairwise_distance_mean": mean_distance,
        "latent_mean_pairwise_distance_min": min_distance,
        "posterior_std_mean_over_active_dims": float(posterior_std[:, active].mean()),
        "posterior_std_norm_mean": float(posterior_std[:, active].norm(dim=1).mean()),
    }
    return totals, per_graph


def run(
    label,
    graph_names,
    epochs=200,
    batch_size=16,
    kl_weight=0.01,
    latent=16,
    fitness_weight=1.5,
    min_active_dims=5,
    recon_scale=1.0,
    learning_rate=1e-3,
    seed=0,
    patches=(),
    samples=20,
    log_epochs=(1, 2, 5, 10, 25, 50, 100, 150, 200, 300, 400, 600, 800, 1000),
    verbose=True,
    checkpoints=(),
    checkpoint_samples=10,
):
    seed_everything(seed)
    config = neat_config()
    seeds = seed_genomes(config)
    fitness = seed_fitness(config, seeds)
    genomes = [seeds[name] for name in graph_names]
    graphs = [bridge.genome_to_graph_data(genome) for genome in genomes]
    seed_everything(seed)
    model, trainer = elg.build_vae(latent, learning_rate)
    apply_patches(model, trainer, patches, learning_rate)
    trainer.add_data(graphs, [fitness[name] for name in graph_names])
    if recon_scale != 1.0:
        real = trainer._compute_reconstruction_losses

        def scaled(*args, **kwargs):
            loss_adj, loss_feat = real(*args, **kwargs)
            return recon_scale * loss_adj, recon_scale * loss_feat

        trainer._compute_reconstruction_losses = scaled
    history = []
    prune_events = []
    checkpoint_totals = {}

    def progress(**kwargs):
        summary = RECORDER.summary()
        RECORDER.reset()
        entry = {"epoch": kwargs["epoch"], "loss_terms": {k: round(v, 4) for k, v in kwargs["loss_terms"].items()}}
        for site, values in summary.items():
            entry[site] = {k: values[k] for k in ("n", "mean_loss", "accuracy", "recall_positive", "mean_abs_error") if k in values}
        entry["attr_type_mismatch_skips"] = kwargs.get("attr_type_mismatch_skips")
        history.append(entry)
        if kwargs["epoch"] in checkpoints and kwargs["epoch"] != epochs:
            totals_at, _ = evaluate(model, graph_names, graphs, genomes, config.genome_config, samples=checkpoint_samples)
            checkpoint_totals[kwargs["epoch"]] = totals_at
            model.train()
            RECORDER.reset()
            RECORDER.enabled = True

    trainer.set_progress_callback(progress)
    trainer.set_prune_callback(lambda event: prune_events.append(event))
    RECORDER.reset()
    RECORDER.enabled = True
    start = time.perf_counter()
    trainer.train(
        epochs=epochs,
        batch_size=batch_size,
        kl_weight=kl_weight,
        fitness_weight=fitness_weight,
        min_active_dims=min_active_dims,
        verbose=False,
    )
    seconds = time.perf_counter() - start
    RECORDER.enabled = False
    RECORDER.reset()
    totals, per_graph = evaluate(model, graph_names, graphs, genomes, config.genome_config, samples=samples)
    result = {
        "label": label,
        "settings": dict(
            graphs=list(graph_names), epochs=epochs, batch_size=batch_size, kl_weight=kl_weight, latent=latent,
            fitness_weight=fitness_weight, min_active_dims=min_active_dims, recon_scale=recon_scale,
            learning_rate=learning_rate, seed=seed, patches=list(patches),
        ),
        "training_seconds": round(seconds, 1),
        "optimizer_steps": epochs * math.ceil(len(graphs) / batch_size),
        "prune_events": prune_events,
        "history": [entry for entry in history if entry["epoch"] in log_epochs or entry["epoch"] == epochs],
        "checkpoints": checkpoint_totals,
        "totals": totals,
        "per_graph": per_graph,
    }
    with open(os.path.join(SCRATCH, f"result_{label}.json"), "w") as handle:
        json.dump(result, handle, indent=1, default=str)
    if verbose:
        print_result(result)
    return result, model


def print_totals(totals, title):
    pooled = totals["teacher_forced_pooled"]
    print(f"  [{title}]")
    for key, label in (("teacher_forced_pooled", "teacher-forced from latent mean"), ("teacher_forced_from_posterior_samples", "teacher-forced from posterior samples")):
        line = []
        for site in ("stop", "node_type", "edge", "attr_name", "attr_value"):
            if site in totals[key]:
                entry = totals[key][site]
                metric = f"acc={entry['accuracy']:.4f}" if "accuracy" in entry else f"mae={entry['mean_abs_error']:.3f},mse={entry['mean_loss']:.3f}"
                extra = f",recall+={entry['recall_positive']:.3f},p+={entry.get('mean_p_on_positive')},p-={entry.get('mean_p_on_negative')}" if "recall_positive" in entry else ""
                line.append(f"{site}[n={entry['n']}]:{metric}{extra}")
        print(f"    {label}: " + " | ".join(line))
    n = totals["graphs"]
    print(
        f"    teacher-forced graphs with every decision right: types {totals['teacher_forced_graphs_all_types_right']}/{n},"
        f" edges {totals['teacher_forced_graphs_all_edges_right']}/{n}, stops {totals['teacher_forced_graphs_all_stops_right']}/{n}"
    )
    print(
        f"    sampled decodes (script's mode): node count right {totals['sampled_node_count_right']}/{totals['sampled_decodes']},"
        f" types+edges exact {totals['sampled_types_and_edges_exact']}/{totals['sampled_decodes']},"
        f" readable {totals['sampled_readable']}/{totals['sampled_decodes']},"
        f" same structure {totals['sampled_same_structure']}/{totals['sampled_decodes']},"
        f" same rule incl. constants {totals['sampled_same_rule_with_constants']}/{totals['sampled_decodes']}"
    )
    print(
        f"    greedy decode: types+edges exact {totals['greedy_types_and_edges_exact']}/{n}, readable {totals['greedy_readable']}/{n},"
        f" same structure {totals['greedy_same_structure']}/{n}, same rule incl. constants {totals['greedy_same_rule_with_constants']}/{n},"
        f" deterministic={totals['greedy_deterministic']}"
    )
    print(
        f"    latent: active dims {totals['active_latent_dimensions']}, pairwise distance of means mean={totals['latent_mean_pairwise_distance_mean']}"
        f" min={totals['latent_mean_pairwise_distance_min']}, posterior std per dim {totals['posterior_std_mean_over_active_dims']:.3f},"
        f" |posterior std| {totals['posterior_std_norm_mean']:.3f}"
    )
    print(f"    repair categories over readable sampled decodes: {totals['sampled_repair_categories_total']}")


def print_result(result, per_graph=False):
    totals = result["totals"]
    pooled = totals["teacher_forced_pooled"]
    settings = result["settings"]
    print(f"\n=== {result['label']} | {settings} | {result['training_seconds']} s, {result['optimizer_steps']} optimizer steps, prunes={[(e['epoch'], e['active_after']) for e in result['prune_events'] if e['pruned_dims']]}")
    for entry in result["history"]:
        sites = " ".join(
            f"{site}:loss={entry[site]['mean_loss']:.3f}" + (f",acc={entry[site]['accuracy']:.3f}" if "accuracy" in entry[site] else f",mae={entry[site]['mean_abs_error']:.3f}") + f"(n={entry[site]['n']})"
            for site in ("stop", "node_type", "edge", "attr_name", "attr_value")
            if site in entry
        )
        print(f"  epoch {entry['epoch']:4d} trainer terms {list(entry['loss_terms'].values())} | {sites} | type-mismatch skips {entry['attr_type_mismatch_skips']}")
    for epoch_at, totals_at in result.get("checkpoints", {}).items():
        print_totals(totals_at, f"after {epoch_at} epochs")
    print_totals(totals, f"after {settings['epochs']} epochs (final)")
    if per_graph:
        for name, entry in result["per_graph"].items():
            print(f"  -- {name}: p(sampled node count right)={entry['p_sampled_node_count_right']:.3g}, p(node count and edges right)={entry['p_sampled_node_count_and_edges_right']:.3g},"
                  f" distinct outputs in {entry['sampled_decodes']} sampled decodes={entry['sampled_distinct_outputs']}, sampled node counts min/median/max={entry['sampled_node_counts_min_median_max']},"
                  f" mean repairs={entry['sampled_mean_repairs_when_readable']}")
            print(f"     teacher-forced: {entry['teacher_forced']} attr tokens supervised {entry['attribute_tokens_supervised']} (type-mismatch skips {entry['type_mismatch_skips']})")
            print(f"     greedy vs target: {entry['greedy_vs_target']}")
            print(f"     greedy: {entry['greedy']} | nodes whose attribute values are all identical: {entry['greedy_nodes_with_all_attribute_values_identical']}")
