import copy
import random
import warnings

import neat
import pytest
import torch
from update_rule_test_helpers import connect, empty_rule, run_rule, run_torch_optimizer, set_node

from evolve_update_rules import (
    INVALID_FITNESS,
    RuleScore,
    assign_pareto_fitness,
    make_problems,
    score_rule,
    structure_signature,
)
from update_rule_graph import (
    INPUT_KEY_BY_NAME,
    OUTPUT_KEY_BY_NAME,
    SEED_HYPERPARAMETER_RANGES,
    SEED_RULES,
    UpdateRuleGenome,
    UpdateRuleOptimizer,
    build_seed_genomes,
    describe_update_rule,
    rule_complexity,
    sample_seed_hyperparameters,
    scale_learning_rate,
    scale_update,
    update_scale_of,
)
from utility import repository_file


@pytest.fixture(scope="module")
def neat_config():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return neat.Config(
            UpdateRuleGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            repository_file("neat-config-update-rules"),
        )


@pytest.fixture()
def seeds(neat_config):
    return build_seed_genomes(neat_config.genome_config)


def _quadratic_loss(parameters):
    return sum(((parameter - 0.5) ** 2 * (index + 1)).sum() for index, parameter in enumerate(parameters))


def _run_seed_rule(genome, genome_config, initial_values, step_count):
    optimizer = UpdateRuleOptimizer(genome, genome_config)
    values = {f"p{index}": value.clone() for index, value in enumerate(initial_values)}
    previous_loss = torch.zeros(())
    for _ in range(step_count):
        leaves = {name: value.clone().requires_grad_(True) for name, value in values.items()}
        loss = _quadratic_loss(list(leaves.values()))
        gradients = torch.autograd.grad(loss, list(leaves.values()))
        values = optimizer.step(
            loss.detach(), previous_loss, [(name, leaf.detach()) for name, leaf in leaves.items()], gradients
        )
        previous_loss = loss.detach()
    return list(values.values())


TORCH_REFERENCES = {
    "sgd": lambda parameters: torch.optim.SGD(parameters, lr=0.1),
    "momentum": lambda parameters: torch.optim.SGD(parameters, lr=0.01, momentum=0.9),
    "nesterov": lambda parameters: torch.optim.SGD(parameters, lr=0.01, momentum=0.9, nesterov=True),
    "adagrad": lambda parameters: torch.optim.Adagrad(parameters, lr=0.01, eps=1e-10),
    "rmsprop": lambda parameters: torch.optim.RMSprop(parameters, lr=0.01, alpha=0.99, eps=1e-8),
    "adam": lambda parameters: torch.optim.Adam(parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8),
    "adamw": lambda parameters: torch.optim.AdamW(
        parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    ),
}


def _assert_close_after_every_step(expected_run, actual_run):
    assert len(expected_run) == len(actual_run)
    for step_index, (expected_step, actual_step) in enumerate(zip(expected_run, actual_run), start=1):
        for expected_value, actual_value in zip(expected_step, actual_step):
            assert torch.allclose(expected_value, actual_value, rtol=1e-4, atol=1e-6), f"after step {step_index}"


@pytest.mark.parametrize("seed_name", sorted(TORCH_REFERENCES))
def test_seed_rule_matches_the_torch_optimizer(seed_name, seeds, neat_config):
    torch.manual_seed(0)
    initial_values = [torch.randn(3, 2), torch.randn(4)]
    expected = run_torch_optimizer(TORCH_REFERENCES[seed_name], initial_values, step_count=12)
    actual = run_rule(seeds[seed_name], neat_config.genome_config, initial_values, step_count=12)
    _assert_close_after_every_step(expected, actual)


# name -> (learning rate, hyperparameters of the seed builder, the torch optimizer with the same settings)
TORCH_REFERENCES_WITH_OTHER_HYPERPARAMETERS = {
    "momentum": (0.02, {"momentum": 0.5}, lambda parameters: torch.optim.SGD(parameters, lr=0.02, momentum=0.5)),
    "nesterov": (
        0.02,
        {"momentum": 0.5},
        lambda parameters: torch.optim.SGD(parameters, lr=0.02, momentum=0.5, nesterov=True),
    ),
    "adagrad": (0.05, {"epsilon": 1e-6}, lambda parameters: torch.optim.Adagrad(parameters, lr=0.05, eps=1e-6)),
    "rmsprop": (
        0.005,
        {"decay": 0.9, "epsilon": 1e-6},
        lambda parameters: torch.optim.RMSprop(parameters, lr=0.005, alpha=0.9, eps=1e-6),
    ),
    "adam": (
        0.01,
        {"beta1": 0.8, "beta2": 0.95, "epsilon": 1e-6},
        lambda parameters: torch.optim.Adam(parameters, lr=0.01, betas=(0.8, 0.95), eps=1e-6),
    ),
    "adamw": (
        0.01,
        {"beta1": 0.8, "beta2": 0.95, "epsilon": 1e-6, "weight_decay": 0.1},
        lambda parameters: torch.optim.AdamW(parameters, lr=0.01, betas=(0.8, 0.95), eps=1e-6, weight_decay=0.1),
    ),
}


@pytest.mark.parametrize("seed_name", sorted(TORCH_REFERENCES_WITH_OTHER_HYPERPARAMETERS))
def test_seed_rule_with_other_hyperparameters_matches_the_torch_optimizer(seed_name, neat_config):
    learning_rate, hyperparameters, make_torch_optimizer = TORCH_REFERENCES_WITH_OTHER_HYPERPARAMETERS[seed_name]
    genome = build_seed_genomes(
        neat_config.genome_config,
        learning_rates={seed_name: learning_rate},
        hyperparameters={seed_name: hyperparameters},
    )[seed_name]
    assert genome.hyperparameters == {"learning_rate": learning_rate, **hyperparameters}
    torch.manual_seed(0)
    initial_values = [torch.randn(3, 2), torch.randn(4)]
    expected = run_torch_optimizer(make_torch_optimizer, initial_values, step_count=12)
    actual = run_rule(genome, neat_config.genome_config, initial_values, step_count=12)
    _assert_close_after_every_step(expected, actual)


def test_seed_hyperparameter_overrides_keep_node_keys_and_leave_other_seeds_alone(seeds, neat_config):
    changed = build_seed_genomes(neat_config.genome_config, hyperparameters={"adam": {"beta1": 0.5}})
    assert structure_signature(changed["adam"]) == structure_signature(seeds["adam"])
    assert describe_update_rule(changed["adam"]) != describe_update_rule(seeds["adam"])
    for seed_name in SEED_RULES:
        if seed_name != "adam":
            assert describe_update_rule(changed[seed_name]) == describe_update_rule(seeds[seed_name])
    with pytest.raises(TypeError):
        build_seed_genomes(neat_config.genome_config, hyperparameters={"sgd": {"no_such_hyperparameter": 1.0}})


def test_sampled_seed_hyperparameters_stay_inside_their_ranges_and_build(neat_config):
    assert set(SEED_HYPERPARAMETER_RANGES) == set(SEED_RULES)
    random_generator = random.Random(0)
    for seed_name, ranges in SEED_HYPERPARAMETER_RANGES.items():
        for _ in range(20):
            sampled = sample_seed_hyperparameters(seed_name, random_generator)
            assert set(sampled) == set(ranges)
            for hyperparameter_name, (scale, low, high) in ranges.items():
                searched_value = (
                    1.0 - sampled[hyperparameter_name] if scale == "one_minus_log" else sampled[hyperparameter_name]
                )
                assert low * (1 - 1e-9) <= searched_value <= high * (1 + 1e-9)
        # the last draw builds a rule that runs
        genome = build_seed_genomes(neat_config.genome_config, hyperparameters={seed_name: sampled})[seed_name]
        final_values = _run_seed_rule(genome, neat_config.genome_config, [torch.ones(3)], step_count=2)
        assert final_values[0].shape == (3,)
        assert torch.isfinite(final_values[0]).all()


def test_scale_update_equals_a_learning_rate_change_for_seeds_and_works_for_any_rule(seeds, neat_config):
    torch.manual_seed(0)
    initial_values = [torch.randn(3, 2), torch.randn(4)]
    for seed_name, seed_genome in seeds.items():
        with_scaled_edges = _run_seed_rule(
            scale_learning_rate(seed_genome, 0.25), neat_config.genome_config, initial_values, step_count=8
        )
        with_scaled_update = _run_seed_rule(
            scale_update(seed_genome, 0.25), neat_config.genome_config, initial_values, step_count=8
        )
        for edge_value, update_value in zip(with_scaled_edges, with_scaled_update):
            assert torch.allclose(edge_value, update_value, rtol=1e-4, atol=1e-6), seed_name
    random.seed(1)
    mutated = copy.deepcopy(seeds["adam"])
    for _ in range(6):
        mutated.mutate(neat_config.genome_config)
    start = [torch.ones(4)]
    unscaled_step = _run_seed_rule(mutated, neat_config.genome_config, start, step_count=1)[0] - start[0]
    scaled_step = _run_seed_rule(scale_update(mutated, 3.0), neat_config.genome_config, start, step_count=1)[0]
    assert torch.allclose(scaled_step - start[0], 3.0 * unscaled_step, rtol=1e-5, atol=1e-7)


def test_scale_update_composes_and_is_described(seeds):
    assert update_scale_of(seeds["sgd"]) == 1.0
    twice_scaled = scale_update(scale_update(seeds["sgd"], 2.0), 3.0)
    assert update_scale_of(twice_scaled) == 6.0
    assert update_scale_of(seeds["sgd"]) == 1.0  # the original is not changed
    assert describe_update_rule(twice_scaled) == "parameter_update = 6*(-0.1*gradient)"
    assert scale_learning_rate(seeds["adam"], 10.0).hyperparameters["learning_rate"] == pytest.approx(0.01)
    assert seeds["adam"].hyperparameters["learning_rate"] == 0.001


def test_every_seed_lowers_the_loss(seeds, neat_config):
    torch.manual_seed(0)
    initial_values = [torch.randn(3, 2), torch.randn(4)]
    initial_loss = float(_quadratic_loss(initial_values))
    for seed_name, genome in seeds.items():
        final_values = _run_seed_rule(genome, neat_config.genome_config, initial_values, step_count=20)
        assert float(_quadratic_loss(final_values)) < initial_loss, seed_name


def test_every_mutated_child_executes(seeds, neat_config):
    """The property the TorchScript genomes lacked: a mutated genome is always a runnable rule."""
    random.seed(0)
    torch.manual_seed(0)
    initial_values = [torch.randn(3, 2), torch.randn(4)]
    structurally_changed = 0
    for seed_name, seed in seeds.items():
        for _ in range(25):
            child = copy.deepcopy(seed)
            for _ in range(random.randint(1, 4)):
                child.mutate(neat_config.genome_config)
            final_values = _run_seed_rule(child, neat_config.genome_config, initial_values, step_count=3)
            assert [value.shape for value in final_values] == [value.shape for value in initial_values]
            structurally_changed += structure_signature(child) != structure_signature(seed)
    assert structurally_changed > 0


def test_scale_learning_rate_changes_only_the_step_size(seeds, neat_config):
    torch.manual_seed(0)
    initial_values = [torch.randn(5)]
    base = _run_seed_rule(seeds["sgd"], neat_config.genome_config, initial_values, step_count=1)[0]
    halved = _run_seed_rule(
        scale_learning_rate(seeds["sgd"], 0.5), neat_config.genome_config, initial_values, step_count=1
    )[0]
    assert torch.allclose(halved - initial_values[0], 0.5 * (base - initial_values[0]), atol=1e-7)


def test_describe_update_rule_names_the_outputs(seeds):
    text = describe_update_rule(seeds["momentum"])
    assert "parameter_update = " in text and "next_state_0 = " in text
    assert describe_update_rule(seeds["sgd"]) == "parameter_update = -0.1*gradient"


def test_complexity_orders_sgd_below_adam(seeds):
    assert rule_complexity(seeds["sgd"]) == 1
    assert rule_complexity(seeds["sgd"]) < rule_complexity(seeds["momentum"]) < rule_complexity(seeds["adam"])


def test_seed_names_cover_the_registry(seeds):
    assert set(seeds) == set(SEED_RULES)


def test_score_rule_marks_a_rule_that_does_not_learn_invalid(seeds, neat_config):
    problems = make_problems(2, random_seed=3)
    ascent = scale_learning_rate(seeds["sgd"], -1.0)
    assert score_rule(seeds["sgd"], neat_config.genome_config, problems, steps=10).valid
    assert not score_rule(ascent, neat_config.genome_config, problems, steps=10).valid
    frozen = scale_learning_rate(seeds["sgd"], 0.0)
    assert not score_rule(frozen, neat_config.genome_config, problems, steps=10).valid


def test_pareto_fitness_ranks_fronts_and_penalizes_invalid(seeds):
    dominant, dominated, invalid = (copy.deepcopy(seeds["sgd"]) for _ in range(3))
    dominant.key, dominated.key, invalid.key = 1, 2, 3
    scores = {
        1: RuleScore(True, -1.0, -1.0, [], []),
        2: RuleScore(True, -0.5, -0.5, [], []),
        3: RuleScore(False, 0.2, 0.2, [], []),
    }
    assign_pareto_fitness([dominant, dominated, invalid], scores)
    assert dominant.fitness > dominated.fitness > invalid.fitness
    assert invalid.fitness == INVALID_FITNESS


# --------------------------------------------------------------------------------------------------
# update_rule_vae_bridge: genome <-> graph VAE format
# --------------------------------------------------------------------------------------------------
def test_every_seed_survives_the_round_trip_through_the_vae_graph_format(neat_config):
    from update_rule_vae_bridge import canonical_form, genome_to_graph_data, graph_to_genome

    config = neat_config
    for seed_name, seed_genome in build_seed_genomes(config.genome_config).items():
        graph = genome_to_graph_data(seed_genome)
        assert graph.edge_index.numel() == 0 or bool((graph.edge_index[0] < graph.edge_index[1]).all()), seed_name
        rebuilt_genome, report = graph_to_genome(
            graph.node_types, graph.edge_index, graph.node_attributes, config.genome_config, genome_key=999
        )
        assert not report.repairs, (seed_name, report.repairs)
        assert canonical_form(rebuilt_genome) == canonical_form(seed_genome), seed_name


def _tiny_quadratic_loss(parameters):
    """A quadratic whose gradients are about 1e-12: an epsilon of 1e-20 still changes the steps of an
    adaptive rule, so a constant that the round trip lost would show."""
    return sum((1e-12 * (parameter - 0.5) ** 2 * (index + 1)).sum() for index, parameter in enumerate(parameters))


def _rebuilt_through_the_graph_format(genome, genome_config):
    from update_rule_vae_bridge import genome_to_graph_data, graph_to_genome

    graph = genome_to_graph_data(genome)
    rebuilt_genome, report = graph_to_genome(
        graph.node_types, graph.edge_index, graph.node_attributes, genome_config, genome_key=998
    )
    assert not report.repairs
    return rebuilt_genome


@pytest.mark.parametrize(
    "seed_name, hyperparameters",
    [(seed_name, {}) for seed_name in sorted(SEED_RULES)]
    + [("adabelief", {"epsilon": SEED_HYPERPARAMETER_RANGES["adabelief"]["epsilon"][1]})],
)
def test_a_seed_takes_the_same_steps_after_the_round_trip_through_the_vae_graph_format(
    seed_name, hyperparameters, neat_config
):
    seed_genome = build_seed_genomes(neat_config.genome_config, hyperparameters={seed_name: hyperparameters})[seed_name]
    rebuilt_genome = _rebuilt_through_the_graph_format(seed_genome, neat_config.genome_config)
    initial_values = [
        torch.linspace(-1.0, 1.0, 6, dtype=torch.float64).reshape(2, 3),
        torch.ones(4, dtype=torch.float64),
    ]
    for loss_function in (_quadratic_loss, _tiny_quadratic_loss):
        expected_steps = run_rule(seed_genome, neat_config.genome_config, initial_values, 12, loss_function)
        rebuilt_steps = run_rule(rebuilt_genome, neat_config.genome_config, initial_values, 12, loss_function)
        for step_index, (expected_values, rebuilt_values) in enumerate(zip(expected_steps, rebuilt_steps)):
            for expected_value, rebuilt_value in zip(expected_values, rebuilt_values):
                assert torch.allclose(expected_value, rebuilt_value, rtol=1e-9, atol=0.0), (seed_name, step_index)


def test_round_trip_preserves_what_a_mutated_rule_computes(neat_config):
    from update_rule_vae_bridge import genome_to_graph_data, graph_to_genome

    config = neat_config
    random.seed(3)
    seeds = build_seed_genomes(config.genome_config)
    parameter = torch.linspace(-1.0, 1.0, 6).reshape(2, 3)
    gradient = torch.linspace(0.5, -0.7, 6).reshape(2, 3)
    for seed_name in ("adam", "momentum", "lion"):
        child = copy.deepcopy(seeds[seed_name])
        for _ in range(4):
            child.mutate(config.genome_config)
        graph = genome_to_graph_data(child)
        rebuilt_genome, _ = graph_to_genome(
            graph.node_types, graph.edge_index, graph.node_attributes, config.genome_config, genome_key=999
        )
        results = []
        for genome in (child, rebuilt_genome):
            optimizer = UpdateRuleOptimizer(genome, config.genome_config)
            current = {"weight": parameter.clone()}
            for _ in range(3):
                current = optimizer.step(torch.tensor(1.0), torch.tensor(1.2), list(current.items()), [gradient])
            results.append(current["weight"])
        assert torch.allclose(results[0], results[1], rtol=1e-4, atol=1e-6, equal_nan=True), seed_name


def _graph_without_the_last_node(graph):
    last_node = int(graph.node_types.numel()) - 1
    kept_edges = [edge for edge in graph.edge_index.t().tolist() if last_node not in edge]
    return (
        graph.node_types[:last_node],
        torch.tensor(kept_edges, dtype=torch.long).t(),
        graph.node_attributes[:last_node],
    )


def test_a_graph_without_the_pin_of_the_parameter_update_is_rejected(neat_config):
    from update_rule_vae_bridge import UndecodableGraphError, genome_to_graph_data, graph_to_genome

    config = neat_config
    graph = genome_to_graph_data(build_seed_genomes(config.genome_config)["sgd"])
    # the last node of the SGD graph is the pin of the parameter update
    node_types, edge_index, node_attributes = _graph_without_the_last_node(graph)
    with pytest.raises(UndecodableGraphError):
        graph_to_genome(node_types, edge_index, node_attributes, config.genome_config, genome_key=1)
    with pytest.raises(UndecodableGraphError):
        graph_to_genome(graph.node_types[:8], torch.empty((2, 0)), graph.node_attributes[:8], config.genome_config, 1)


def _with_new_keys_and_order(genome, random_generator):
    """The same rule with other hidden-node keys and with its nodes and connections stored in another order."""
    hidden_keys = [node_key for node_key in genome.nodes if node_key not in OUTPUT_KEY_BY_NAME.values()]
    new_key_by_old_key = dict(zip(hidden_keys, random_generator.sample(range(10_000, 20_000), len(hidden_keys))))
    relabelled = UpdateRuleGenome(genome.key)
    node_items = list(genome.nodes.items())
    connection_items = list(genome.connections.items())
    random_generator.shuffle(node_items)
    random_generator.shuffle(connection_items)
    for node_key, node_gene in node_items:
        new_node_gene = copy.deepcopy(node_gene)
        new_node_gene.key = new_key_by_old_key.get(node_key, node_key)
        relabelled.nodes[new_node_gene.key] = new_node_gene
    for (source_key, target_key), connection in connection_items:
        new_connection = copy.deepcopy(connection)
        new_connection.key = (
            new_key_by_old_key.get(source_key, source_key),
            new_key_by_old_key.get(target_key, target_key),
        )
        relabelled.connections[new_connection.key] = new_connection
    return relabelled


def test_graph_format_does_not_depend_on_node_keys_or_on_the_order_of_connections(neat_config):
    from update_rule_vae_bridge import genome_to_graph_data

    random_generator = random.Random(5)
    for seed_name, seed_genome in build_seed_genomes(neat_config.genome_config).items():
        graph = genome_to_graph_data(seed_genome)
        for _ in range(3):
            other_graph = genome_to_graph_data(_with_new_keys_and_order(seed_genome, random_generator))
            assert other_graph.node_types.tolist() == graph.node_types.tolist(), seed_name
            assert other_graph.edge_index.tolist() == graph.edge_index.tolist(), seed_name
            assert other_graph.node_attributes == graph.node_attributes, seed_name


def test_rules_with_the_same_structure_give_the_same_nodes_and_edges(neat_config):
    """A rule with other constants: one sequence of node types and one edge list per structure."""
    from update_rule_vae_bridge import genome_to_graph_data, structure_form

    seeds = build_seed_genomes(neat_config.genome_config)
    for seed_name in ("adam", "momentum", "lion"):
        other_constants = copy.deepcopy(seeds[seed_name])
        for scale, connection in enumerate(other_constants.connections.values(), start=2):
            connection.weight *= 1.0 + 0.1 * scale
        assert structure_form(other_constants) == structure_form(seeds[seed_name])
        graph, other_graph = genome_to_graph_data(seeds[seed_name]), genome_to_graph_data(other_constants)
        assert other_graph.node_types.tolist() == graph.node_types.tolist(), seed_name
        assert other_graph.edge_index.tolist() == graph.edge_index.tolist(), seed_name
        assert other_graph.node_attributes != graph.node_attributes, seed_name
    assert structure_form(seeds["sgd"]) != structure_form(seeds["momentum"])
    assert genome_to_graph_data(seeds["sgd"]).node_types.numel() == 11  # 8 input pins, weight, node, pin


def test_structure_form_ignores_node_keys_and_constants(neat_config):
    from update_rule_vae_bridge import structure_form

    seeds = build_seed_genomes(neat_config.genome_config)
    momentum = seeds["momentum"]
    relabelled = _with_new_keys_and_order(momentum, random.Random(1))
    assert set(relabelled.nodes) != set(momentum.nodes)
    assert structure_form(relabelled) == structure_form(momentum)
    other_activation = copy.deepcopy(momentum)
    hidden_key = next(node_key for node_key in other_activation.nodes if node_key not in OUTPUT_KEY_BY_NAME.values())
    other_activation.nodes[hidden_key].activation = "tanh"
    assert structure_form(other_activation) != structure_form(momentum)


def test_each_output_pin_follows_the_node_that_produces_it(neat_config):
    import genes
    from update_rule_vae_bridge import COMPUTING_NODE_TYPES, OUTPUT_NODE_TYPES, genome_to_graph_data

    expected_pins = {"sgd": 1, "sign_sgd": 1, "momentum": 2, "rmsprop": 2, "adam": 3, "adamw": 3}
    for seed_name, seed_genome in build_seed_genomes(neat_config.genome_config).items():
        graph = genome_to_graph_data(seed_genome)
        type_names = [genes.NODE_TYPE_OPTIONS[type_index] for type_index in graph.node_types.tolist()]
        edges = graph.edge_index.t().tolist()
        pin_indices = [index for index, type_name in enumerate(type_names) if type_name in OUTPUT_NODE_TYPES]
        assert type_names[pin_indices[0]] == OUTPUT_NODE_TYPES[0], seed_name  # the parameter update comes first
        for pin_index in pin_indices:
            assert [source for source, target in edges if target == pin_index] == [pin_index - 1], seed_name
            assert type_names[pin_index - 1] in COMPUTING_NODE_TYPES, seed_name
            assert not [target for source, target in edges if source == pin_index], seed_name
            assert graph.node_attributes[pin_index] == {}, seed_name
        if seed_name in expected_pins:  # a state slot the rule does not use has neither node nor pin
            assert len(pin_indices) == expected_pins[seed_name], seed_name


def test_a_state_output_that_is_read_and_is_a_constant_other_than_zero_is_kept(neat_config):
    from update_rule_vae_bridge import canonical_form, genome_to_graph_data, graph_to_genome

    config = neat_config
    sgd = build_seed_genomes(config.genome_config)["sgd"]
    reading_the_slot = copy.deepcopy(sgd)
    connect(reading_the_slot, "state_1", "parameter_update", 0.5)
    # The slot is read and its output is the constant zero: one more weight node, no node and no pin.
    graph_reading_the_slot = genome_to_graph_data(reading_the_slot)
    assert graph_reading_the_slot.node_types.numel() == genome_to_graph_data(sgd).node_types.numel() + 1
    with_constant_state = copy.deepcopy(reading_the_slot)
    with_constant_state.nodes[OUTPUT_KEY_BY_NAME["next_state_1"]].bias = 2.0
    graph = genome_to_graph_data(with_constant_state)
    assert graph.node_types.numel() == graph_reading_the_slot.node_types.numel() + 2  # the node and its pin
    rebuilt_genome, report = graph_to_genome(
        graph.node_types, graph.edge_index, graph.node_attributes, config.genome_config, genome_key=3
    )
    assert not report.repairs
    assert rebuilt_genome.nodes[OUTPUT_KEY_BY_NAME["next_state_1"]].bias == pytest.approx(2.0)
    assert canonical_form(rebuilt_genome) == canonical_form(with_constant_state)
    # exp() without input and without bias is the constant 1, not the zero of a missing state output
    with_exp_state = copy.deepcopy(reading_the_slot)
    with_exp_state.nodes[OUTPUT_KEY_BY_NAME["next_state_1"]].activation = "exp"
    graph = genome_to_graph_data(with_exp_state)
    assert graph.node_types.numel() == graph_reading_the_slot.node_types.numel() + 2
    rebuilt_genome, report = graph_to_genome(
        graph.node_types, graph.edge_index, graph.node_attributes, config.genome_config, genome_key=4
    )
    assert not report.repairs
    assert rebuilt_genome.nodes[OUTPUT_KEY_BY_NAME["next_state_1"]].activation == "exp"
    assert canonical_form(rebuilt_genome) == canonical_form(with_exp_state)


def test_the_graph_format_keeps_a_weight_of_magnitude_1e5_and_a_response_below_1(neat_config):
    from update_rule_vae_bridge import LARGEST_STORED_MAGNITUDE, canonical_form

    seeds = build_seed_genomes(neat_config.genome_config)
    assert LARGEST_STORED_MAGNITUDE > 1e5
    large_weight = copy.deepcopy(seeds["sgd"])
    gradient_to_update = (INPUT_KEY_BY_NAME["gradient"], OUTPUT_KEY_BY_NAME["parameter_update"])
    large_weight.connections[gradient_to_update].weight = -1e5
    rebuilt_genome = _rebuilt_through_the_graph_format(large_weight, neat_config.genome_config)
    assert rebuilt_genome.connections[gradient_to_update].weight == pytest.approx(-1e5, rel=1e-12)
    smaller_response = copy.deepcopy(seeds["sign_sgd"])
    (sign_key,) = [node_key for node_key in smaller_response.nodes if node_key not in OUTPUT_KEY_BY_NAME.values()]
    smaller_response.nodes[sign_key].response = 0.5
    rebuilt_genome = _rebuilt_through_the_graph_format(smaller_response, neat_config.genome_config)
    assert sorted(node.response for node in rebuilt_genome.nodes.values()) == [0.5, 1.0, 1.0, 1.0, 1.0]
    assert canonical_form(rebuilt_genome) == canonical_form(smaller_response)


def test_a_decoded_weight_sign_is_rounded_to_the_nearest_sign(neat_config):
    from update_rule_vae_bridge import graph_to_genome

    for weight_sign, expected_formula in (
        (-0.8, "parameter_update = -0.1*gradient"),
        (0.6, "parameter_update = 0.1*gradient"),
    ):
        weight = ("update_rule::weight", {"weight_sign": weight_sign, "weight_log10": -1.0})
        graph = _hand_built_graph([weight, SUM_NODE, UPDATE_PIN], [[0, 8], [8, 9], [9, 10]])
        genome, report = graph_to_genome(*graph, neat_config.genome_config, genome_key=1)
        assert not report.repairs
        assert describe_update_rule(genome) == expected_formula, weight_sign


def test_sources_of_one_structure_are_ordered_by_their_weights_and_not_by_their_keys():
    from update_rule_vae_bridge import genome_to_graph_data

    graphs = []
    # tanh(gradient) twice, entering the update with 0.1 and 0.2; the second rule swaps the two keys
    for weight_of_node_7, weight_of_node_8 in ((0.1, 0.2), (0.2, 0.1)):
        rule = empty_rule()
        for node_key, weight in ((7, weight_of_node_7), (8, weight_of_node_8)):
            set_node(rule, node_key, activation="tanh")
            connect(rule, "gradient", node_key, 1.0)
            connect(rule, node_key, "parameter_update", weight)
        graphs.append(genome_to_graph_data(rule))
    assert graphs[0].node_types.tolist() == graphs[1].node_types.tolist()
    assert graphs[0].edge_index.tolist() == graphs[1].edge_index.tolist()
    assert graphs[0].node_attributes == graphs[1].node_attributes


def _hand_built_graph(nodes_after_the_inputs, edges):
    """Node types, edges and attributes of the eight input pins followed by ``nodes_after_the_inputs``."""
    from update_rule_vae_bridge import INPUT_NODE_TYPES, register_update_rule_vocabulary

    type_index_by_name = register_update_rule_vocabulary()
    type_names = list(INPUT_NODE_TYPES) + [type_name for type_name, _ in nodes_after_the_inputs]
    node_attributes = [{} for _ in INPUT_NODE_TYPES] + [dict(attributes) for _, attributes in nodes_after_the_inputs]
    node_types = torch.tensor([type_index_by_name[type_name] for type_name in type_names], dtype=torch.long)
    return node_types, torch.tensor(edges, dtype=torch.long).t(), node_attributes


WEIGHT_OF_MINUS_ONE_TENTH = ("update_rule::weight", {"weight_sign": -1.0, "weight_log10": -1.0})
SUM_NODE = ("update_rule::node::sum::identity", {})
UPDATE_PIN = ("update_rule::output::parameter_update", {})
STATE_PIN = ("update_rule::output::next_state_0", {})


def test_hand_built_graph_is_read_as_sgd_without_repairs(neat_config):
    from update_rule_vae_bridge import graph_to_genome, structure_form

    config = neat_config
    # gradient (node 0) -> weight (8) -> sum node (9) -> pin (10)
    graph = _hand_built_graph([WEIGHT_OF_MINUS_ONE_TENTH, SUM_NODE, UPDATE_PIN], [[0, 8], [8, 9], [9, 10]])
    genome, report = graph_to_genome(*graph, config.genome_config, genome_key=1)
    assert not report.repairs
    assert describe_update_rule(genome) == "parameter_update = -0.1*gradient"
    assert set(genome.nodes) == set(OUTPUT_KEY_BY_NAME.values())  # the unused state outputs are constant zero
    assert structure_form(genome) == structure_form(build_seed_genomes(config.genome_config)["sgd"])


def test_decoding_counts_each_repair(neat_config):
    from update_rule_vae_bridge import graph_to_genome

    config = neat_config
    update_key = OUTPUT_KEY_BY_NAME["parameter_update"]
    state_key = OUTPUT_KEY_BY_NAME["next_state_0"]
    gradient_key = INPUT_KEY_BY_NAME["gradient"]

    # a direct edge between two computing nodes is a connection of weight 1
    graph = _hand_built_graph(
        [WEIGHT_OF_MINUS_ONE_TENTH, SUM_NODE, ("update_rule::node::sum::tanh", {}), UPDATE_PIN],
        [[0, 8], [8, 9], [9, 10], [10, 11]],
    )
    genome, report = graph_to_genome(*graph, config.genome_config, genome_key=1, first_hidden_key=50)
    assert report.repairs == {"direct edge read as weight 1": 1}
    assert genome.connections[(50, update_key)].weight == pytest.approx(1.0)
    assert genome.connections[(gradient_key, 50)].weight == pytest.approx(-0.1)

    # a pin that only a weight node feeds becomes a sum node
    graph = _hand_built_graph([WEIGHT_OF_MINUS_ONE_TENTH, UPDATE_PIN], [[0, 8], [8, 9]])
    genome, report = graph_to_genome(*graph, config.genome_config, genome_key=1)
    assert report.repairs == {"output pin without a computing node: read as a sum node": 1}
    assert describe_update_rule(genome) == "parameter_update = -0.1*gradient"

    # one node feeds two pins: the second output is a copy of the first
    graph = _hand_built_graph(
        [WEIGHT_OF_MINUS_ONE_TENTH, SUM_NODE, UPDATE_PIN, STATE_PIN], [[0, 8], [8, 9], [9, 10], [9, 11]]
    )
    genome, report = graph_to_genome(*graph, config.genome_config, genome_key=1)
    assert report.repairs == {"node feeds two output pins: second output copies it": 1}
    assert genome.connections[(update_key, state_key)].weight == pytest.approx(1.0)
    assert genome.connections[(gradient_key, update_key)].weight == pytest.approx(-0.1)

    # of two pins for one output the first counts, and an edge out of a pin is dropped
    graph = _hand_built_graph(
        [WEIGHT_OF_MINUS_ONE_TENTH, SUM_NODE, UPDATE_PIN, SUM_NODE, UPDATE_PIN],
        [[0, 8], [8, 9], [9, 10], [10, 11], [11, 12]],
    )
    genome, report = graph_to_genome(*graph, config.genome_config, genome_key=1, first_hidden_key=50)
    assert report.repairs == {"second pin of an output ignored": 1, "edge out of an output pin dropped": 1}
    assert (gradient_key, update_key) in genome.connections
    assert not [connection_key for connection_key in genome.connections if 50 in connection_key]
