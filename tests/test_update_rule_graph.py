import copy
import random
import warnings

import neat
import pytest
import torch

from evolve_update_rules import (
    INVALID_FITNESS,
    RuleScore,
    assign_pareto_fitness,
    make_problems,
    score_rule,
    structure_signature,
)
from update_rule_graph import (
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


def _run_torch_optimizer(make_optimizer, initial_values, step_count):
    parameters = [torch.nn.Parameter(value.clone()) for value in initial_values]
    optimizer = make_optimizer(parameters)
    for _ in range(step_count):
        optimizer.zero_grad()
        _quadratic_loss(parameters).backward()
        optimizer.step()
    return [parameter.detach() for parameter in parameters]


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


@pytest.mark.parametrize("seed_name", sorted(TORCH_REFERENCES))
def test_seed_rule_matches_the_torch_optimizer(seed_name, seeds, neat_config):
    torch.manual_seed(0)
    initial_values = [torch.randn(3, 2), torch.randn(4)]
    expected = _run_torch_optimizer(TORCH_REFERENCES[seed_name], initial_values, step_count=12)
    actual = _run_seed_rule(seeds[seed_name], neat_config.genome_config, initial_values, step_count=12)
    for expected_value, actual_value in zip(expected, actual):
        assert torch.allclose(expected_value, actual_value, rtol=1e-4, atol=1e-6)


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
    expected = _run_torch_optimizer(make_torch_optimizer, initial_values, step_count=12)
    actual = _run_seed_rule(genome, neat_config.genome_config, initial_values, step_count=12)
    for expected_value, actual_value in zip(expected, actual):
        assert torch.allclose(expected_value, actual_value, rtol=1e-4, atol=1e-6)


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
    """The property the TorchScript genomes lack: a mutated genome is always a runnable rule."""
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


def test_a_graph_without_a_parameter_update_node_is_rejected(neat_config):
    from update_rule_vae_bridge import UndecodableGraphError, genome_to_graph_data, graph_to_genome

    config = neat_config
    graph = genome_to_graph_data(build_seed_genomes(config.genome_config)["sgd"])
    attributes = [dict(node_attributes) for node_attributes in graph.node_attributes]
    for node_attributes in attributes:
        if node_attributes.get("output_slot") == 0.0:
            node_attributes["output_slot"] = -1.0
    with pytest.raises(UndecodableGraphError):
        graph_to_genome(graph.node_types, graph.edge_index, attributes, config.genome_config, genome_key=1)
