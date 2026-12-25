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
    SEED_RULES,
    UpdateRuleGenome,
    UpdateRuleOptimizer,
    build_seed_genomes,
    describe_update_rule,
    rule_complexity,
    scale_learning_rate,
)


@pytest.fixture(scope="module")
def neat_config():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return neat.Config(
            UpdateRuleGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            "neat-config-update-rules",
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
