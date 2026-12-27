"""Proposed additional tests for update_rule_graph.py (written by the core audit; lives in scratch only).

Drop into tests/ as test_update_rule_graph_extra.py. Every test passes on commit 47a686e (the files under test are unchanged since 57d8c65). The file was
checked by fault injection (q5_mutation_testing.py --tests this file): see the audit finding core-6.
"""
import copy
import itertools
import math
import random
import warnings

import neat
import pytest
import torch

import update_rule_graph as urg
from update_rule_graph import (
    INPUT_KEY_BY_NAME,
    OUTPUT_KEY_BY_NAME,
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


def _quadratic_loss(parameters, scale=1.0):
    return scale * sum(((parameter - 0.5) ** 2 * (index + 1)).sum() for index, parameter in enumerate(parameters))


def _initial_values():
    torch.manual_seed(0)
    return [torch.randn(3, 2), torch.randn(4)]


def _run_rule(genome, genome_config, initial_values, step_count, loss_scale=1.0):
    optimizer = UpdateRuleOptimizer(genome, genome_config)
    values = {f"p{index}": value.clone() for index, value in enumerate(initial_values)}
    previous_loss = torch.zeros(())
    for _ in range(step_count):
        leaves = {name: value.clone().requires_grad_(True) for name, value in values.items()}
        loss = _quadratic_loss(list(leaves.values()), loss_scale)
        gradients = torch.autograd.grad(loss, list(leaves.values()))
        values = optimizer.step(
            loss.detach(), previous_loss, [(name, leaf.detach()) for name, leaf in leaves.items()], gradients
        )
        previous_loss = loss.detach()
    return list(values.values())


def _run_torch(make_optimizer, initial_values, step_count, loss_scale=1.0):
    parameters = [torch.nn.Parameter(value.clone()) for value in initial_values]
    optimizer = make_optimizer(parameters)
    for _ in range(step_count):
        optimizer.zero_grad()
        _quadratic_loss(parameters, loss_scale).backward()
        optimizer.step()
    return [parameter.detach() for parameter in parameters]


def _run_reference(step_function, initial_values, step_count):
    values = [value.clone() for value in initial_values]
    states = [dict() for _ in values]
    for step in range(1, step_count + 1):
        leaves = [value.clone().requires_grad_(True) for value in values]
        gradients = torch.autograd.grad(_quadratic_loss(leaves), leaves)
        values = [
            step_function(state, leaf.detach(), gradient, step)
            for state, leaf, gradient in zip(states, leaves, gradients)
        ]
    return values


def _assert_close(expected, actual, rtol=2e-4, atol=2e-5):
    for expected_value, actual_value in zip(expected, actual):
        assert torch.allclose(expected_value, actual_value, rtol=rtol, atol=atol)


# name -> factory(learning_rate) of the torch optimizer with the seed's other hyperparameters
TORCH_FACTORIES = {
    "sgd": lambda lr: (lambda p: torch.optim.SGD(p, lr=lr)),
    "momentum": lambda lr: (lambda p: torch.optim.SGD(p, lr=lr, momentum=0.9)),
    "nesterov": lambda lr: (lambda p: torch.optim.SGD(p, lr=lr, momentum=0.9, nesterov=True)),
    "adagrad": lambda lr: (lambda p: torch.optim.Adagrad(p, lr=lr, eps=1e-10)),
    "rmsprop": lambda lr: (lambda p: torch.optim.RMSprop(p, lr=lr, alpha=0.99, eps=1e-8)),
    "adam": lambda lr: (lambda p: torch.optim.Adam(p, lr=lr, betas=(0.9, 0.999), eps=1e-8)),
    "adamw": lambda lr: (lambda p: torch.optim.AdamW(p, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)),
}


# --------------------------------------------------------------------------------------------------
# Seeds
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed_name", sorted(TORCH_FACTORIES))
@pytest.mark.parametrize("factor", [1.0, 0.3, 5.0])
def test_scaled_seed_matches_torch_at_the_scaled_learning_rate_for_60_steps(seed_name, factor, seeds, neat_config):
    """Covers scale_learning_rate on rules with state, AdamW's decay edge and the exp clamp past step 12."""
    if seed_name == "sgd" and factor == 5.0:
        pytest.skip("lr 0.5 is the stability limit of this quadratic")
    learning_rate = urg.SEED_RULES[seed_name][1] * factor
    expected = _run_torch(TORCH_FACTORIES[seed_name](learning_rate), _initial_values(), 60)
    actual = _run_rule(scale_learning_rate(seeds[seed_name], factor), neat_config.genome_config, _initial_values(), 60)
    _assert_close(expected, actual)


@pytest.mark.parametrize("seed_name", ["adagrad", "rmsprop", "adam", "adamw"])
def test_adaptive_seed_matches_torch_when_gradients_are_tiny(seed_name, seeds, neat_config):
    """With gradients near 1e-9 epsilon dominates the denominator, so its value and its place are tested."""
    learning_rate = urg.SEED_RULES[seed_name][1]
    expected = _run_torch(TORCH_FACTORIES[seed_name](learning_rate), _initial_values(), 20, loss_scale=1e-9)
    actual = _run_rule(seeds[seed_name], neat_config.genome_config, _initial_values(), 20, loss_scale=1e-9)
    moved = max(float((e - s).abs().max()) for e, s in zip(expected, _initial_values()))
    assert moved > 1e-5  # the reference really moved, so the comparison is not vacuous
    _assert_close(expected, actual, rtol=1e-4, atol=moved * 1e-2)


def test_sign_sgd_matches_its_definition(seeds, neat_config):
    expected = _run_reference(lambda state, p, g, step: p - 0.01 * torch.sign(g), _initial_values(), 60)
    _assert_close(expected, _run_rule(seeds["sign_sgd"], neat_config.genome_config, _initial_values(), 60))


def test_lion_matches_chen_et_al_2023(seeds, neat_config):
    learning_rate, beta1, beta2 = 0.1, 0.9, 0.99  # large enough that gradients change sign within 60 steps

    def lion(state, p, g, step):
        momentum = state.get("m", torch.zeros_like(p))
        new_p = p - learning_rate * torch.sign(beta1 * momentum + (1 - beta1) * g)
        state["m"] = beta2 * momentum + (1 - beta2) * g
        return new_p

    expected = _run_reference(lion, _initial_values(), 60)
    scaled = scale_learning_rate(seeds["lion"], learning_rate / urg.SEED_RULES["lion"][1])
    _assert_close(expected, _run_rule(scaled, neat_config.genome_config, _initial_values(), 60))
    sign_only = _run_reference(lambda state, p, g, step: p - learning_rate * torch.sign(g), _initial_values(), 60)
    assert not torch.allclose(sign_only[0], expected[0], atol=1e-3)  # the momentum term matters on this run


def test_adabelief_matches_the_centered_second_moment(seeds, neat_config):
    """Zhuang et al. 2020 without the '+ eps' inside s_t (the reference implementation's eps=1e-16 limit)."""
    learning_rate, beta1, beta2, epsilon = 0.001, 0.9, 0.999, 1e-8

    def adabelief(state, p, g, step):
        m = beta1 * state.get("m", torch.zeros_like(p)) + (1 - beta1) * g
        s = beta2 * state.get("s", torch.zeros_like(p)) + (1 - beta2) * (g - m) ** 2
        state["m"], state["s"] = m, s
        return p - learning_rate * (m / (1 - beta1**step)) / (torch.sqrt(s / (1 - beta2**step)) + epsilon)

    expected = _run_reference(adabelief, _initial_values(), 60)
    actual = _run_rule(seeds["adabelief"], neat_config.genome_config, _initial_values(), 60)
    _assert_close(expected, actual, rtol=1e-4, atol=2e-6)


def test_seed_complexities_and_keys(seeds, neat_config):
    assert {name: rule_complexity(genome) for name, genome in seeds.items()} == {
        "sgd": 1, "sign_sgd": 3, "momentum": 5, "nesterov": 8, "adagrad": 14, "rmsprop": 14,
        "adam": 32, "adamw": 33, "adabelief": 33, "lion": 8,
    }  # fmt: skip
    hidden_keys = [key for genome in seeds.values() for key in genome.nodes if key >= len(urg.OUTPUT_NAMES)]
    assert len(hidden_keys) == len(set(hidden_keys))
    assert neat_config.genome_config.get_new_node_key(seeds["sgd"].nodes) > max(hidden_keys)


def test_scale_learning_rate_touches_only_the_learning_rate_edges(seeds):
    for name, seed in seeds.items():
        scaled = scale_learning_rate(seed, 0.5)
        for key, connection in seed.connections.items():
            expected = connection.weight * (0.5 if key in seed.learning_rate_connection_keys else 1.0)
            assert scaled.connections[key].weight == pytest.approx(expected), (name, key)
    assert len(seeds["adamw"].learning_rate_connection_keys) == 2  # direction and decoupled weight decay


# --------------------------------------------------------------------------------------------------
# Interpreter
# --------------------------------------------------------------------------------------------------
def _builder(neat_config, key=1):
    return urg._RuleBuilder(neat_config.genome_config, key, itertools.count(100_000))


def _one_step(genome, neat_config, parameter, gradient, loss=1.0, previous_loss=2.0, steps=1):
    optimizer = UpdateRuleOptimizer(genome, neat_config.genome_config)
    current = {"w": parameter.clone()}
    for _ in range(steps):
        current = optimizer.step(torch.tensor(loss), torch.tensor(previous_loss), list(current.items()), [gradient])
    return current["w"], optimizer


PROBE = torch.tensor([-2.0, -0.5, 0.0, 0.5, 100.0])
EXPECTED_ACTIVATION = {
    "identity": PROBE,
    "square": PROBE**2,
    "sqrt": torch.sqrt(PROBE.abs()),
    "reciprocal": torch.tensor([-0.5, -2.0, 1.0 / urg.RECIPROCAL_FLOOR, 2.0, 0.01]),
    "sign": torch.tensor([-1.0, -1.0, 0.0, 1.0, 1.0]),
    "abs": PROBE.abs(),
    "exp": torch.exp(torch.tensor([-2.0, -0.5, 0.0, 0.5, urg.EXPONENT_CLAMP])),
    "log": torch.log(PROBE.abs() + urg.RECIPROCAL_FLOOR),
    "tanh": torch.tanh(PROBE),
    "clamp": torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0]),
}


@pytest.mark.parametrize("activation", sorted(urg.ACTIVATION_FUNCTIONS))
def test_activation_values(activation, neat_config):
    builder = _builder(neat_config)
    node = builder.node([("gradient", 1.0)], activation=activation)
    builder.output("parameter_update", [(node, 1.0)])
    value, _ = _one_step(builder.finish(), neat_config, torch.zeros(5), PROBE)
    assert torch.isfinite(value).all()
    assert torch.allclose(value, EXPECTED_ACTIVATION[activation], rtol=1e-5)


@pytest.mark.parametrize(
    "aggregation, expected",
    [("sum", [2.5, -1.0]), ("product", [-4.5, 4.0]), ("max", [3.0, 2.0]), ("min", [-1.5, -2.0])],
)
def test_aggregation_of_three_weighted_inputs(aggregation, expected, neat_config):
    builder = _builder(neat_config)
    node = builder.node([("gradient", 1.0), ("parameter", -0.5), ("state_0", 2.0)], aggregation=aggregation)
    builder.output("parameter_update", [(node, 1.0)])
    builder.output("next_state_0", [("gradient", 2.0)])
    genome = builder.finish()
    optimizer = UpdateRuleOptimizer(genome, neat_config.genome_config)
    values = optimizer.evaluate_graph(
        {
            INPUT_KEY_BY_NAME["gradient"]: torch.tensor([3.0, -2.0]),
            INPUT_KEY_BY_NAME["parameter"]: torch.tensor([3.0, -4.0]),
            INPUT_KEY_BY_NAME["state_0"]: torch.tensor([0.5, -0.5]),
            **{INPUT_KEY_BY_NAME[name]: torch.zeros(()) for name in ("loss", "previous_loss", "step")},
            **{INPUT_KEY_BY_NAME[name]: torch.zeros(2) for name in ("state_1", "state_2")},
        }
    )
    # inputs after weights: gradient [3, -2], -0.5*parameter [-1.5, 2], 2*state_0 [1, -1]
    assert torch.allclose(values[node], torch.tensor(expected))


def test_bias_response_and_constant_nodes(neat_config):
    builder = _builder(neat_config)
    node = builder.node([("gradient", 1.0)], activation="square", bias=0.5)
    constant = builder.node([], activation="exp", bias=0.0)  # no input: the constant exp(0) = 1
    builder.output("parameter_update", [(node, 1.0), (constant, 10.0)])
    genome = builder.finish()
    genome.nodes[node].response = 3.0
    value, _ = _one_step(genome, neat_config, torch.zeros(2), torch.tensor([1.0, -2.0]))
    assert torch.allclose(value, torch.tensor([(0.5 + 3.0) ** 2 + 10.0, (0.5 - 6.0) ** 2 + 10.0]))
    assert "0.5 + " in describe_update_rule(genome) and "3*(" in describe_update_rule(genome)


def test_scalar_inputs_step_counter_and_state_slots(neat_config):
    builder = _builder(neat_config)
    builder.output("parameter_update", [("loss", 1.0), ("previous_loss", 10.0), ("step", 100.0), ("state_2", 1.0)])
    builder.output("next_state_0", [("gradient", 1.0)])
    builder.output("next_state_1", [("gradient", 2.0)])
    builder.output("next_state_2", [("gradient", 3.0)])
    genome = builder.finish()
    gradient = torch.tensor([1.0, -1.0])
    value, optimizer = _one_step(genome, neat_config, torch.zeros(2), gradient, loss=3.0, previous_loss=4.0, steps=2)
    # step 1: 3 + 40 + 100 + 0; step 2: 3 + 40 + 200 + 3*gradient
    assert torch.allclose(value, torch.tensor([143.0 + 243.0 + 3.0, 143.0 + 243.0 - 3.0]))
    state = optimizer.state_by_parameter_name["w"]
    assert [float(slot[0]) for slot in state] == [1.0, 2.0, 3.0]
    optimizer.reset()
    assert optimizer.step_count == 0 and optimizer.state_by_parameter_name == {}


def test_reset_gives_a_repeatable_run(seeds, neat_config):
    optimizer = UpdateRuleOptimizer(seeds["adam"], neat_config.genome_config)
    parameter, gradient = torch.ones(3), torch.tensor([1.0, -2.0, 0.5])
    results = []
    for _ in range(2):
        optimizer.reset()
        current = parameter
        for _ in range(3):
            current = optimizer.step(torch.tensor(1.0), torch.tensor(1.0), [("w", current)], [gradient])["w"]
        results.append(current)
    assert torch.equal(results[0], results[1])


def test_disabled_connections_and_unreachable_nodes_are_ignored(seeds, neat_config):
    genome = copy.deepcopy(seeds["momentum"])
    state_edge = next(key for key in genome.connections if key[0] == INPUT_KEY_BY_NAME["state_0"])
    genome.connections[state_edge].enabled = False
    parameter, gradient = torch.ones(3), torch.tensor([1.0, -2.0, 0.5])
    disabled, _ = _one_step(genome, neat_config, parameter, gradient, steps=3)
    plain, _ = _one_step(scale_learning_rate(seeds["sgd"], 0.1), neat_config, parameter, gradient, steps=3)
    assert torch.allclose(disabled, plain)
    assert rule_complexity(genome) == rule_complexity(seeds["momentum"]) - 1

    builder = _builder(neat_config)
    builder.output("parameter_update", [("gradient", -0.1)])
    orphan = builder.node([("gradient", 1.0)], activation="square")
    builder.output("next_state_0", [(orphan, 1.0)])
    genome = builder.finish()
    genome.connections[(orphan, OUTPUT_KEY_BY_NAME["next_state_0"])].enabled = False
    assert rule_complexity(genome) == 1
    assert orphan not in urg.required_node_keys(genome)


def test_none_gradient_zero_dim_and_float64(seeds, neat_config):
    optimizer = UpdateRuleOptimizer(seeds["sgd"], neat_config.genome_config)
    parameter = torch.ones(2, dtype=torch.float64)
    out = optimizer.step(torch.tensor(1.0), torch.tensor(1.0), [("w", parameter)], [None])["w"]
    assert torch.equal(out, parameter) and out.dtype == torch.float64
    scalar = torch.tensor(2.0)
    out = UpdateRuleOptimizer(seeds["adam"], neat_config.genome_config).step(
        torch.tensor(1.0), torch.tensor(1.0), [("w", scalar)], [torch.tensor(0.5)]
    )["w"]
    assert out.shape == () and float(out) == pytest.approx(2.0 - 0.001, abs=1e-6)


# --------------------------------------------------------------------------------------------------
# Weight mutation
# --------------------------------------------------------------------------------------------------
def _mutated_weights(neat_config, monkeypatch, start, count):
    monkeypatch.setattr(neat_config.genome_config, "weight_mutate_rate", 1.0)
    monkeypatch.setattr(neat_config.genome_config, "enabled_mutate_rate", 0.0)
    weights = []
    for _ in range(count):
        gene = urg.LogScaleConnectionGene((-1, 0))
        gene.weight, gene.enabled = start, True
        gene.mutate(neat_config.genome_config)
        weights.append(gene.weight)
    return weights


def test_weight_mutation_is_multiplicative_and_bounded(neat_config, monkeypatch):
    random.seed(0)
    small = _mutated_weights(neat_config, monkeypatch, 1e-3, 400)
    assert all(weight != 1e-3 for weight in small)
    assert all(abs(math.log(abs(weight) / 1e-3)) < 3.0 for weight in small)  # an additive N(0, 0.35) step fails
    assert sum(weight < 0 for weight in small) < 40  # sign flips are rare
    decay = _mutated_weights(neat_config, monkeypatch, 0.99, 400)
    assert all(0.5 <= abs(weight) < 1.0 for weight in decay)
    assert len({round(weight, 6) for weight in decay}) > 100
    limit = neat_config.genome_config.weight_max_value
    assert all(abs(weight) <= limit for weight in _mutated_weights(neat_config, monkeypatch, limit, 400))


def test_most_one_mutation_children_of_the_seeds_still_learn(seeds, neat_config):
    """Guards the operators: 76% of 1000 such children lowered this loss on commit 47a686e (audit core-2)."""
    random.seed(0)
    initial_values = _initial_values()
    initial_loss = float(_quadratic_loss(initial_values))
    learned = total = 0
    for seed in seeds.values():
        for _ in range(12):
            child = copy.deepcopy(seed)
            child.mutate(neat_config.genome_config)
            final_values = _run_rule(child, neat_config.genome_config, initial_values, 20)
            final_loss = float(_quadratic_loss(final_values))
            total += 1
            learned += math.isfinite(final_loss) and final_loss < initial_loss
    assert learned / total > 0.6
