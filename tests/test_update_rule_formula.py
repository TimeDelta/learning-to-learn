"""The printed formula of a rule determines the rule: the text is executed and compared with the interpreter."""

import copy
import functools
import random
import re

import pytest
import torch
from update_rule_test_helpers import connect, empty_rule, load_update_rule_config, quadratic_loss, run_rule, set_node

from update_rule_graph import (
    ACTIVATION_FUNCTIONS,
    AGGREGATION_FUNCTIONS,
    OUTPUT_KEY_BY_NAME,
    PIN_NAME_BY_KEY,
    SEED_RULES,
    STATE_SLOT_COUNT,
    build_seed_genomes,
    describe_update_rule,
    live_incoming_connections,
    scale_update,
)

# The functions as the docstring of describe_update_rule defines them, written again here so that the test
# does not take them from the module under test.
FUNCTIONS_OF_THE_FORMULA = {
    "square": lambda value: value * value,
    "sqrt": lambda value: torch.sqrt(torch.abs(value)),
    "reciprocal": lambda value: torch.where(value < 0, -1.0, 1.0) / torch.clamp(torch.abs(value), min=1e-12),
    "sign": torch.sign,
    "abs": torch.abs,
    "exp": lambda value: torch.exp(torch.clamp(value, min=-30.0, max=30.0)),
    "log": lambda value: torch.log(torch.abs(value) + 1e-12),
    "tanh": torch.tanh,
    "clamp": lambda value: torch.clamp(value, min=-1.0, max=1.0),
}


@pytest.fixture(scope="module")
def neat_config():
    return load_update_rule_config()


def _names_of_the_formula(data_type):
    def as_tensor(value):
        return torch.as_tensor(value, dtype=data_type)

    names = {
        function_name: (lambda value, function=function: function(as_tensor(value)))
        for function_name, function in FUNCTIONS_OF_THE_FORMULA.items()
    }
    names["max"] = lambda *values: functools.reduce(torch.maximum, [as_tensor(value) for value in values])
    names["min"] = lambda *values: functools.reduce(torch.minimum, [as_tensor(value) for value in values])
    return names


def run_printed_formula(formula_text, initial_values, step_count, loss_function=quadratic_loss):
    """Train with the rule that the text describes; return the parameters after every step.

    Every line ``name = expression`` is evaluated by Python in the order of the text, with the inputs of the
    rule, the functions above and the names of earlier lines. Nothing is taken from the genome.
    """
    assignments = [line.split(" = ", 1) for line in formula_text.splitlines()]
    data_type = initial_values[0].dtype
    values = [value.clone() for value in initial_values]
    state_slots = [[torch.zeros_like(value) for _ in range(STATE_SLOT_COUNT)] for value in values]
    previous_loss = torch.zeros((), dtype=data_type)
    parameters_after_each_step = []
    for step_number in range(1, step_count + 1):
        leaves = [value.clone().requires_grad_(True) for value in values]
        loss = loss_function(leaves)
        gradients = torch.autograd.grad(loss, leaves)
        new_values = []
        for tensor_index, (parameter, gradient) in enumerate(zip(values, gradients)):
            names = _names_of_the_formula(data_type)
            names.update(
                gradient=gradient,
                parameter=parameter,
                loss=loss.detach(),
                previous_loss=previous_loss,
                step=torch.tensor(float(step_number), dtype=data_type),
            )
            for slot_index in range(STATE_SLOT_COUNT):
                names[f"state_{slot_index}"] = state_slots[tensor_index][slot_index]
            for name, expression in assignments:
                names[name] = torch.as_tensor(eval(expression, {"__builtins__": {}}, names), dtype=data_type)
            new_values.append(parameter + names["parameter_update"].expand_as(parameter))
            for slot_index in range(STATE_SLOT_COUNT):
                if f"next_state_{slot_index}" in names:
                    state_slots[tensor_index][slot_index] = names[f"next_state_{slot_index}"].expand_as(parameter)
        values = new_values
        previous_loss = loss.detach()
        parameters_after_each_step.append([value.clone() for value in values])
    return parameters_after_each_step


def assert_the_formula_gives_the_steps_of_the_interpreter(genome, genome_config, step_count=6):
    torch.manual_seed(0)
    initial_values = [torch.randn(3, 2, dtype=torch.float64), torch.randn(4, dtype=torch.float64)]
    formula_text = describe_update_rule(genome)
    expected = run_rule(genome, genome_config, initial_values, step_count)
    actual = run_printed_formula(formula_text, initial_values, step_count)
    for step_index, (expected_step, actual_step) in enumerate(zip(expected, actual)):
        for expected_value, actual_value in zip(expected_step, actual_step):
            torch.testing.assert_close(
                actual_value,
                expected_value,
                rtol=1e-9,
                atol=1e-12,
                equal_nan=True,
                msg=lambda message: f"step {step_index + 1} of\n{formula_text}\n{message}",
            )


def test_the_functions_of_the_formula_are_those_of_the_interpreter():
    assert set(FUNCTIONS_OF_THE_FORMULA) | {"identity"} == set(ACTIVATION_FUNCTIONS)
    assert set(AGGREGATION_FUNCTIONS) == {"sum", "product", "max", "min"}
    values = torch.tensor(
        [-1e13, -40.0, -2.5, -1.0, -1e-13, 0.0, 1e-13, 0.3, 1.0, 2.5, 40.0, 1e13], dtype=torch.float64
    )
    for function_name, function in FUNCTIONS_OF_THE_FORMULA.items():
        torch.testing.assert_close(function(values), ACTIVATION_FUNCTIONS[function_name](values), rtol=0, atol=0)


@pytest.mark.parametrize("seed_name", sorted(SEED_RULES))
def test_the_printed_formula_of_a_seed_gives_the_steps_of_the_interpreter(seed_name, neat_config):
    seed = build_seed_genomes(neat_config.genome_config)[seed_name]
    assert_the_formula_gives_the_steps_of_the_interpreter(seed, neat_config.genome_config, step_count=12)


def _assert_a_hidden_node_has_a_named_line_exactly_when_it_is_used_more_than_once(genome):
    text = describe_update_rule(genome)
    lines = text.split("\n")
    use_count = {}
    for node_inputs in live_incoming_connections(genome).values():
        for source_key, _ in node_inputs:
            use_count[source_key] = use_count.get(source_key, 0) + 1
    hidden_keys = [node_key for node_key in live_incoming_connections(genome) if node_key not in PIN_NAME_BY_KEY]
    for node_key in hidden_keys:
        name = f"n{node_key}"
        named_lines = [index for index, line in enumerate(lines) if line.startswith(f"{name} = ")]
        if use_count.get(node_key, 0) > 1:
            (named_line,) = named_lines
            # every use reads the name; an output that another node reads is written out there, so its uses
            # can add more
            later_text = "\n".join(lines[named_line + 1 :])
            assert len(re.findall(rf"\b{name}\b", later_text)) >= use_count[node_key], (name, text)
        else:
            assert named_lines == [] and not re.search(rf"\b{name}\b", text), (name, text)


def test_a_hidden_node_used_more_than_once_gets_its_own_line_and_is_written_out_nowhere_else(neat_config):
    seeds = build_seed_genomes(neat_config.genome_config)
    for seed in seeds.values():
        _assert_a_hidden_node_has_a_named_line_exactly_when_it_is_used_more_than_once(seed)
    # the two moments of adam are each read by the update and written to their state slot
    adam_lines = describe_update_rule(seeds["adam"]).split("\n")
    assert sum(bool(re.match(r"n\d+ = ", line)) for line in adam_lines) == 2
    assert [line.split(" = ")[0] for line in adam_lines][2:] == ["parameter_update", "next_state_0", "next_state_1"]
    random.seed(12)
    for seed in seeds.values():
        for _ in range(10):
            child = copy.deepcopy(seed)
            for _ in range(4):
                child.mutate(neat_config.genome_config)
            _assert_a_hidden_node_has_a_named_line_exactly_when_it_is_used_more_than_once(child)


def test_a_constant_state_output_that_is_read_is_printed(neat_config):
    sgd = build_seed_genomes(neat_config.genome_config)["sgd"]
    rule = copy.deepcopy(sgd)
    rule.nodes[OUTPUT_KEY_BY_NAME["next_state_2"]].bias = 0.5
    connect(rule, "state_2", "parameter_update", 0.01)
    assert describe_update_rule(rule) == "parameter_update = 0.01*state_2 + -0.1*gradient\nnext_state_2 = 0.5"
    assert_the_formula_gives_the_steps_of_the_interpreter(rule, neat_config.genome_config)

    # The constant of a node without input is activation(bias), whatever the bias.
    rule.nodes[OUTPUT_KEY_BY_NAME["next_state_2"]].bias = 0.0
    rule.nodes[OUTPUT_KEY_BY_NAME["next_state_2"]].activation = "exp"
    assert describe_update_rule(rule) == "parameter_update = 0.01*state_2 + -0.1*gradient\nnext_state_2 = exp(0)"
    assert_the_formula_gives_the_steps_of_the_interpreter(rule, neat_config.genome_config)


def test_an_update_that_is_a_constant_is_printed(neat_config):
    rule = empty_rule()
    rule.nodes[OUTPUT_KEY_BY_NAME["parameter_update"]].bias = 0.25
    assert describe_update_rule(rule) == "parameter_update = 0.25"
    assert_the_formula_gives_the_steps_of_the_interpreter(rule, neat_config.genome_config)
    assert describe_update_rule(empty_rule()) == "parameter_update = 0"


def test_numbers_are_printed_so_that_they_read_back_exactly(neat_config):
    sgd = build_seed_genomes(neat_config.genome_config)["sgd"]
    random_generator = random.Random(0)
    weights = [0.1 + 0.2, 1.0 - 0.9, 1e-16, -3.0, 1.00001, 123456789.125, 2.0**-40]
    weights += [random_generator.uniform(-30.0, 30.0) for _ in range(50)]
    weights += [10.0 ** random_generator.uniform(-12.0, 1.0) for _ in range(50)]
    formulas = set()
    for weight in weights:
        rule = copy.deepcopy(sgd)
        next(iter(rule.connections.values())).weight = weight
        formula_text = describe_update_rule(rule)
        prefix, suffix = "parameter_update = ", "*gradient"
        assert formula_text.startswith(prefix) and formula_text.endswith(suffix)
        assert float(formula_text[len(prefix) : -len(suffix)]) == weight
        formulas.add(formula_text)
    assert len(formulas) == len(set(weights))
    whole = copy.deepcopy(sgd)
    next(iter(whole.connections.values())).weight = -3.0
    assert describe_update_rule(whole) == "parameter_update = -3*gradient"
    # Two update scales that differ in the sixth digit give two texts.
    assert describe_update_rule(scale_update(sgd, 1.00001)) == "parameter_update = 1.00001*(-0.1*gradient)"


def test_a_node_with_a_bias_is_put_in_parentheses_before_it_is_multiplied(neat_config):
    rule = empty_rule()
    shifted_gradient = set_node(rule, 300, bias=0.5)
    connect(rule, "gradient", shifted_gradient, 1.0)
    connect(rule, shifted_gradient, "parameter_update", -0.1)
    assert describe_update_rule(rule) == "parameter_update = -0.1*(0.5 + gradient)"
    assert_the_formula_gives_the_steps_of_the_interpreter(rule, neat_config.genome_config)

    in_a_product = empty_rule()
    shifted_gradient = set_node(in_a_product, 300, bias=0.5)
    connect(in_a_product, "gradient", shifted_gradient, 2.0)
    product = set_node(in_a_product, 301, aggregation="product", response=-0.5, bias=0.125)
    connect(in_a_product, shifted_gradient, product, 1.0)
    connect(in_a_product, "parameter", product, 1.0)
    connect(in_a_product, product, "parameter_update", 0.01)
    assert (
        describe_update_rule(in_a_product) == "parameter_update = 0.01*(0.125 + -0.5*(parameter * (0.5 + 2*gradient)))"
    )
    assert_the_formula_gives_the_steps_of_the_interpreter(in_a_product, neat_config.genome_config)


def test_every_aggregation_activation_and_node_attribute_is_printed_as_it_is_computed(neat_config):
    rule = empty_rule()
    largest = set_node(rule, 300, aggregation="max", activation="tanh", bias=-0.25, response=1.5)
    for source, weight in (("gradient", 1.0), ("parameter", -2.0), ("state_0", 0.5)):
        connect(rule, source, largest, weight)
    smallest = set_node(rule, 301, aggregation="min", activation="abs")
    for source, weight in (("gradient", 1.0), ("loss", 0.01), (largest, 1.0)):
        connect(rule, source, smallest, weight)
    constant = set_node(rule, 302, activation="log", bias=0.75, aggregation="product", response=4.0)
    product = set_node(rule, 303, aggregation="product", activation="clamp")
    for source, weight in ((largest, 1.0), (smallest, 3.0), (constant, 1.0), ("step", 0.1)):
        connect(rule, source, product, weight)
    one_input_with_another_aggregation = set_node(rule, 304, aggregation="min", activation="reciprocal", bias=2.0)
    connect(rule, "previous_loss", one_input_with_another_aggregation, 1.0)
    connect(rule, product, "parameter_update", -0.05)
    connect(rule, one_input_with_another_aggregation, "parameter_update", -0.001)
    connect(rule, smallest, "next_state_0", 1.0)
    # An output that feeds another output: the decoder of the VAE bridge can produce this.
    connect(rule, "parameter_update", "next_state_1", 0.5)
    connect(rule, "state_1", "parameter_update", 0.1)
    rule.nodes[OUTPUT_KEY_BY_NAME["next_state_1"]].activation = "sqrt"
    formula_text = describe_update_rule(rule)
    for expected_part in ("max(", "min(", "tanh(", "abs(", "log(0.75)", "clamp(", "reciprocal(2 + previous_loss)"):
        assert expected_part in formula_text, formula_text
    assert_the_formula_gives_the_steps_of_the_interpreter(rule, neat_config.genome_config)


def test_the_printed_formula_of_mutated_rules_gives_the_steps_of_the_interpreter(neat_config):
    seeds = build_seed_genomes(neat_config.genome_config)
    random.seed(11)
    random_generator = random.Random(5)
    activation_names = sorted(ACTIVATION_FUNCTIONS)
    aggregation_names = sorted(AGGREGATION_FUNCTIONS)
    formulas = set()
    for seed_name in sorted(seeds):
        for _ in range(12):
            child = copy.deepcopy(seeds[seed_name])
            for _ in range(random_generator.randint(1, 8)):
                child.mutate(neat_config.genome_config)
            # Attributes that the mutation operators change rarely or never.
            for node in child.nodes.values():
                if random_generator.random() < 0.3:
                    node.bias = random_generator.uniform(-1.0, 1.0)
                if random_generator.random() < 0.2:
                    node.response = random_generator.choice([-1.0, 0.5, 2.0])
                if random_generator.random() < 0.2:
                    node.activation = random_generator.choice(activation_names)
                if random_generator.random() < 0.2:
                    node.aggregation = random_generator.choice(aggregation_names)
            formulas.add(describe_update_rule(child))
            assert_the_formula_gives_the_steps_of_the_interpreter(child, neat_config.genome_config, step_count=4)
    assert len(formulas) > 100
