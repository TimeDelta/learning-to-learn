"""Verifier's own helpers (scratch only). Nothing here writes into the repository."""
import os
import sys
import warnings

REPO = "/home/user/learning-to-learn"
VERIFY = "/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify"
AUDIT = "/tmp/claude-0/s/053510900313/scratchpad/audit/core"
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import neat  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

import update_rule_graph as urg  # noqa: E402

REPO_CONFIG = os.path.join(REPO, "neat-config-update-rules")
STRUCTURAL_RATES = (
    "conn_add_prob",
    "conn_delete_prob",
    "node_add_prob",
    "node_delete_prob",
    "activation_mutate_rate",
    "aggregation_mutate_rate",
    "bias_mutate_rate",
    "enabled_mutate_rate",
)


def config_text_with(overrides):
    """Return the repository config text with ``name = value`` lines replaced (every name must be present)."""
    lines = open(REPO_CONFIG).read().split("\n")
    seen = set()
    for index, line in enumerate(lines):
        name = line.split("=")[0].strip()
        if name in overrides and "=" in line:
            lines[index] = f"{name} = {overrides[name]}"
            seen.add(name)
    missing = set(overrides) - seen
    assert not missing, missing
    return "\n".join(lines)


def write_config(file_name, overrides):
    path = os.path.join(VERIFY, file_name)
    with open(path, "w") as handle:
        handle.write(config_text_with(overrides))
    return path


def make_config(path=REPO_CONFIG, genome_class=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return neat.Config(
            genome_class or urg.UpdateRuleGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            path,
        )


# ---------------------------------------------------------------------------------------------------
# Liveness, written independently of the auditor's liveness.py
# ---------------------------------------------------------------------------------------------------
STATE_IN = {urg.INPUT_KEY_BY_NAME[f"state_{k}"]: urg.OUTPUT_KEY_BY_NAME[f"next_state_{k}"] for k in range(urg.STATE_SLOT_COUNT)}


def live_nodes(genome):
    """Nodes whose value can change parameter_update at some step (through enabled edges and state slots)."""
    incoming = {}
    for (source, target), connection in genome.connections.items():
        if connection.enabled:
            incoming.setdefault(target, []).append(source)
    live = set()
    frontier = [urg.OUTPUT_KEY_BY_NAME["parameter_update"]]
    while frontier:
        node = frontier.pop()
        if node in live:
            continue
        live.add(node)
        for source in incoming.get(node, []):
            if source >= 0:
                frontier.append(source)
            elif source in STATE_IN:
                frontier.append(STATE_IN[source])
    return live


def live_edges(genome):
    live = live_nodes(genome)
    return [key for key, connection in genome.connections.items() if connection.enabled and key[1] in live]


def live_complexity(genome):
    live = live_nodes(genome)
    hidden = sum(1 for key in live if key not in urg.PIN_NAME_BY_KEY)
    return hidden + len(live_edges(genome))


def live_shape(genome):
    """Key-free canonical form of the live part: nested (activation, aggregation-if-more-than-one-input,
    sorted child shapes), with identity one-input pass-through nodes (bias 0, response 1) collapsed.
    State reads are followed into the matching next_state output, with a depth marker for recursion."""
    incoming = {}
    for (source, target), connection in genome.connections.items():
        if connection.enabled:
            incoming.setdefault(target, []).append(source)

    def shape(node, stack):
        if node < 0:
            if node in STATE_IN:
                output = STATE_IN[node]
                if output in stack:
                    return ("state-loop", stack.index(output) - len(stack))
                return ("state", shape(output, stack + (output,)))
            return urg.PIN_NAME_BY_KEY[node]
        gene = genome.nodes[node]
        children = incoming.get(node, [])
        if (
            len(children) == 1
            and gene.activation == "identity"
            and gene.bias == 0.0
            and gene.response == 1.0
            and node not in urg.PIN_NAME_BY_KEY
        ):
            return shape(children[0], stack)
        child_shapes = tuple(sorted((repr(shape(child, stack)) for child in children)))
        aggregation = gene.aggregation if len(children) > 1 else "-"
        constant = "const" if not children else ""
        return (gene.activation, aggregation, constant, child_shapes)

    root = urg.OUTPUT_KEY_BY_NAME["parameter_update"]
    return repr(shape(root, (root,)))
