"""Which part of an update-rule genome can influence the parameter update (scratch helper).

update_rule_graph.required_node_keys keeps everything that reaches ANY output pin, so a value written to
next_state_k that nothing ever reads still counts. Here a node is live when it reaches parameter_update
directly, or reaches next_state_k for a slot k whose input pin state_k is read by a live node (fixpoint).
"""
import sys

REPO = "/home/user/learning-to-learn"
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from update_rule_graph import INPUT_KEY_BY_NAME, OUTPUT_KEY_BY_NAME, STATE_SLOT_COUNT  # noqa: E402

UPDATE_KEY = OUTPUT_KEY_BY_NAME["parameter_update"]
STATE_INPUT = {slot: INPUT_KEY_BY_NAME[f"state_{slot}"] for slot in range(STATE_SLOT_COUNT)}
STATE_OUTPUT = {slot: OUTPUT_KEY_BY_NAME[f"next_state_{slot}"] for slot in range(STATE_SLOT_COUNT)}
INPUT_NAME = {key: name for name, key in INPUT_KEY_BY_NAME.items()}


def live_nodes_and_edges(genome):
    incoming = {}
    for (source, target), connection in genome.connections.items():
        if connection.enabled:
            incoming.setdefault(target, []).append(source)
    live = set()
    live_inputs = set()
    frontier = [UPDATE_KEY]
    while frontier:
        node = frontier.pop()
        if node in live:
            continue
        live.add(node)
        for source in incoming.get(node, []):
            if source < 0:
                if source not in live_inputs:
                    live_inputs.add(source)
                    for slot, key in STATE_INPUT.items():
                        if key == source and STATE_OUTPUT[slot] not in live:
                            frontier.append(STATE_OUTPUT[slot])
            elif source not in live:
                frontier.append(source)
    edges = {
        (source, target)
        for (source, target), connection in genome.connections.items()
        if connection.enabled and target in live
    }
    return live, edges, live_inputs


def live_complexity(genome):
    live, edges, _ = live_nodes_and_edges(genome)
    hidden = sum(1 for key in live if key not in OUTPUT_KEY_BY_NAME.values())
    return hidden + len(edges)


def skeleton(genome):
    """Key-independent, weight-independent description of the live part of the rule.

    Identity/sum nodes with exactly one input (what add_node inserts) are collapsed, so a rule and the same
    rule with split edges have the same skeleton.
    """
    live, edges, _ = live_nodes_and_edges(genome)
    incoming = {}
    for source, target in edges:
        incoming.setdefault(target, []).append(source)
    cache = {}
    used_slots = set()

    def describe(key):
        if key < 0:
            name = INPUT_NAME[key]
            if name.startswith("state_"):
                slot = int(name.split("_")[1])
                used_slots.add(slot)
                return ("state", slot)  # named by slot index: a rule moved to another slot counts as different
            return ("input", name)
        if key in cache:
            return cache[key]
        node = genome.nodes[key]
        sources = incoming.get(key, [])
        if len(sources) == 1 and node.activation == "identity" and node.bias == 0.0 and node.response == 1.0:
            result = describe(sources[0])  # pass-through node (what add_node inserts; the edge weight is ignored)
        else:
            aggregation = node.aggregation if len(sources) > 1 else "one"
            result = (aggregation, node.activation, node.bias != 0.0, tuple(sorted(describe(s) for s in sources)))
        cache[key] = result
        return result

    update = describe(UPDATE_KEY)
    states = []
    visited = set()
    while True:
        pending = sorted(slot for slot in used_slots if slot not in visited)
        if not pending:
            break
        for slot in pending:
            visited.add(slot)
            if STATE_OUTPUT[slot] in live:
                states.append((slot, describe(STATE_OUTPUT[slot])))
            else:
                states.append((slot, "never written"))
    return (update, tuple(sorted(states, key=repr)))
