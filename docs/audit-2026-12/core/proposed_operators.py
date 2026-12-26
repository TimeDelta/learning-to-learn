"""Scratch prototype of the operator changes proposed in audit finding core-2 (nothing in the repository is changed).

Differences from update_rule_graph.UpdateRuleGenome under neat-config-update-rules:
  1. weights mutate as before (LogScaleConnectionGene, weight_mutate_rate per connection);
  2. every other change is ONE event per child with probability EVENT_PROBABILITY, instead of independent
     per-gene draws whose number grows with the genome (so an Adam-sized child is no longer 87% likely to
     carry a non-weight change);
  3. a new connection starts with magnitude 10**U(-4, -2) and a random sign instead of N(0, 0.1);
  4. add_node only splits enabled connections (neat-python also splits disabled ones, which duplicates a path);
  5. enabled flags are not flipped at random (the config copy sets enabled_mutate_rate = 0).
The class is named UpdateRuleGenome so that neat.Config finds the [UpdateRuleGenome] section.
"""
import random

import update_rule_graph as urg

EVENT_PROBABILITY = 0.3
EVENTS = ["add_connection", "add_node", "activation", "aggregation", "bias", "delete_connection", "delete_node"]
EVENT_WEIGHTS = [0.30, 0.20, 0.20, 0.10, 0.10, 0.07, 0.03]


class UpdateRuleGenome(urg.UpdateRuleGenome):
    def mutate(self, config):
        for connection in self.connections.values():
            connection.mutate(config)
        if random.random() >= EVENT_PROBABILITY:
            return
        event = random.choices(EVENTS, weights=EVENT_WEIGHTS)[0]
        if event == "add_connection":
            self.mutate_add_connection(config)
        elif event == "add_node":
            self.mutate_add_node(config)
        elif event == "delete_connection":
            self.mutate_delete_connection()
        elif event == "delete_node":
            self.mutate_delete_node(config)
        elif event == "activation":
            node = random.choice(list(self.nodes.values()))
            node.activation = random.choice([name for name in urg.ACTIVATION_FUNCTIONS if name != node.activation])
        elif event == "aggregation":
            fan_in = {}
            for (source, target), connection in self.connections.items():
                if connection.enabled:
                    fan_in[target] = fan_in.get(target, 0) + 1
            candidates = [node for key, node in self.nodes.items() if fan_in.get(key, 0) >= 2]
            if candidates:  # an aggregation change on a one-input node changes nothing
                node = random.choice(candidates)
                node.aggregation = random.choice([name for name in urg.AGGREGATION_FUNCTIONS if name != node.aggregation])
        elif event == "bias":
            node = random.choice(list(self.nodes.values()))
            node.bias = max(config.bias_min_value, min(config.bias_max_value, node.bias + random.gauss(0.0, config.bias_mutate_power)))

    def mutate_add_connection(self, config):
        before = set(self.connections)
        super().mutate_add_connection(config)
        for key in set(self.connections) - before:
            self.connections[key].weight = random.choice((-1.0, 1.0)) * 10.0 ** random.uniform(-4.0, -2.0)

    def mutate_add_node(self, config):
        enabled = [connection for connection in self.connections.values() if connection.enabled]
        if not enabled:
            return
        split = random.choice(enabled)
        new_key = config.get_new_node_key(self.nodes)
        self.nodes[new_key] = self.create_node(config, new_key)
        split.enabled = False
        source, target = split.key
        self.add_connection(config, source, new_key, 1.0, True)
        self.add_connection(config, new_key, target, split.weight, True)
