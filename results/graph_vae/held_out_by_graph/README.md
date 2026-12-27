# Graphs and split of the rules of the two encoder comparisons

This directory holds one data file for each paired encoder comparison of the README section "Graph VAE on update-rule
graphs", for the exploratory analysis that
[docs/exploration_vae_held_out.md](../../../docs/exploration_vae_held_out.md) reports. The analysis is exploratory and
not pre-registered: it was made after both comparisons had been run and reported, and it decides nothing about them.
The command `graphs` of [scripts/explore_vae_held_out.py](../../../scripts/explore_vae_held_out.py) wrote both files;
its module docstring says what it runs. No VAE was built or trained for them.

## Files

| file | comparison | random seed of its runs |
|---|---|---|
| `encoder_comparison_98ed5a2.json` | [encoder_comparison_98ed5a2](../encoder_comparison_98ed5a2/README.md) | 0 |
| `encoder_replication_6d00399.json` | [encoder_replication_6d00399](../encoder_replication_6d00399/README.md) | 2 |

A file holds `random_seed` (the `--random-seed` of the 16 runs of the comparison) and `rules`, a list of one object
for each of the 120 rules in the order of the split: the 96 training rules, then the 24 held-out rules, each part in
the order of `teacher_forced_decisions.train.rule_keys` and `teacher_forced_decisions.test.rule_keys` of the
summaries, which `reconstruction` repeats. Each object has these fields:

- `key`: the genome key of the rule (0 to 9 for the tuned seeds, from 10000 for the mutants);
- `side`: `training` or `held_out`;
- `graph_sha256`: the SHA-256 of the compact JSON of `{"edges": ..., "node_types": ...}`, with the sorted list of the
  edges and the node type names in node order of the graph that `update_rule_vae_bridge.genome_to_graph_data` gives
  at the commit of the runs;
- `structure_form_sha256`: the SHA-256 of `repr(update_rule_vae_bridge.structure_form(genome))` at that commit;
- `tuned_seed`: the name of the tuned seed, or null for a mutant;
- `nodes` and `edges`: the numbers of nodes and edges of the graph;
- `valid`: whether the rule is valid, scored as in the runs.

## Commands

Each file was written from a source tree of the commit of its comparison, unpacked from `git archive` into an empty
directory `<tree>`, with these commands run from the top directory of a checkout that holds
`scripts/explore_vae_held_out.py`:

```
git archive 98ed5a2 | tar -x -C <tree>
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 python -I -B scripts/explore_vae_held_out.py graphs <tree> \
  --random-seed 0 --output results/graph_vae/held_out_by_graph/encoder_comparison_98ed5a2.json
```

and the same with `6d00399`, `--random-seed 2` and `encoder_replication_6d00399.json`. They ran with Python 3.12.3,
torch 2.15.0+cpu and numpy 1.26.4 on a machine with 4 processors shared with other jobs. `main` of the tree's
`scripts/evaluate_latent_guidance.py` took 34.1 s at `98ed5a2` and 22.4 s at `6d00399` until it reached the split.
It drew the problems from the seeds of the runs, which add `META_TRAIN_SEED_BASE` (1000) or `SELECTION_SEED_BASE`
(500000) of `evolve_update_rules.py` and the offset of each family to the random seed.

`python scripts/explore_vae_held_out.py tables results/graph_vae` checks that the training and held-out keys, their
order and the numbers of valid rules of each file are those of the 16 summaries of its comparison.
`tests/test_explore_vae_held_out.py` runs `graphs` on the tree of the repository with `--random-seed 2` and checks that
it writes the bytes of `encoder_replication_6d00399.json`. It did so at the commit of this record, whose modules of
the update-rule search are those of `8a89b1d`.
