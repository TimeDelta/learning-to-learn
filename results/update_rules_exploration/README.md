# Record of the exploration of the failed selections of the evolved search

This directory holds the files of the exploratory diagnosis that [docs/exploration_failed_selections.md](../../docs/exploration_failed_selections.md) reports.
The analysis is exploratory and not pre-registered: it was made after the pre-registered analysis of the confirmatory runs ([docs/results_update_rules.md](../../docs/results_update_rules.md), commit `19525b6`), and it decides nothing about the claims.
Every file was written by a command of [scripts/explore_failed_selections.py](../../scripts/explore_failed_selections.py), whose module docstring says what each command draws, scores and writes.
Every file is JSON (NaN and infinities written as null), gzipped with a fixed time stamp so that the same content gives the same bytes; no file holds a pickle or a path of the machine that wrote it.

## Files

| file | command | what it holds |
|---|---|---|
| `rules.json.gz` | `export-rules` | for each of the 23 runs (task seeds 80 to 99 and the pilot runs 70 to 72), every genome of its `rules.pkl` (the selected rule of each of the 22 methods) as JSON (`runs[].rules.<method>.genome`), its formula, the parameter values it gives on a fixed probe, the SHA-256 of its content key, the results of the round trip (`round_trip`) and the SHA-256 of the `rules.pkl` (`rules_pkl_sha256`) |
| `rescore.json.gz` | `rescore` | for each run and each of its 22 rules: the checks against the recorded selection value, validity flag and held-out outcomes; the per-problem outcomes (final validation log ratio and divergence flag) on the meta-training and selection problems. For each run: the checks of the scoring paths and of the history of the evolution, the seed rules with the structure of the `constants_only` rule and the descriptors of every meta-training, selection and held-out problem (`runs[].problems`) |
| `scale.json.gz` | `scale` | for each run, the evolved, `constants_only`, `sgd_random_search`, `momentum_random_search` and `nesterov_random_search` rules and the best tuned seed rule with their update multiplied by each factor of `factors`: validity, selection value, family means and failing problems on the meta-training and selection problems |
| `windows.json.gz` | `windows` | the same rules and summaries with the training pool of every streaming problem rolled by each offset of `offsets` (in batches; 0 is the recorded stream) |
| `ablate.json.gz` | `ablate` | for each run, three variants of the evolved rule (`ablated_inputs` disconnected; also every bias 0; also tanh and clamp replaced by the identity) with their formulas and summaries |
| `new_searches/new_search_task_seed_<t>.json.gz` | `new-search` | for t = 100 to 115 and 160 to 162: the settings, the problem digests and descriptors, the fixed weighting, the history of the evolution, the selection record and every handed-over candidate (genome as JSON, formula, per-problem outcomes on the meta-training and selection problems and the summaries of scale at every factor, of shifted windows at every offset and of the three variants) |
| `new_searches/new_search_task_seed_190_rules_per_search_180.json.gz` | `new-search` | the search of the pipeline check below |
| `pipeline_check_task_seed_190.json.gz` | `compare-pipeline` | the comparison of a full run of `evolve_update_rules.py` with `new-search` at task seed 190 |

## Commands

The commands ran from the top directory of a checkout of commit `e84e65a` with `scripts/explore_failed_selections.py` added, with Python 3.12.3, torch 2.15.0+cpu and numpy 1.26.4, the versions that `protocol.json` `environment` of the runs records, on a machine with 4 processors shared with other jobs, at most 3 of these processes at a time and each under `nice -n 19`.
Of the 12 source files that `protocol.json` `code.source_file_sha256` of the runs lists, 9 have the recorded SHA-256 at that commit, among them `update_rule_evaluation.py`, `update_rule_graph.py` and `update_rule_problems.py`, and so has the NEAT config (`code.config_file_sha256`).
The other 3 differ from the commit of the runs, `35d7cab`: `evolve_update_rules.py` and `update_rule_statistics.py` in one line of their module docstrings (a citation), and `tasks.py`, of which the problems use the class `RegressionTask`, in commit `95c0244` (no task is built when the module is imported).
For the selected rule of each of the 22 methods of a run, `rescore` reproduces the recorded selection value and validity flag bit for bit and the recorded held-out outcomes at 30 steps (docs/exploration_failed_selections.md, section 4); the other handed-over candidates of a run are not recorded and cannot be scored again.

`rules.pkl` is not committed; `export-rules` read it from the 23 output directories of the runs, `artifacts/update_rules/task_seed_<t>_search_seed_<t>` (80 to 99) and `artifacts/update_rules_pilot/task_seed_<t>_search_seed_<t>` (70 to 72) of the checkout that made the runs, given in the order 80 to 99, then 70 to 72:

```
python scripts/explore_failed_selections.py export-rules <the 23 output directories> --output results/update_rules_exploration/rules.json.gz
```

The other commands read the committed run files:

```
R=results/update_rules_exploration
RUNS="results/update_rules/runs/task_seed_*_search_seed_* results/update_rules/pilot/task_seed_*_search_seed_*"
for COMMAND in rescore scale windows ablate; do
  python scripts/explore_failed_selections.py $COMMAND $RUNS --rules $R/rules.json.gz --output $R/$COMMAND.json.gz
done
for t in 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 160 161 162; do
  python scripts/explore_failed_selections.py new-search --task-seed $t \
    --settings results/update_rules/runs/task_seed_80_search_seed_80/protocol.json.gz \
    --output $R/new_searches/new_search_task_seed_$t.json.gz
done
```

`scale`, `windows` and `new-search` used their default factors (0.3 to 3.0, the grid `STEP_SCALE_FACTORS`), offsets (0, 30, 60, 90, 120 and 150 for `windows`; 30 to 150 for `new-search`) and methods; `new-search` used its default search seed (the task seed) and 1 worker.
The files of `new_searches/` were written by a version of `new-search` that also wrote the wall time of each stage under the key `seconds`; that key was removed from the 20 files afterwards with no other change, and `new-search` now prints the wall times instead.
Run again with the commands above, `new-search` at task seeds 103 and 108 and the search of the pipeline check at task seed 190 wrote files with the bytes of the committed ones.
The pipeline check ran the full pipeline at task seed 190 with 180 rules per search and otherwise the arguments of the confirmatory runs, into a directory outside the checkout, then `new-search` with the same settings, then the comparison:

```
python evolve_update_rules.py --task-seed 190 --search-seed 190 --rules-per-search 180 --workers 1 \
  --population-size 60 --steps 30 --long-horizon-steps 150 \
  --training-families teacher_student_streaming least_squares --held-out-families mixture_classification_streaming \
  --meta-training-problems 8 --selection-problems 16 --held-out-problems 40 --retuning-problems 8 --random-seed 0 \
  --selection-objective final_validation --search-modes structure_and_constants constants_only \
  --selection-candidates 10 --scoring-path batched --output-dir <directory>/task_seed_190_search_seed_190
python scripts/explore_failed_selections.py new-search --task-seed 190 --rules-per-search 180 \
  --settings results/update_rules/runs/task_seed_80_search_seed_80/protocol.json.gz \
  --output $R/new_searches/new_search_task_seed_190_rules_per_search_180.json.gz
python scripts/explore_failed_selections.py compare-pipeline <directory>/task_seed_190_search_seed_190 \
  $R/new_searches/new_search_task_seed_190_rules_per_search_180.json.gz --output $R/pipeline_check_task_seed_190.json.gz
```

The tables and numbers of the note:

```
python scripts/explore_failed_selections.py tables results/update_rules_exploration --runs results/update_rules
python scripts/explore_failed_selections.py tables results/update_rules_exploration --runs results/update_rules --check docs/exploration_failed_selections.md
```

## What was drawn at which task seeds

- At the task seed of each recorded run (80 to 99 and 70 to 72) every command that scores a recorded rule drew the four problem sets of the run again with `evolve_update_rules.draw_problem_sets` and checked their seeds and digests against `protocol.json` before scoring. No search ran at these task seeds.
- At the task seeds 100 to 115 and 160 to 162 `new-search` drew the problem sets, tuned the seed rules and ran the `structure_and_constants` evolution with the settings of the confirmatory runs (`settings` in each file). These are the task seeds of the searches of an earlier, uncommitted stage of the same diagnosis; at all 19 seeds `new-search` gives the candidates, selection values and validity flags that that stage recorded.
- At task seed 190 the pipeline check ran `evolve_update_rules.py` with every method and then `new-search`, both with 180 rules per search.
  In `pipeline_check_task_seed_190.json.gz` `all_equal` is true: the two have the same settings, problem digests, fixed weighting and history of the evolution. They hand over the same number of candidates with the same selection values and validity flags. The selected candidate is the same and has the same formula and content key.
- Other uses of task seeds, of which this record holds no file: the earlier stage scored recorded rules on the meta-training and selection problems drawn at 100 to 119, at 116 to 119 without a search, and ran an earlier pipeline check at 199 (`evolve_update_rules.py` and a search of its own, both with 180 rules per search); a test of `new-search` with 120 rules per search ran at 198; and the checks of this record after its first commit ran `new-search` again at 100, 103, 108, 112 and 162 and at 190 with 180 rules per search.
