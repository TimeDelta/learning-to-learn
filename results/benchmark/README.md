# The outputs of the benchmark gate of the problem families

This directory holds two outputs of `scripts/check_problem_families.py`, the benchmark gate of the problem families: `check_problem_families.json`, the output of the gate of section 3 of the pre-registration of the confirmatory runs of the update-rule search ([docs/preregistration_update_rules.md](../../docs/preregistration_update_rules.md)), and `cost_estimate_task_seed_40_held_out_8.json`, the output of a cost estimate of the gate made with an earlier version of the script before the pre-registration.

## The gate of the pre-registration

### How the gate ran

`check_problem_families.json` is the output of the gate of section 3 of the pre-registration.
The gate ran at commit `f568759e4a51d9d6a05cce39da1b35942325dd5e`, the commit that adds the pre-registration, from the root of a detached worktree made for it at that commit, with no changed tracked file and no untracked file: `code.git_changed_tracked_files` and `code.git_untracked_files` are empty, and `code_at_end` records the same commit.
The command was that of section 3 with the interpreter of the runs as `python` and `--workers 3`:

```
timeout --signal=TERM --kill-after=60s 6h \
    python scripts/check_problem_families.py --task-seeds 60 61 --held-out-problems 40 --workers 3 \
    --output <directory outside the repository>/check_problem_families.json \
    > <directory outside the repository>/check_problem_families_<k>.log 2>&1
echo $? > <directory outside the repository>/check_problem_families_<k>.exit_status
```

Attempt 1 (k = 1) started at 23:54 UTC on 26 December 2026.
The machine restarted at about 23:58 UTC, after the attempt had checked the five families of task seed 60.
The attempt wrote no output file and no exit status, and its log ends without a traceback, so it is a stop of kind (b) (sections 3 and 7 of the pre-registration), the only stop of the gate.
Attempt 2 (k = 2) started at 00:00 UTC on 27 December 2026 with the command above in the same worktree and ended at 00:09 UTC with exit status 0; the gate took 544 seconds (`seconds`).
For task seed 60 its log gives the same numbers of reference rules as the log of attempt 1.
`code_changed_during_run` is false.
Attempt 2 is the first finished gate run, and the copy below accepted it, so the outcome of the family rule is that of attempt 2.

### What was changed

`python -I scripts/copy_run_files.py gate` made the committed file from the original, from the root of the worktree of the gate, with the commit above, the expected environment of section 4 and the expected arguments of section 3 of the pre-registration; it ended with exit status 0.
It replaced the value of `arguments.output`, the path of the original file on the work machine, by the file name `check_problem_families.json` and changed no other byte.
The SHA-256 of the original file (950104 bytes) is `9bb607b7fb097920d3001ea1e1f78dfa79da151cc0671dd4590ec615d4562233`.
The SHA-256 of the committed file (950059 bytes) is `5fa0ddfa692af6dbfe3abbb4232c24480aa5cc401e1bd743329f0c50da6ad458`.

### The criteria and the outcome

The three criteria of each family at each task seed, as `criteria` of the committed file gives them:

| task seed | family | criterion 1: Spearman over the competitive half (rules of the half / of the reference set) | criterion 2: separated pairs (of 45) | criterion 3: rises (of 400) and their share | passes as a training family | passes as a held-out family |
|---|---|---|---|---|---|---|
| 60 | `noisy_regression_full_batch` | none (0 / 0), fails | 20, passes | 252, 0.6300, fails | no | no |
| 60 | `noisy_regression_streaming` | 0.887 (30 / 60), passes | 31, passes | 24, 0.0600, passes | yes | yes |
| 60 | `teacher_student_streaming` | 0.976 (40 / 79), passes | 32, passes | 3, 0.0075, passes | yes | yes |
| 60 | `least_squares` | 0.978 (47 / 93), passes | 35, passes | 26, 0.0650, passes | yes | yes |
| 60 | `mixture_classification_streaming` | 0.774 (41 / 81), passes | 25, passes | 8, 0.0200, passes | yes | yes |
| 61 | `noisy_regression_full_batch` | 0.825 (21 / 41), passes | 30, passes | 62, 0.1550, passes | yes | yes |
| 61 | `noisy_regression_streaming` | 0.902 (35 / 69), passes | 17, passes | 52, 0.1300, passes | yes | yes |
| 61 | `teacher_student_streaming` | 0.975 (39 / 77), passes | 33, passes | 4, 0.0100, passes | yes | yes |
| 61 | `least_squares` | 0.991 (47 / 93), passes | 35, passes | 28, 0.0700, passes | yes | yes |
| 61 | `mixture_classification_streaming` | 0.912 (39 / 78), passes | 28, passes | 33, 0.0825, passes | yes | yes |

At task seed 60, `noisy_regression_full_batch` fails criteria 1 and 3.
None of the 100 pairs of a seed rule and a learning-rate factor that the tuning scored is valid on its 8 meta-training problems (`rules_not_valid_on_meta_training_problems`): each diverged on one of them or ended one of them with a validation loss above the initial one, so its reference set is empty and the correlation of criterion 1 is not defined.
In 252 of the 400 pairs of a tuned seed rule and a held-out problem, the final validation loss at 150 steps is more than 1% above the one at 30 steps; no tuned seed rule diverged on a held-out problem (`divergence_counts`).
Every other family passes all three criteria at both task seeds, so `eligible_training_families` and `eligible_held_out_families` both list `noisy_regression_streaming`, `teacher_student_streaming`, `least_squares` and `mixture_classification_streaming`.
By the family rule of section 3 the training families of the runs are `teacher_student_streaming` and `least_squares`, the two default training families, and the held-out family of the runs is `mixture_classification_streaming`, the one default held-out family that the gate keeps.

## The cost estimate at commit 2066118

`cost_estimate_task_seed_40_held_out_8.json` is the output of one run of an earlier version of `scripts/check_problem_families.py`.
The run was a cost estimate of the gate, made before the pre-registration.
It checked the five families of `update_rule_problems.PROBLEM_FAMILIES` on task seed 40 with 8 meta-training and 8 held-out problems per family, 30 and 150 steps and one worker process (`arguments`).
Its results were seen before criterion 1 of the gate was revised.
For that reason no run of the pre-registration uses task seed 40.
The gate of the pre-registration runs on task seeds 60 and 61; section 3 of the pre-registration says why.

### How the run was made

The run used commit `2066118ea3a1f010349c5f31186219126bcb85c9` without changes to tracked files: `code.git_changed_tracked_files` is empty at the start and at the end.
The script and its tests were untracked files of that checkout (`code.git_untracked_files`), so the script that ran is an earlier version of `scripts/check_problem_families.py` that no commit holds.
The SHA-256 of the script was `77e3cf6c2203ead4bcc6466dc8b179220087df4bf13032891c0727cdfc81fd06` at the start of the run (`code.source_file_sha256`) and `9369ea71ee1fdf159b42080b17a93bf64f64cf0b903b81d79ea14ea49dd29c63` at its end (`code_at_end.source_file_sha256`), so the file records `code_changed_during_run` as true and names the script in `code_differences`.
With one worker process every rule was scored in the main process, which runs the script as it read it at its start.
The run took 252 seconds (`seconds`) and ended at 00:03 UTC on 26 December 2026, the modification time of the original file.
Other processes ran on the machine at the same time.

At that version criterion 1 was Spearman's rank correlation over the whole reference set: the stored `criteria.ranking.spearman_rank_correlation` of each family agrees to 15 decimal places with the correlation over the whole reference set in the table below.
All five families passed all three criteria, so `eligible_training_families` and `eligible_held_out_families` list all five.
After these results were seen, commit `cb19b58dbab4ef679d5a24c0337ffea8d9626e26` (merged in `a01b88a832933dd10c8d1496dc51306c90b9b62d` at 04:30 UTC on 26 December 2026) decided criterion 1 over the competitive half of the reference set: the ceil(n / 2) rules of the n rules of the reference set with the lowest meta-training family means.
The threshold 0.6 of criterion 1 and criteria 2 and 3 were not changed.

### What was changed

In the committed file the value of `arguments.output`, the absolute path of the original file on the work machine, is replaced by the name of the committed file, `cost_estimate_task_seed_40_held_out_8.json`.
The original file was named `gate_task_seed_40_held_out_8.json`.
The replacement changed that one string, so every other byte of the file is as the run wrote it, and the parsed file differs from the original in `arguments.output` only.
The SHA-256 of the original file (324948 bytes) is `af685bf02bad58369107b579fd7915b458eca891ae057b6a9a160ab717da362f`.
The SHA-256 of the committed file (324888 bytes) is `1f875b4fbfe0bc991ed1082b6a0857bdab81a5cd72b9b58db87613e22ae02eea`.
No other value of the file holds a path of the work machine; `code.git_untracked_files` names two files of the repository and is kept.

### The correlations of criterion 1

Spearman's rank correlation between the meta-training and the held-out family means of the final validation log ratio at 30 steps, at task seed 40, with the number of rules of each set:

| family | over the competitive half | over the whole reference set | over the tuned seed rules |
|---|---|---|---|
| `noisy_regression_full_batch` | 0.986 (27 rules) | 0.998 (54 rules) | 0.855 (10 rules) |
| `noisy_regression_streaming` | 0.601 (38 rules) | 0.947 (76 rules) | 0.515 (10 rules) |
| `teacher_student_streaming` | 0.985 (39 rules) | 0.998 (78 rules) | 0.988 (10 rules) |
| `least_squares` | 0.985 (46 rules) | 0.997 (92 rules) | 0.939 (10 rules) |
| `mixture_classification_streaming` | 0.873 (44 rules) | 0.983 (87 rules) | 0.309 (10 rules) |

This command computes the values of the table (unrounded) and the set sizes from the committed file with `ranking_criterion` of `scripts/check_problem_families.py`, from the root of a checkout of the commit that adds this file:

```
python - <<'EOF'
import importlib.util
import json

specification = importlib.util.spec_from_file_location("check_problem_families", "scripts/check_problem_families.py")
gate = importlib.util.module_from_spec(specification)
specification.loader.exec_module(gate)
with open("results/benchmark/cost_estimate_task_seed_40_held_out_8.json") as cost_estimate_file:
    cost_estimate = json.load(cost_estimate_file)
for family, result in cost_estimate["results"]["40"].items():
    reference_rules = [(rule["seed_rule"], rule["learning_rate_factor"]) for rule in result["reference_set"]]
    ranking = gate.ranking_criterion(
        [rule["meta_training_family_mean"] for rule in result["reference_set"]],
        [rule["held_out_family_mean"]["steps"] for rule in result["reference_set"]],
        [reference_rules.index(pair) for pair in result["tuned_factors"].items() if pair in reference_rules],
    )
    print(family, {name: value for name, value in ranking.items() if name.endswith("_count") or name.startswith("spearman")})
EOF
```
