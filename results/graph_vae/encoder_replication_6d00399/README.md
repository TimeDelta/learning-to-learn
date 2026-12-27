# Summaries of the replication of the paired encoder comparison at commit 6d00399

This directory holds the `summary.json` of each of the 16 runs of `scripts/evaluate_latent_guidance.py` that the README reports in the section "Graph VAE on update-rule graphs" as the replication of the paired encoder comparison on another rule set.
A run's file is `<encoder>_seed<training seed>/summary.json`, for the encoders `attention` and `asynchronous` and the training seeds 0 to 7.
The plan of the replication is [docs/encoder_replication_plan.md](../../../docs/encoder_replication_plan.md); the summaries of the first comparison are in [encoder_comparison_98ed5a2](../encoder_comparison_98ed5a2/README.md).

## How the runs were made

The runs used commit `6d003990704c3efb17b368ef2295c7128005a36f`, the commit that adds the plan, without changes to tracked files.
They ran from 06:21:57 UTC to 08:26:23 UTC on 26 December 2026, two at a time, each from the top directory of a detached worktree at that commit.
Every summary names that commit in `run_start.git_commit` and has null in `run_start.git_diff_sha256`, the SHA-256 of the output of `git diff HEAD`, which the script writes when that output is empty or git fails.
`git diff HEAD` does not cover untracked files; on 26 December 2026, after the last run, `git status --porcelain --untracked-files=all --ignored` in the worktree printed nothing, so it held no untracked and no ignored files.
The launcher set `PYTHONDONTWRITEBYTECODE=1`, so the runs wrote no bytecode caches.
This is the command of a run as the launcher ran it, with `$seed` from 0 to 7, `$encoder` either `attention` or `asynchronous`, `$attempt` the number of the attempt, `$output_directory` the directory that held the runs and `python` in place of the absolute path of the Python 3.12 of a virtual environment:

```
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MLFLOW_DISABLE_AGENT_HINT=1 PYTHONDONTWRITEBYTECODE=1 nice -n 10 \
  python -u scripts/evaluate_latent_guidance.py --rules 120 --epochs 100 --batch-size 8 \
  --learning-rate 3e-3 --kl-weight 0 --encoder-hidden-dimension 32 --last-learning-rate-fraction 0.1 \
  --random-seed 2 --training-seed "$seed" --message-passing "$encoder" \
  --output-dir "$output_directory/${encoder}_seed${seed}" > "$output_directory/${encoder}_seed${seed}.attempt$attempt.log" 2>&1
```

The launcher runs a run once more when it ends with a non-zero exit status and its log holds no Python traceback, as the plan says for failed runs, and it writes the log of each attempt to its own file.
It recorded the start time, the end time and the exit status of every attempt: each of the 16 runs had one attempt, and every attempt ended with exit status 0.
Each run wrote its `summary.json`, and each log ends with the summary that the script prints as its last step and holds no traceback.

## What was changed

In each committed file the value of `arguments.output_dir`, the absolute path of the run directory on the work machine, is replaced by the name of the run directory (for example `attention_seed0`).
The replacement changed that one string, so every other byte of the file is as the run wrote it, and the parsed file differs from the original in `arguments.output_dir` only.
[manifest.json](manifest.json) holds the SHA-256 of every original and every committed file.
The logs of the runs, their `partial_summary.json` and their `run_start.json` are not committed, nor are the launcher and its record of the attempts; `summary.json` repeats the content of `run_start.json` under `arguments` and `run_start`.

## The tables

This command computes the tables of the README from these files:

```
python scripts/compare_encoders.py results/graph_vae/encoder_replication_6d00399 --readme-table
```

Without `--readme-table` the script prints a report that adds the values of each training seed, the per-rule counts, the pairs of the descriptive rows and more measurements of the predictions; `--output FILE` writes the comparison as JSON.
The plan names `scripts/compare_encoders.py` at commit `6d00399`, run on the directory of the 16 runs.
That script writes the same JSON and prints the same tables from the original summaries as from these files.
From these files the script of the commit that adds this directory writes the same JSON and prints the same report and the same tables, except for the begin marker of the block of tables: the script at `6d00399` knows one directory of committed runs and names `results/graph_vae/encoder_comparison_98ed5a2` in it.
