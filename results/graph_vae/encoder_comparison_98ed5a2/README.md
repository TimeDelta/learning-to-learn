# Summaries of the paired encoder comparison at commit 98ed5a2

This directory holds the `summary.json` of each of the 16 runs of `scripts/evaluate_latent_guidance.py` that the README reports in the section "Graph VAE on update-rule graphs".
A run's file is `<encoder>_seed<training seed>/summary.json`, for the encoders `attention` and `asynchronous` and the training seeds 0 to 7.
The plan of the comparison is [docs/encoder_comparison_plan.md](../../../docs/encoder_comparison_plan.md).

## How the runs were made

The runs used commit `98ed5a2d351f29748cfff33b2e5e83faa34f89cc` without changes to tracked files.
They ran from 22:27 UTC on 25 December 2026 to 00:23 UTC on 26 December 2026, two at a time, each from the top directory of a checkout of that commit.
Every summary names that commit in `run_start.git_commit` and has null in `run_start.git_diff_sha256`, the SHA-256 of the output of `git diff HEAD`, which the script writes when that output is empty or git fails.
`git diff HEAD` does not cover untracked files; on 26 December 2026, after the runs, `git status --porcelain --untracked-files=all` in the checkout printed nothing, and its only ignored files were bytecode caches (`__pycache__`).
This is the command of a run, with `$seed` from 0 to 7, `$encoder` either `attention` or `asynchronous` and `$output_directory` the directory that held the runs:

```
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MLFLOW_DISABLE_AGENT_HINT=1 nice -n 10 \
  python -u scripts/evaluate_latent_guidance.py --rules 120 --epochs 100 --batch-size 8 \
  --learning-rate 3e-3 --kl-weight 0 --encoder-hidden-dimension 32 --last-learning-rate-fraction 0.1 \
  --random-seed 0 --training-seed "$seed" --message-passing "$encoder" \
  --output-dir "$output_directory/${encoder}_seed${seed}" > "$output_directory/${encoder}_seed${seed}.log" 2>&1
```

All 16 runs finished: each wrote its `summary.json`, and each log ends with the summary that the script prints as its last step and holds no traceback.
The launcher did not record the exit statuses of the runs.

## What was changed

In each committed file the value of `arguments.output_dir`, the absolute path of the run directory on the work machine, is replaced by the name of the run directory (for example `attention_seed0`).
The replacement changed that one string, so every other byte of the file is as the run wrote it, and the parsed file differs from the original in `arguments.output_dir` only.
[manifest.json](manifest.json) holds the SHA-256 of every original and every committed file.
The logs of the runs, their `partial_summary.json` and their `run_start.json` are not committed; `summary.json` repeats the content of `run_start.json` under `arguments` and `run_start`.

## The tables

This command computes the tables of the README from these files:

```
python scripts/compare_encoders.py results/graph_vae/encoder_comparison_98ed5a2 --readme-table
```

Without `--readme-table` the script prints a report that adds the values of each training seed, the per-rule counts, the pairs of the descriptive rows and more measurements of the predictions; `--output FILE` writes the comparison as JSON.
