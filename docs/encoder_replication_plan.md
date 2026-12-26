# Replication of the paired encoder comparison on another rule set (written 26 December 2026, before any run)

This plan repeats the paired comparison of the two graph encoders of [docs/encoder_comparison_plan.md](encoder_comparison_plan.md) on another set of rules.
It was committed before the first of its runs started, and the runs use the commit that adds it.

## Question

Does the asynchronous encoder (D-VAE style) reconstruct more training rules than the attention encoder on a rule set other than that of the first comparison (`--random-seed 0` at commit `98ed5a2`)?

## What differs from the first comparison

- The rule set: `--random-seed 2` sets the problems and the 120 rules.
  The outputs of earlier work on this machine hold no run of `scripts/evaluate_latent_guidance.py` with `--random-seed 2`.
  The runs of the design work used `--random-seed 0` and `1` with 120 rules and 100 epochs, and other values only in tests or with fewer rules or epochs.
- The code: the commit that adds this plan.
  Since `98ed5a2` the code that mutates and scores the rules and converts them for the VAE has changed (README, section "Graph VAE on update-rule graphs", last item of the list).
  A difference between the two results can therefore come from the rule set or from the code, and this replication cannot tell the two apart.

## Runs

`scripts/evaluate_latent_guidance.py` from the top directory of a detached worktree at the commit that adds this plan, with

```
--rules 120 --epochs 100 --batch-size 8 --learning-rate 3e-3 --kl-weight 0 --encoder-hidden-dimension 32
--last-learning-rate-fraction 0.1 --random-seed 2
```

the other options at their defaults, `OMP_NUM_THREADS=2` and `MKL_NUM_THREADS=2` for every run, and two runs at a time.
Arms: `--message-passing attention` and `--message-passing asynchronous`.
Training seeds 0 to 7 in both arms (16 runs); a pair is the two runs with the same training seed.
The output directory of a run is named `<encoder>_seed<training seed>`, the layout that `scripts/compare_encoders.py` reads.

## Endpoints and tests

The endpoints, tests and estimates of the first plan, computed by `scripts/compare_encoders.py` at the commit that adds this plan on the directory of the 16 runs.

- Primary endpoint: `teacher_forced_decisions.train.rules_with_every_structure_decision_right` (of the 96 training rules).
- Primary test: the exact two-sided Wilcoxon signed-rank test with Pratt's treatment of zeros on the 8 differences asynchronous minus attention, at level 0.05, with the Hodges-Lehmann estimate and its interval.
  With 8 pairs the smallest two-sided p-value is 2/256 = 0.0078.
- Secondary endpoints, each with the same test, Holm-adjusted together: the held-out rules with every structure decision right (of 24); the training rules and the held-out rules decoded with the same structure (`reconstruction.<split>.same_structure_ignoring_constants`); the training share of close attribute values (`teacher_forced_decisions.train.attribute_value_close`).
- Per-rule outcomes and the rows of the descriptive table: descriptive only, as in the first comparison.

## Failed runs

A run that stops without a Python traceback (a signal, lack of memory or the loss of the machine) is run once more with the same command.
A run that ends with a traceback, or a second attempt that stops again, is reported, and its pair is left out; no run is made with another training seed.

## Report

- The result is reported whatever its direction, in the README beside the first comparison and as a replication with the code of this commit.
  The two comparisons are not pooled.
- The summaries are committed under `results/graph_vae/encoder_replication_<commit>/` in the layout of `results/graph_vae/encoder_comparison_98ed5a2/`, with `arguments.output_dir` replaced by the name of the run directory and a manifest of the SHA-256 of each original and committed file.
- The default encoder of `scripts/evaluate_latent_guidance.py` (asynchronous) stays as it is.
  If the primary test of the replication does not favour the asynchronous encoder, the README says so, and a change of the default needs a new plan.
