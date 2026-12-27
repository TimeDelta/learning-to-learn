This is the analysis plan of the paired comparison of the two encoders that the README reports in the section "Graph VAE on update-rule graphs".
The text below the rule is the plan byte for byte (SHA-256 50709cac29c59973a7fa8de138adc0bf2e2c76732fd366be4a7cf5026fed838f).
The plan was written on 25 December 2026, and its file was last changed at 19:01 UTC, before the first of the 16 runs started at 22:27 UTC.
The commit "that adds `--training-seed`" is `554bc43` (committed at 22:24 UTC); the runs used its child `98ed5a2`, which changes only two docstrings in `search_space_compression.py` (`git diff 554bc43 98ed5a2`), without changes to tracked files (the [README of the summaries](../results/graph_vae/encoder_comparison_98ed5a2/README.md) says how this was checked).
`IMPLEMENTATION_BRIEF.md` and the decisions E1, E2 and E7 are notes of the work session, not files of the repository: `IMPLEMENTATION_BRIEF.md` was the brief of the work that finished the change of the graph encoder, E1 kept two encoders (`attention` and `asynchronous`), E2 kept `asynchronous` as the default of `scripts/evaluate_latent_guidance.py` and E7 added the per-rule outcomes to the summary.
The plan names the statistics of commit `98969a8`; `scripts/compare_encoders.py` uses those of the commit it runs at, and the module of `2066118` gives the same results on these runs.

---

# Paired comparison of the two encoders (written 25 December 2026, before any run)

Question: does the asynchronous encoder (D-VAE style) reconstruct more training rules than the attention
encoder when the two arms are trained on the same rules from the same decoder weights, batch order and noise?
The earlier table (IMPLEMENTATION_BRIEF.md) compared unpaired runs at one or two seeds.

Runs: `scripts/evaluate_latent_guidance.py` from a detached worktree at the commit that adds `--training-seed`,
with `--rules 120 --epochs 100 --batch-size 8 --learning-rate 3e-3 --kl-weight 0 --encoder-hidden-dimension 32
--last-learning-rate-fraction 0.1 --random-seed 0`, other options at their defaults, OMP_NUM_THREADS=2 for every
run. Arms: `--message-passing attention` and `--message-passing asynchronous`. Training seeds 0 to 7 in both
arms (16 runs). A pair is the two runs with the same training seed.

Primary endpoint: `teacher_forced_decisions.train.rules_with_every_structure_decision_right` (of 96 training
rules). Primary test: exact two-sided Wilcoxon signed-rank test with Pratt's treatment of zeros on the 8
differences asynchronous minus attention (`update_rule_statistics.exact_signed_rank_test`, commit 98969a8), and
the Hodges-Lehmann estimate with its interval (`hodges_lehmann_estimate`). With 8 pairs the smallest possible
two-sided p-value is 2/256 = 0.0078.

Secondary endpoints, each with the same test, Holm-adjusted together: test-rule count with every structure
decision right (of 24); training rules decoded with the same structure (`reconstruction.train.
same_structure_ignoring_constants`); test rules decoded with the same structure; training share of close attribute
values (`teacher_forced_decisions.train.attribute_value_close`).

Per-rule outcomes (E7): for each training rule, the number of training seeds (of 8) at which it is right in each
arm. Descriptive only: rules are not replicates of an arm.

If a run fails, it is reported and its pair is left out (no rerun with another seed). The conclusion is reported
whatever its direction; the brief's decisions E1 and E2 are revisited only if the primary test does not favour the
asynchronous encoder.
