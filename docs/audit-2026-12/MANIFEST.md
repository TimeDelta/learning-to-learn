# Evidence of the audit of 25 December 2026

This directory keeps the scripts and text outputs behind the measurements in the README subsection [Results on the first benchmark (commit 57d8c65)](../../README.md#results-on-the-first-benchmark-commit-57d8c65).
The section [Where each measurement comes from](#where-each-measurement-comes-from) maps every line of that subsection that states a measurement to the files here that support it.
Apart from this manifest, `SHA256SUMS`, `.gitignore`, `.gitattributes` and the 16 JSON reports in `audit_results/`, the files are byte-for-byte copies of files that the agents of the audit wrote in their scratch directory, `/tmp/claude-0/s/053510900313/scratchpad`.
Each of the 16 JSON reports holds only the `result` field of the file that the agent wrote; [Changes to the copies](#changes-to-the-copies) says why and lists the checksums of both versions.
Paths inside the files still name that directory and the repository checkout that the audit used, `/home/user/learning-to-learn`.
[`SHA256SUMS`](SHA256SUMS) holds the SHA-256 checksum of every other file here.

## The scripts are a record

The scripts here record what was run on 25 and 26 December 2026; nobody maintains them.
They read the code of commit `57d8c65`, not the code of the commit that contains this directory, so running one again needs a checkout of that code (see [Running a script again](#running-a-script-again)).
The test suite does not collect them: without a path pytest collects only `tests/` (`testpaths` in [`pyproject.toml`](../../pyproject.toml)), and with a path such as `.` or `docs` it does not enter this directory (`norecursedirs`).
Black, isort and ruff skip this directory (`extend-exclude` under `[tool.black]`, `extend_skip_glob` under `[tool.isort]` and `extend-exclude` under `[tool.ruff]` in [`pyproject.toml`](../../pyproject.toml)).
They also skip its files when the command line names them, as pre-commit does (`force-exclude` under `[tool.black]` and `[tool.ruff]`, `filter_files` under `[tool.isort]`).
Coverage leaves this directory out (`omit` under `[tool.coverage.run]`).
The [`.gitignore`](.gitignore) here re-includes 20 files that the rules `mlruns/`, `artifacts/` and `*.mmd` of the repository's `.gitignore` left out of a commit when this directory was made.
The deletion of the TorchScript pipeline removed the rules `mlruns/` and `*.mmd` from the repository's `.gitignore`; its rule `artifacts/` still applies to one of the 20 files.
The [`.gitattributes`](.gitattributes) here stops Git from converting line endings, so that a checkout holds the bytes that `SHA256SUMS` lists.

## What the audit was

On 25 December 2026 Claude Code agents audited seven areas of the repository with the code of commit `57d8c65`; they wrote the files of the audit between 04:17 and 07:33 UTC.
For each area one agent, the auditor, wrote findings together with the scripts and outputs that support them.
A second agent, the verifier, then checked every finding with scripts of its own and gave a verdict.
An eighth area, literature, checked the methods against published work; it ran no scripts, so only its report and its verdicts are here.
The agent that coordinated the audit collected the reports in `audit_results/` and reran README run 0 in `baseline_run0/`.
On 25 and 26 December the same agent rewrote the README section "Update-Rule Search" from the findings and verdicts; `claims/` holds the two reports of that work.

| Area | Code audited | Findings | Verdicts | Directories here |
|---|---|---|---|---|
| core | `update_rule_graph.py`, `neat-config-update-rules` and lines 1-169 of `tests/test_update_rule_graph.py` | 8 | 5 `confirmed` and 3 `partially_confirmed` | `core/`, `core_verify/` |
| method | `evolve_update_rules.py`, `pareto.py`, `neat-config-update-rules` and README lines 211-247 | 7 | 1 `confirmed` and 6 `partially_confirmed` | `method/`, `method_verify/` |
| tasks | `tasks.py`, `data.py`, `models.py`, `metrics.py` and `complexity.py` as `make_problems`, `run_rule_on_problem` and `score_rule` of `evolve_update_rules.py` use them | 7 | 2 `confirmed` and 5 `partially_confirmed` | `tasks/`, `tasks_verify/` |
| vaestatic | a reading of `search_space_compression.py`, its tests, `update_rule_vae_bridge.py` and `scripts/evaluate_latent_guidance.py`, with short experiments | 8 | 2 `confirmed` and 6 `partially_confirmed` | `vaestatic/`, `vaestatic_verify/` |
| vaeempirical | experiments with `update_rule_vae_bridge.py`, `scripts/evaluate_latent_guidance.py` and the encoder, decoder and trainer of `search_space_compression.py` | 8 | 6 `confirmed` and 2 `partially_confirmed` | `vaeempirical/`, `vaeempirical_verify/` |
| legacy | the TorchScript-genome pipeline (`population.py`, `reproduction.py`, `main.py`, `genome.py` and the modules they use) and the scripts under `scripts/` except `evaluate_latent_guidance.py` | 8 | 2 `confirmed` and 6 `partially_confirmed` | `legacy/`, `legacy_verify/` |
| hygiene | `requirements.txt`, `pyproject.toml`, `.pre-commit-config.yaml`, `.flake8`, `.gitignore`, the tests, the README and the command line of the 11 entry points | 8 | 4 `confirmed` and 4 `partially_confirmed` | four files in `hygiene/` and `hygiene_verify/` |
| literature | the methods of the repository against published work | 14 recommendations with 50 references | 50 checks of the references (49 quotations found word for word) | none |

## Which code the scripts read

The audit scripts import the modules of the checkout `/home/user/learning-to-learn` or run with it as the working directory.
The reflog of that checkout (`git log -g`) shows a checkout of `1dede2d` at 04:05:40 UTC, a switch to another branch at the same commit at 04:06:27 UTC and the commit `47a686e` at 04:17:08 UTC.
It shows no later move, and the reports say that `git status` stayed clean.
`1dede2d` is a merge whose second parent is `57d8c65`, and its tree equals that of `57d8c65` (`git diff --stat 57d8c65 1dede2d` prints nothing).
`47a686e` changes only `requirements.txt`, where it pins `torch<2.16` (`git show --stat 47a686e`).
So every audit script read the code of `57d8c65`.
The reports say the same: `audit_results/audit_core.json` and `audit_results/audit_method.json` state that the files in their scope at `47a686e` are unchanged since `57d8c65`.
`audit_results/audit_hygiene.json` names `47a686e`, and line 3 of `core/proposed_test_update_rule_graph_extra.py` says that its tests pass on `47a686e`.
The README work read the code of `57d8c65` with `git -C /home/user/wt-claims show 57d8c65:FILE`, from a worktree at `2066118` (lines 3 to 6 of `claims/final_report.md`).
Only `claims/work/ci_small_run.stdout`, `claims/work/ci_small_run.stderr` and `claims/work/ci_small_run/` come from the code of `2066118`: they are a small run of the reworked engine (item C3 of `claims/source_report.md`) and support README line 290.
The commits `57d8c65`, `1dede2d`, `47a686e` and `2066118` are ancestors of `6584a6d`, the commit on which this directory was prepared (`git merge-base --is-ancestor COMMIT 6584a6d`).

| Commit | Date (UTC) | Role |
|---|---|---|
| `57d8c65` | 25 Dec 00:27 | the code that every audit script read; the README subsection names it |
| `1dede2d` | 25 Dec 04:04 | a merge with the tree of `57d8c65`; the checkout of the audit until 04:17 |
| `47a686e` | 25 Dec 04:17 | `57d8c65` with the pin `torch<2.16` in `requirements.txt`; the checkout of the audit from 04:17 on |
| `2066118` | 25 Dec 23:26 | the worktree of the README work |
| `6584a6d` | 26 Dec 01:19 | the README text of the README work, with line 322 added |

## What each directory holds

| Scratch directory | Directory here | Files | Bytes | Files written (UTC) |
|---|---|---|---|---|
| `audit/core/` | `core/` | 78 | 1,250,718 | 25 Dec 04:20 to 25 Dec 06:09 |
| `audit/core_verify/` | `core_verify/` | 47 | 175,001 | 25 Dec 06:21 to 25 Dec 07:26 |
| `audit/method/` | `method/` | 38 | 240,296 | 25 Dec 04:18 to 25 Dec 05:03 |
| `audit/method_verify/` | `method_verify/` | 67 | 370,575 | 25 Dec 05:11 to 25 Dec 06:17 |
| `audit/tasks/` | `tasks/` | 36 | 470,305 | 25 Dec 04:19 to 25 Dec 04:48 |
| `audit/tasks_verify/` | `tasks_verify/` | 60 | 532,208 | 25 Dec 05:02 to 25 Dec 05:45 |
| `audit/vaestatic/` | `vaestatic/` | 49 | 145,007 | 25 Dec 04:20 to 25 Dec 05:36 |
| `audit/vaestatic_verify/` | `vaestatic_verify/` | 58 | 838,242 | 25 Dec 05:46 to 25 Dec 07:09 |
| `audit/vaeempirical/` | `vaeempirical/` | 26 | 275,380 | 25 Dec 04:19 to 25 Dec 04:52 |
| `audit/vaeempirical_verify/` | `vaeempirical_verify/` | 59 | 2,009,072 | 25 Dec 05:07 to 25 Dec 05:42 |
| `audit/legacy/` | `legacy/` | 51 | 437,646 | 25 Dec 04:17 to 25 Dec 05:10 |
| `audit/legacy_verify/` | `legacy_verify/` | 68 | 647,741 | 25 Dec 05:20 to 25 Dec 06:26 |
| `audit/hygiene/` (only the files named below) | `hygiene/` | 1 | 1,100 | 25 Dec 04:57 to 25 Dec 04:57 |
| `audit/hygiene_verify/` (only the files named below) | `hygiene_verify/` | 3 | 4,327 | 25 Dec 05:46 to 25 Dec 05:48 |
| `lead/audit_results/` | `audit_results/` | 18 | 657,722 | 25 Dec 05:09 to 25 Dec 07:33 |
| `lead/claims/` | `claims/` | 22 | 303,226 | 25 Dec 23:31 to 26 Dec 01:09 |
| `baseline_run0/` | `baseline_run0/` | 3 | 44,506 | 25 Dec 04:33 to 25 Dec 04:34 |
| all | | 684 | 8,403,072 | |

All audit scripts ran with the interpreter `/home/user/.venvs/ltl/bin/python`: Python 3.12.3, torch 2.15.0+cpu, neat-python 0.93 (the commit that `requirements.txt` pins) and mlflow 3.19.0.
Each auditor and each verifier wrote its scripts and outputs into a scratch directory of its own.
The docstring of a script or the reproduction field of its finding gives the command that ran it.
Many commands ran from the repository root, for example `cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_evolve_dynamics.py VARIANT GENERATIONS RANDOM_SEED`.
The scripts of vaestatic and legacy ran in working directories of their own under the scratch directory.
The verifiers' commands are in the `checked_how` fields of `audit_results/verify_<area>.json`.

- `core/` holds the scripts of the core auditor (`q1_*.py` to `q5_*.py`, `common.py` and `liveness.py`) and their outputs.
  `neat-config-weights-only` is a copy of `neat-config-update-rules` in which every operator except weight mutation is switched off; `neat-config-proposed` is `neat-config-update-rules` with the auditor's proposed change, `enabled_mutate_rate = 0.0`.
- `core_verify/` holds the verifier's scripts `v1_*.py` to `v8_*.py` and their outputs.
  `run_one.sh ARM GENERATIONS SEED` ran `v_evolve.py` from the repository root; `proposed_tests_run/` holds the auditor's proposed tests as the verifier ran them.
- `method/` holds the scripts of the method auditor (`e1_*.py` to `e14_*.py` and `common.py`) and their outputs.
  It also holds two configurations (`neat-config-constants-only` and `neat-config-pop12`) and four short runs of `evolve_update_rules.py` (`finalval_g3/`, `det_a/`, `det_b/` and `det_same/`).
- `method_verify/` holds the verifier's scripts `v1_*.py` to `v16_*.py`, their outputs and short runs.
  `env_runs.sh` ran one short command under three SIMD code paths of torch (`env_avx512/`, `env_avx2/` and `env_default/`); `findings.json` is a copy of the method findings.
- `tasks/` holds the scripts of the tasks auditor, their outputs and their JSON tables; `protolib.py` repeats the update loop of `run_rule_on_problem`.
- `tasks_verify/` holds the verifier's scripts `v1_*.py` to `v12_*.py` and their outputs; `drive_a.sh` and `drive_b.sh` ran some of them from the repository root with `PYTHONPATH=/home/user/learning-to-learn:$V`.
- `vaestatic/` holds the scripts of the vaestatic auditor (`common.py`, `exp01_*.py` to `exp08_*.py` and `exp05d_values_identical.py`) and their logs.
  They ran in the subdirectory `run/` of the auditor's scratch directory with `PYTHONPATH=/home/user/learning-to-learn`; the model checkpoints they wrote (`*.pt`) are not kept.
- `vaestatic_verify/` holds the verifier's scripts `v01_*.py` to `v31_*.py`, more outputs in `out/` and three edited copies of `search_space_compression.py` of `57d8c65`.
  `v04_make_indent_copies.py` wrote `patched4/` and `patched8/`, which indent lines 1736 to 2174 by 4 and by 8 columns; `patched_fix/` holds the two one-line changes that `v30_fix_checks.py` checks.
- `vaeempirical/` holds the scripts of the vaeempirical auditor (`exp1_*.py` to `exp7_*.py`, `common.py` and `harness.py`) and their results (`result_*.json` and `out_*.txt`).
- `vaeempirical_verify/` holds the verifier's scripts and outputs.
  `repo_copy/` held a copy of the files of `57d8c65` in which the verifier swapped in edited versions of `search_space_compression.py`; only those four versions (`ssc_*.py.txt`) are kept.
- `legacy/` holds the scripts and outputs of the legacy auditor in `q1/` to `q6/` and `scripts_check/`.
  Its run directories held symbolic links `computation_graphs` to the repository's `computation_graphs/`, which are not kept.
- `legacy_verify/` holds the verifier's scripts and run directories (`run*/`, `gen0/` and `viz/`), set up the same way.
- `hygiene/` and `hygiene_verify/` hold four files of the hygiene audit that support README lines 296, 297 and 364 through finding hygiene-6 (see [Files left out](#files-left-out)).
- `audit_results/` holds the reports: `audit_<area>.json` (findings or, for literature, recommendations and references) and `verify_<area>.json` (verdicts) for the eight areas.
  `audit_literature.txt` and `audit_method.txt` hold two of these reports as plain text.
- `claims/` holds the two reports of the README work and those of the scripts and outputs they cite that the rules of [Files left out](#files-left-out) keep.
  `source_report.md` names the source of each statement of the draft, and `final_report.md` records each change from the draft to the final text with its check.
  `work/findings.txt` and `work/verdicts.txt` are extracts of the findings and verdicts that the work used; `work/scripts/find_quotes.py` located every quotation (item C12 of `source_report.md`).
  The scripts of `revise/` ran with `python -I` (lines 44 to 46 of `final_report.md`), and their outputs are the `.out` files of the same name; `percentages.out` comes from inline code (`python -I -c`).
- `baseline_run0/` holds the coordinating agent's rerun of README run 0 with the code of `57d8c65`: `summary.json`, `stdout.log` and `stderr.log` of `evolve_update_rules.py`.
  `summary.json` records the arguments: 40 generations, 30 and 150 steps, 8 meta-training and 40 held-out problems, random seed 0 and the selection objective `training_area`.
  The method audit and the README work read this summary.

Some outputs quote text that tools printed for AI agents: the `suspicious_instruction_phrases` fields of the reports list such text, and MLflow's hint that suggests loading a skill appears in seven files.
This text is a record of what the tools printed and asks nothing of the reader.

## Running a script again

A script runs only against the code it read and at the paths it names.

1. Check out `47a686e`, which holds the code of `57d8c65` with the torch pin, next to the current checkout: `git worktree add --detach ../learning-to-learn-47a686e 47a686e`.
   Without Git history, `mkdir ../learning-to-learn-47a686e && git archive 47a686e | tar -x -C ../learning-to-learn-47a686e` writes the same files.
2. Install its requirements in a Python 3.12 environment: `python -m pip install -r requirements.txt` in that directory.
3. Write the 26 TorchScript seed files `computation_graphs/optimizers/*_backprop.pt` that `main.py` and scripts of `legacy/` and `legacy_verify/` load: run `bash create-optimizer-graphs.sh` in the checkout with the Python of step 2 first on `PATH`.
   No commit holds these files, because `computation_graphs/optimizers/.gitignore` ignores `*.pt`; the checkout of the audit wrote them at 04:09 UTC on 25 December.
   Files written this way hold the same TorchScript code as those of the audit; of the members of their zip archives, only `.data/serialization_id` and the debug information `code/__torch__.py.debug_pkl` differ.
4. Give the scripts the paths they name: 96 of the 243 scripts (`*.py` and `*.sh`) name `/home/user/learning-to-learn` and 82 name `/tmp/claude-0/s/053510900313/scratchpad`.
   Where these paths do not exist, copy the files of an area to `/tmp/claude-0/s/053510900313/scratchpad/audit/<area>/` and make `/home/user/learning-to-learn` a symbolic link to the checkout; where they exist, change these paths in copies of the scripts.
5. Run the command from the docstring of the script or from the reproduction field of its finding.

Many scripts read `.pkl` or `.pt` files that an earlier script of the same area wrote.
These files are not kept here (see [Files left out](#files-left-out)), so the script that wrote them has to run first.
`claims/revise/check_growth_intervention.py`, `check_growth_slope.py` and `show_node_44.py` import the code of `57d8c65` from a directory `code_57d8c65/` next to them.
They also read pickles that scripts of `core/` and `core_verify/` wrote.
These commands write that directory into a copy of `claims/revise/` (`DIRECTORY` is the copy):

```bash
mkdir -p DIRECTORY/code_57d8c65
for f in complexity.py data.py evolve_update_rules.py metrics.py models.py neat-config-update-rules pareto.py tasks.py update_rule_graph.py; do
  git show "57d8c65:$f" > "DIRECTORY/code_57d8c65/$f"
done
```

The nine files that these commands write equal the files of the original `code_57d8c65/` byte for byte.

## Files left out

Apart from `audit/hygiene/` and `audit/hygiene_verify/`, the scratch directories of the table above hold 2,020 files and symbolic links (212,468,031 bytes).
The rules below, applied in this order, keep 680 files (8,404,037 bytes) and leave out 1,340 (204,063,994 bytes).

1. The four copies of the worktree that the README work made under `lead/claims/` are left out whole.
   Each of their files equals the file at the same path of `2066118`, except `README.md` in three of them.
   That `README.md` is the draft of the README work (`verify/copy/` and `work/copy_with_draft/`, in no commit) or its final text (`revise/copy/`, which `git show 6584a6d:README.md | sed 322d` reproduces byte for byte).
2. Of `lead/claims/`, only the two reports and the scripts and outputs under `work/`, `verify/` and `revise/` that the reports cite go on to the rules below; the table below lists the 18 other files.
3. The directories `mutants/` and `proposed_run/` of `audit/core/` (working files of the core auditor's mutation testing and of a test run) and every `__pycache__/` are left out.
4. The directories `debug_guided_offspring/` are left out: the code of `57d8c65` writes them while it runs (lines 741, 769 and 777 of `population.py`; line 1209 of `search_space_compression.py`), and `.gitignore` ignores them.
5. Files of the types `.pkl`, `.pt`, `.npz` and `.gz` are left out.
   So are the SQLite databases `.dat` (coverage data) and `.db` (MLflow tracking stores).
6. Six task prompts of verifier agents are left out: they are instructions to an AI agent, not evidence.
7. A file that equals a file of a commit is left out; `git show COMMIT:PATH` gives its bytes (table below).
   The check compared the Git blob hash of every file with the blobs of the 174 commits that `git log --all` listed when the selection ran.
   A later check found no file here equal to a file of the 180 commits that `git log --all` listed at 03:27 UTC on 26 December 2026, or of a commit that only the reflog holds.
8. A text file above 500 kB that no finding, verdict or the README names is left out: `audit/core/quad_ops.json` (1,092,935 bytes) and `lead/claims/work/ci_small_run/summary.json` (2,831,636 bytes).
9. The 27 symbolic links are left out: each is named `computation_graphs`, sits in a run directory of `legacy/` or `legacy_verify/` and points to `/home/user/learning-to-learn/computation_graphs`.

`audit/hygiene/` (2,236 files and symbolic links, 117,457,886 bytes) and `audit/hygiene_verify/` (3,613 files and symbolic links, 122,444,816 bytes) are left out: they hold clones of the repository, pip wheels, an install of black and caches of the formatters.
Four of their files are kept, because finding hygiene-6 supports README lines 296, 297 and 364 through them:

- `hygiene/scripts/reproduce_validation_exact.py`, which the reproduction of hygiene-6 runs;
- `hygiene_verify/scripts/baseline_cells.py`, which the verdict of hygiene-2 names;
- `hygiene_verify/baseline_seed0.json` and `hygiene_verify/baseline_seed0.log`, which `baseline_cells.py` wrote and whose numbers the verdict of hygiene-6 quotes (validation: Nesterov 0.696898 and SGD 0.697471 at 30 steps, SGD 0.720154 at 150 steps; training area: AdaBelief 0.651146 at 30 steps and 0.325609 at 150 steps).

<details>
<summary>Files left out, by rule and scratch directory</summary>

| Rule | Scratch directory | Files | Bytes |
|---|---|---|---|
| type `.pkl` | `audit/core/` | 14 | 40,965 |
| type `.pkl` | `audit/core_verify/` | 20 | 123,818 |
| type `.pkl` | `audit/method/` | 16 | 622,286 |
| type `.pkl` | `audit/method_verify/` | 18 | 580,688 |
| type `.pkl` | `audit/vaeempirical_verify/` | 1 | 332,914 |
| type `.pkl` | `lead/claims/` | 1 | 19,498 |
| type `.pkl` | `baseline_run0/` | 1 | 2,239 |
| type `.pt` | `audit/vaestatic/` | 17 | 67,930,094 |
| type `.pt` | `audit/vaestatic_verify/` | 33 | 100,456,006 |
| type `.pt` | `audit/vaeempirical_verify/` | 26 | 118,508 |
| type `.pt` | `audit/legacy/` | 6 | 3,833,533 |
| type `.pt` | `audit/legacy_verify/` | 6 | 3,187,033 |
| type `.npz` | `audit/tasks/` | 1 | 2,181,886 |
| type `.npz` | `audit/tasks_verify/` | 1 | 5,606,543 |
| type `.gz` | `lead/claims/` | 1 | 23,575 |
| type `.dat` (coverage data, SQLite) | `audit/legacy/` | 5 | 266,240 |
| type `.dat` (coverage data, SQLite) | `audit/legacy_verify/` | 4 | 212,992 |
| type `.db` (MLflow tracking store, SQLite) | `audit/legacy/` | 1 | 1,085,440 |
| type `.db` (MLflow tracking store, SQLite) | `audit/legacy_verify/` | 2 | 2,191,360 |
| directory `mutants/` | `audit/core/` | 3 | 46,032 |
| directory `proposed_run/` | `audit/core/` | 2 | 20,261 |
| directory `__pycache__/` | `audit/method/` | 1 | 1,660 |
| directory `__pycache__/` | `audit/method_verify/` | 1 | 2,255 |
| directory `__pycache__/` | `audit/tasks/` | 1 | 20,667 |
| directory `__pycache__/` | `audit/vaestatic/` | 1 | 17,022 |
| directory `__pycache__/` | `audit/vaeempirical/` | 2 | 55,092 |
| directory `debug_guided_offspring/` | `audit/vaestatic/` | 2 | 1,548 |
| directory `debug_guided_offspring/` | `audit/vaestatic_verify/` | 21 | 6,687 |
| directory `debug_guided_offspring/` | `audit/vaeempirical_verify/` | 47 | 14,506 |
| directory `debug_guided_offspring/` | `audit/legacy/` | 148 | 612,210 |
| directory `debug_guided_offspring/` | `audit/legacy_verify/` | 308 | 303,507 |
| symbolic link | `audit/legacy/` | 10 | 470 |
| symbolic link | `audit/legacy_verify/` | 17 | 799 |
| task prompt of an AI agent | `audit/core_verify/` | 1 | 41,854 |
| task prompt of an AI agent | `audit/method_verify/` | 1 | 38,190 |
| task prompt of an AI agent | `audit/tasks_verify/` | 1 | 41,376 |
| task prompt of an AI agent | `audit/vaestatic_verify/` | 1 | 38,578 |
| task prompt of an AI agent | `audit/vaeempirical_verify/` | 1 | 35,432 |
| task prompt of an AI agent | `audit/legacy_verify/` | 1 | 44,623 |
| equal to a file of a commit | `audit/core_verify/` | 1 | 2,263 |
| equal to a file of a commit | `audit/vaeempirical_verify/` | 80 | 1,076,931 |
| equal to a file of a commit | `audit/legacy/` | 13 | 25,063 |
| equal to a file of a commit | `audit/legacy_verify/` | 26 | 51,314 |
| equal to a file of a commit | `lead/claims/` | 12 | 123,177 |
| copy of the worktree, equal to a file of a commit | `lead/claims/` | 441 | 7,905,369 |
| copy of the worktree, not in any commit | `lead/claims/` | 3 | 235,242 |
| cited by the two claims reports, but not under `work/`, `verify/` or `revise/` | `lead/claims/` | 2 | 157,422 |
| not cited by the two claims reports | `lead/claims/` | 16 | 404,255 |
| above 500 kB and cited by no finding, verdict or the README | `audit/core/` | 1 | 1,092,935 |
| above 500 kB and cited by no finding, verdict or the README | `lead/claims/` | 1 | 2,831,636 |
| all | | 1,340 | 204,063,994 |
</details>

<details>
<summary>The four copies of the worktree</summary>

| Scratch directory | Files | Bytes | Equal to a file of 2066118 at the same path | In no commit |
|---|---|---|---|---|
| `lead/claims/revise/copy/` | 111 | 2,039,176 | 110 | 1 (`README.md`) |
| `lead/claims/verify/copy/` | 111 | 2,037,394 | 110 | 1 (`README.md`) |
| `lead/claims/work/copy/` | 111 | 2,026,647 | 111 | 0 |
| `lead/claims/work/copy_with_draft/` | 111 | 2,037,394 | 110 | 1 (`README.md`) |
</details>

<details>
<summary>Files of lead/claims that rule 2 leaves out</summary>

| Scratch file | Bytes | Reason |
|---|---|---|
| `lead/claims/BRIEF.md` | 4,187 | not cited |
| `lead/claims/README_draft.md` | 77,820 | cited, but not under `work/`, `verify/` or `revise/`: the draft of the README work, in no commit; the last table of [Where each measurement comes from](#where-each-measurement-comes-from) maps its lines to those of the README |
| `lead/claims/README_final.md` | 79,602 | cited, but not under `work/`, `verify/` or `revise/`: the final text of the README work, which `git show 6584a6d:README.md \| sed 322d` reproduces byte for byte |
| `lead/claims/revise/core-1.txt` | 9,579 | not cited |
| `lead/claims/revise/method-1.txt` | 10,368 | not cited |
| `lead/claims/revise/method-2.txt` | 9,712 | not cited |
| `lead/claims/revise/method-4-7.txt` | 15,328 | not cited |
| `lead/claims/revise/show_finding.py` | 980 | not cited |
| `lead/claims/revise/task_text.txt` | 105,099 | not cited |
| `lead/claims/revise/tasks-1-5.txt` | 17,851 | not cited |
| `lead/claims/revise/tasks-2.txt` | 12,054 | not cited |
| `lead/claims/verify/changed_region.md` | 14,409 | not cited |
| `lead/claims/verify/evolve_update_rules_57d8c65.py` | 22,810 | not cited; equal to `git show 57d8c65:evolve_update_rules.py` |
| `lead/claims/verify/findings_and_verdicts.txt` | 106,034 | not cited |
| `lead/claims/verify/help_output.txt` | 29,325 | not cited |
| `lead/claims/verify/readme.diff` | 16,359 | not cited |
| `lead/claims/work/draft_section.txt` | 15,080 | not cited |
| `lead/claims/work/new_section.md` | 15,080 | not cited |
</details>

<details>
<summary>Task prompts of agents</summary>

| Scratch file | Bytes |
|---|---|
| `audit/core_verify/task_text.txt` | 41,854 |
| `audit/legacy_verify/task_text.txt` | 44,623 |
| `audit/method_verify/task_text.txt` | 38,190 |
| `audit/tasks_verify/task_prompt.txt` | 41,376 |
| `audit/vaeempirical_verify/task_text.txt` | 35,432 |
| `audit/vaestatic_verify/out/task_text.txt` | 38,578 |
</details>

<details>
<summary>Files equal to a file of a commit, outside the copies of the worktree</summary>

| `git show` argument | Files | Scratch files |
|---|---|---|
| `57d8c65:attributes.py` | 1 | `audit/vaeempirical_verify/repo_copy/attributes.py` |
| `57d8c65:complexity.py` | 2 | `audit/vaeempirical_verify/repo_copy/complexity.py`<br>`lead/claims/revise/code_57d8c65/complexity.py` |
| `57d8c65:computation_graphs/functions/activation.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/functions/activation.py` |
| `57d8c65:computation_graphs/functions/aggregation.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/functions/aggregation.py` |
| `57d8c65:computation_graphs/node.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/node.py` |
| `57d8c65:computation_graphs/optimizers/.gitignore` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/.gitignore` |
| `57d8c65:computation_graphs/optimizers/ada_belief_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/ada_belief_backprop.py` |
| `57d8c65:computation_graphs/optimizers/adafactor_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/adafactor_backprop.py` |
| `57d8c65:computation_graphs/optimizers/adagrad_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/adagrad_backprop.py` |
| `57d8c65:computation_graphs/optimizers/adagrad_norm_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/adagrad_norm_backprop.py` |
| `57d8c65:computation_graphs/optimizers/adahessian_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/adahessian_backprop.py` |
| `57d8c65:computation_graphs/optimizers/adam_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/adam_backprop.py` |
| `57d8c65:computation_graphs/optimizers/adamw_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/adamw_backprop.py` |
| `57d8c65:computation_graphs/optimizers/adan_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/adan_backprop.py` |
| `57d8c65:computation_graphs/optimizers/adanorm_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/adanorm_backprop.py` |
| `57d8c65:computation_graphs/optimizers/ftrl_proximal_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/ftrl_proximal_backprop.py` |
| `57d8c65:computation_graphs/optimizers/gradient_descent_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/gradient_descent_backprop.py` |
| `57d8c65:computation_graphs/optimizers/irprop_plus_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/irprop_plus_backprop.py` |
| `57d8c65:computation_graphs/optimizers/lamb_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/lamb_backprop.py` |
| `57d8c65:computation_graphs/optimizers/lion_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/lion_backprop.py` |
| `57d8c65:computation_graphs/optimizers/lookahead_adam_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/lookahead_adam_backprop.py` |
| `57d8c65:computation_graphs/optimizers/lookahead_rmsprop_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/lookahead_rmsprop_backprop.py` |
| `57d8c65:computation_graphs/optimizers/momentum_sgd_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/momentum_sgd_backprop.py` |
| `57d8c65:computation_graphs/optimizers/nesterov_sgd_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/nesterov_sgd_backprop.py` |
| `57d8c65:computation_graphs/optimizers/qhadam_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/qhadam_backprop.py` |
| `57d8c65:computation_graphs/optimizers/radam_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/radam_backprop.py` |
| `57d8c65:computation_graphs/optimizers/rmsprop_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/rmsprop_backprop.py` |
| `57d8c65:computation_graphs/optimizers/rmsprop_norm_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/rmsprop_norm_backprop.py` |
| `57d8c65:computation_graphs/optimizers/rprop_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/rprop_backprop.py` |
| `57d8c65:computation_graphs/optimizers/scaled_signsgd_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/scaled_signsgd_backprop.py` |
| `57d8c65:computation_graphs/optimizers/sgdw_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/sgdw_backprop.py` |
| `57d8c65:computation_graphs/optimizers/yogi_backprop.py` | 1 | `audit/vaeempirical_verify/repo_copy/computation_graphs/optimizers/yogi_backprop.py` |
| `57d8c65:data.py` | 2 | `audit/vaeempirical_verify/repo_copy/data.py`<br>`lead/claims/revise/code_57d8c65/data.py` |
| `57d8c65:debug_guided_offspring.py` | 1 | `audit/vaeempirical_verify/repo_copy/debug_guided_offspring.py` |
| `57d8c65:evolve_update_rules.py` | 4 | `audit/vaeempirical_verify/repo_copy/evolve_update_rules.py`<br>`lead/claims/revise/code_57d8c65/evolve_update_rules.py`<br>`lead/claims/revise/evolve_update_rules_57d8c65.py`<br>`lead/claims/work/evolve_update_rules_57d8c65.py` |
| `57d8c65:find_inverted_trends_mlflow.py` | 1 | `audit/vaeempirical_verify/repo_copy/find_inverted_trends_mlflow.py` |
| `57d8c65:genes.py` | 1 | `audit/vaeempirical_verify/repo_copy/genes.py` |
| `57d8c65:genome.py` | 1 | `audit/vaeempirical_verify/repo_copy/genome.py` |
| `57d8c65:graph_builder.py` | 1 | `audit/vaeempirical_verify/repo_copy/graph_builder.py` |
| `57d8c65:graph_ir.py` | 1 | `audit/vaeempirical_verify/repo_copy/graph_ir.py` |
| `57d8c65:loop_blocks.py` | 1 | `audit/vaeempirical_verify/repo_copy/loop_blocks.py` |
| `57d8c65:main.py` | 1 | `audit/vaeempirical_verify/repo_copy/main.py` |
| `57d8c65:metrics.py` | 2 | `audit/vaeempirical_verify/repo_copy/metrics.py`<br>`lead/claims/revise/code_57d8c65/metrics.py` |
| `57d8c65:models.py` | 2 | `audit/vaeempirical_verify/repo_copy/models.py`<br>`lead/claims/revise/code_57d8c65/models.py` |
| `57d8c65:neat-config` | 31 | 31 files named `neat-config` in `audit/legacy/q3/mlflow_run/`, `audit/legacy/q3/mlflow_run/mlruns/1/0a952ccd9b0e4b4f8e51e9a349f4b225/artifacts/`, `audit/legacy/q4/cwd/`, `audit/legacy/q4/elite_run/`, `audit/legacy/q4/latent_run/`, `audit/legacy/q5/g0/`, `audit/legacy/q5/run1/`, `audit/legacy/q5/seed0_g3/`, `audit/legacy/q6/fast_g2/`, `audit/legacy/q6/run_g2/`, `audit/legacy/q6/tests_cwd/`, `audit/legacy_verify/run1/`, `audit/legacy_verify/run2/`, `audit/legacy_verify/run3/`, `audit/legacy_verify/runA/`, `audit/legacy_verify/runN/`, `audit/legacy_verify/runT/`, `audit/legacy_verify/run_cov/`, `audit/legacy_verify/run_cov2/`, `audit/legacy_verify/run_filestore/`, `audit/legacy_verify/run_g0/`, `audit/legacy_verify/run_lat0a/`, `audit/legacy_verify/run_lat0b/`, `audit/legacy_verify/run_lat3/`, `audit/legacy_verify/run_lat7/`, `audit/legacy_verify/run_mlflow/`, `audit/legacy_verify/run_mlflow/mlruns/1/8a988487314a46518f635fa865248639/artifacts/`, `audit/legacy_verify/run_posteval/`, `audit/legacy_verify/run_posteval/mlruns/1/556627196ade4f4ab3945a79961eda5d/artifacts/`, `audit/legacy_verify/run_seed2/`, `audit/vaeempirical_verify/repo_copy/` |
| `57d8c65:neat-config-update-rules` | 13 | 13 files named `neat-config-update-rules`, `neat-config-update-rules_57d8c65` in `audit/core_verify/proposed_tests_run/`, `audit/legacy/q4/cwd/`, `audit/legacy/q6/tests_cwd/`, `audit/legacy_verify/run1/`, `audit/legacy_verify/run2/`, `audit/legacy_verify/run3/`, `audit/legacy_verify/runA/`, `audit/legacy_verify/runE/`, `audit/legacy_verify/runN/`, `audit/legacy_verify/runT/`, `audit/vaeempirical_verify/repo_copy/`, `lead/claims/revise/`, `lead/claims/revise/code_57d8c65/` |
| `57d8c65:novelty.py` | 1 | `audit/vaeempirical_verify/repo_copy/novelty.py` |
| `57d8c65:pareto.py` | 2 | `audit/vaeempirical_verify/repo_copy/pareto.py`<br>`lead/claims/revise/code_57d8c65/pareto.py` |
| `57d8c65:population.py` | 1 | `audit/vaeempirical_verify/repo_copy/population.py` |
| `57d8c65:population_visualizer.py` | 1 | `audit/vaeempirical_verify/repo_copy/population_visualizer.py` |
| `57d8c65:pyproject.toml` | 1 | `audit/vaeempirical_verify/repo_copy/pyproject.toml` |
| `57d8c65:relative_rank_stagnation.py` | 1 | `audit/vaeempirical_verify/repo_copy/relative_rank_stagnation.py` |
| `57d8c65:reproduction.py` | 1 | `audit/vaeempirical_verify/repo_copy/reproduction.py` |
| `57d8c65:scripts/analyze_inactive_repair_samples.py` | 1 | `audit/vaeempirical_verify/repo_copy/scripts/analyze_inactive_repair_samples.py` |
| `57d8c65:scripts/diagnose_offspring_validity.py` | 1 | `audit/vaeempirical_verify/repo_copy/scripts/diagnose_offspring_validity.py` |
| `57d8c65:scripts/evaluate_latent_guidance.py` | 1 | `audit/vaeempirical_verify/repo_copy/scripts/evaluate_latent_guidance.py` |
| `57d8c65:scripts/pt_to_mermaid.py` | 1 | `audit/vaeempirical_verify/repo_copy/scripts/pt_to_mermaid.py` |
| `57d8c65:scripts/verify_optimizers.py` | 1 | `audit/vaeempirical_verify/repo_copy/scripts/verify_optimizers.py` |
| `57d8c65:scripts/visualize_final_population.py` | 1 | `audit/vaeempirical_verify/repo_copy/scripts/visualize_final_population.py` |
| `57d8c65:search_space_compression.py` | 2 | `audit/vaeempirical_verify/repo_copy/search_space_compression.py`<br>`audit/vaeempirical_verify/repo_copy/ssc_original.py.txt` |
| `57d8c65:tasks.py` | 2 | `audit/vaeempirical_verify/repo_copy/tasks.py`<br>`lead/claims/revise/code_57d8c65/tasks.py` |
| `57d8c65:tests/conftest.py` | 1 | `audit/vaeempirical_verify/repo_copy/tests/conftest.py` |
| `57d8c65:tests/factories.py` | 1 | `audit/vaeempirical_verify/repo_copy/tests/factories.py` |
| `57d8c65:tests/test_genome_limits.py` | 1 | `audit/vaeempirical_verify/repo_copy/tests/test_genome_limits.py` |
| `57d8c65:tests/test_graph_builder.py` | 1 | `audit/vaeempirical_verify/repo_copy/tests/test_graph_builder.py` |
| `57d8c65:tests/test_guided_reproduction.py` | 1 | `audit/vaeempirical_verify/repo_copy/tests/test_guided_reproduction.py` |
| `57d8c65:tests/test_loop_blocks.py` | 1 | `audit/vaeempirical_verify/repo_copy/tests/test_loop_blocks.py` |
| `57d8c65:tests/test_main_config.py` | 1 | `audit/vaeempirical_verify/repo_copy/tests/test_main_config.py` |
| `57d8c65:tests/test_novelty.py` | 1 | `audit/vaeempirical_verify/repo_copy/tests/test_novelty.py` |
| `57d8c65:tests/test_pareto.py` | 1 | `audit/vaeempirical_verify/repo_copy/tests/test_pareto.py` |
| `57d8c65:tests/test_population.py` | 1 | `audit/vaeempirical_verify/repo_copy/tests/test_population.py` |
| `57d8c65:tests/test_population_visualizer.py` | 1 | `audit/vaeempirical_verify/repo_copy/tests/test_population_visualizer.py` |
| `57d8c65:tests/test_relative_rank_stagnation.py` | 1 | `audit/vaeempirical_verify/repo_copy/tests/test_relative_rank_stagnation.py` |
| `57d8c65:tests/test_search_space_compression.py` | 1 | `audit/vaeempirical_verify/repo_copy/tests/test_search_space_compression.py` |
| `57d8c65:tests/test_update_rule_graph.py` | 1 | `audit/vaeempirical_verify/repo_copy/tests/test_update_rule_graph.py` |
| `57d8c65:torchscript_utils.py` | 1 | `audit/vaeempirical_verify/repo_copy/torchscript_utils.py` |
| `57d8c65:update_rule_graph.py` | 2 | `audit/vaeempirical_verify/repo_copy/update_rule_graph.py`<br>`lead/claims/revise/code_57d8c65/update_rule_graph.py` |
| `57d8c65:update_rule_vae_bridge.py` | 1 | `audit/vaeempirical_verify/repo_copy/update_rule_vae_bridge.py` |
| `57d8c65:utility.py` | 1 | `audit/vaeempirical_verify/repo_copy/utility.py` |
</details>

<details>
<summary>Every file above 500 kB</summary>

No file here is larger than 333,734 bytes.

| Scratch file | Bytes | Named in a finding, a verdict or the README | Decision |
|---|---|---|---|
| `audit/core/quad_ops.json` | 1,092,935 | no | left out: size |
| `audit/legacy/q3/mlflow_run/final_population/population_gen00002_20261225-045213.pt` | 782,142 | no | left out: type .pt |
| `audit/legacy/q3/mlflow_run/mlflow.db` | 1,085,440 | by file name, in the findings or verdicts of its area | left out: type .db |
| `audit/legacy/q3/mlflow_run/mlruns/1/0a952ccd9b0e4b4f8e51e9a349f4b225/artifacts/population_gen00002_20261225-045213.pt` | 782,142 | no | left out: type .pt |
| `audit/legacy/q4/elite_run/final_population/population_gen00002_20261225-044337.pt` | 591,534 | no | left out: type .pt |
| `audit/legacy/q5/g0/final_population/population_gen00000_20261225-044734.pt` | 539,575 | no | left out: type .pt |
| `audit/legacy/q5/run1/final_population/population_gen00001_20261225-042120.pt` | 550,833 | no | left out: type .pt |
| `audit/legacy/q6/fast_g2/final_population/population_gen00002_20261225-043919.pt` | 587,307 | no | left out: type .pt |
| `audit/legacy_verify/run1/final_population/population_gen00001_20261225-052422.pt` | 687,356 | no | left out: type .pt |
| `audit/legacy_verify/run_g0/final_population/population_gen00000_20261225-054208.pt` | 539,575 | no | left out: type .pt |
| `audit/legacy_verify/run_mlflow/final_population/population_gen00001_20261225-054550.pt` | 584,815 | no | left out: type .pt |
| `audit/legacy_verify/run_mlflow/mlflow.db` | 1,146,880 | by file name, in the findings or verdicts of its area | left out: type .db |
| `audit/legacy_verify/run_mlflow/mlruns/1/8a988487314a46518f635fa865248639/artifacts/population_gen00001_20261225-054550.pt` | 584,815 | no | left out: type .pt |
| `audit/legacy_verify/run_posteval/mlflow.db` | 1,044,480 | by file name, in the findings or verdicts of its area | left out: type .db |
| `audit/tasks/q1_curves.npz` | 2,181,886 | by file name, in the findings or verdicts of its area | left out: type .npz |
| `audit/tasks_verify/v3_curves.npz` | 5,606,543 | no | left out: type .npz |
| `audit/vaestatic/base_e100.pt` | 3,951,307 | by file name, in the findings or verdicts of its area | left out: type .pt |
| `audit/vaestatic/base_e200.pt` | 3,993,739 | by file name, in the findings or verdicts of its area | left out: type .pt |
| `audit/vaestatic/base_e200_TAINTED_no_vocab_registration.pt` | 3,987,019 | no | left out: type .pt |
| `audit/vaestatic/f10_e100.pt` | 3,762,641 | by file name, in the findings or verdicts of its area | left out: type .pt |
| `audit/vaestatic/g10_oracle_e100.pt` | 3,700,643 | by file name, in the findings or verdicts of its area | left out: type .pt |
| `audit/vaestatic/g10_oracle_e200.pt` | 3,742,179 | by file name, in the findings or verdicts of its area | left out: type .pt |
| `audit/vaestatic/n10_nonoise_e100.pt` | 3,764,961 | by file name, in the findings or verdicts of its area | left out: type .pt |
| `audit/vaestatic/p10_oracle_e100.pt` | 5,040,363 | by file name, in the findings or verdicts of its area | left out: type .pt |
| `audit/vaestatic/s3_A_unmodified.pt` | 4,303,717 | by file name, in the findings or verdicts of its area | left out: type .pt |
| `audit/vaestatic/s3_B_oracle.pt` | 4,229,821 | by file name, in the findings or verdicts of its area | left out: type .pt |
| `audit/vaestatic/s3_C_oracle_bs1.pt` | 3,966,305 | no | left out: type .pt |
| `audit/vaestatic/s3_D_oracle_bs1_gdnid.pt` | 3,696,735 | no | left out: type .pt |
| `audit/vaestatic/s3_F_real_bs1_gdnid_namecond.pt` | 3,980,938 | by file name, in the findings or verdicts of its area | left out: type .pt |
| `audit/vaestatic/s3_G400_oracle_bs1_gdnid_namecond.pt` | 3,806,131 | no | left out: type .pt |
| `audit/vaestatic/s3_G_oracle_bs1_gdnid_namecond.pt` | 3,912,422 | no | left out: type .pt |
| `audit/vaestatic/s3_I_oracle_bs1_namecond.pt` | 4,183,002 | no | left out: type .pt |
| `audit/vaestatic/tmp_calib.pt` | 3,908,171 | no | left out: type .pt |
| `audit/vaestatic_verify/out/auditor_base_e200.pt` | 1,460,858 | no | left out: type .pt |
| `audit/vaestatic_verify/out/auditor_f10_e100.pt` | 1,488,499 | no | left out: type .pt |
| `audit/vaestatic_verify/out/auditor_g10_oracle_e200.pt` | 1,490,195 | no | left out: type .pt |
| `audit/vaestatic_verify/out/auditor_p10_oracle_e100.pt` | 1,802,976 | no | left out: type .pt |
| `audit/vaestatic_verify/out/auditor_s3_A_unmodified.pt` | 1,448,300 | no | left out: type .pt |
| `audit/vaestatic_verify/out/auditor_s3_F_real_bs1_gdnid_namecond.pt` | 1,477,015 | no | left out: type .pt |
| `audit/vaestatic_verify/out/f3_C.pt` | 3,943,342 | no | left out: type .pt |
| `audit/vaestatic_verify/out/f3_D.pt` | 3,667,784 | no | left out: type .pt |
| `audit/vaestatic_verify/out/f3_F.pt` | 3,934,231 | no | left out: type .pt |
| `audit/vaestatic_verify/out/f3_F_a.pt` | 3,817,439 | no | left out: type .pt |
| `audit/vaestatic_verify/out/f3_G.pt` | 3,772,000 | no | left out: type .pt |
| `audit/vaestatic_verify/out/f3_G668.pt` | 3,879,789 | no | left out: type .pt |
| `audit/vaestatic_verify/out/f3_I.pt` | 4,146,054 | no | left out: type .pt |
| `audit/vaestatic_verify/out/f3_I_a.pt` | 4,029,320 | no | left out: type .pt |
| `audit/vaestatic_verify/out/f3_R.pt` | 4,048,454 | no | left out: type .pt |
| `audit/vaestatic_verify/out/n10_e100.pt` | 3,767,314 | no | left out: type .pt |
| `audit/vaestatic_verify/out/n10_e50.pt` | 3,747,033 | no | left out: type .pt |
| `audit/vaestatic_verify/out/o10_e100.pt` | 3,704,007 | no | left out: type .pt |
| `audit/vaestatic_verify/out/o10_e200.pt` | 3,742,343 | no | left out: type .pt |
| `audit/vaestatic_verify/out/p10_e100.pt` | 5,078,715 | no | left out: type .pt |
| `audit/vaestatic_verify/out/p10_e50.pt` | 5,058,603 | no | left out: type .pt |
| `audit/vaestatic_verify/out/r10_e100.pt` | 3,766,290 | no | left out: type .pt |
| `audit/vaestatic_verify/out/readme_e100.pt` | 1,463,048 | no | left out: type .pt |
| `audit/vaestatic_verify/out/readme_e200.pt` | 1,463,048 | no | left out: type .pt |
| `audit/vaestatic_verify/out/registry_state.pt` | 1,471,669 | no | left out: type .pt |
| `audit/vaestatic_verify/out/s3_unmodified_b16.pt` | 1,699,898 | no | left out: type .pt |
| `audit/vaestatic_verify/out/smoke20.pt` | 5,008,597 | no | left out: type .pt |
| `audit/vaestatic_verify/out/smoke20b.pt` | 1,447,503 | no | left out: type .pt |
| `audit/vaestatic_verify/out/smoke20r.pt` | 5,010,320 | no | left out: type .pt |
| `audit/vaestatic_verify/out/smoke_e2.pt` | 1,462,159 | no | left out: type .pt |
| `audit/vaestatic_verify/out/u3_b1.pt` | 4,129,555 | no | left out: type .pt |
| `audit/vaestatic_verify/out/u3_b1_a.pt` | 4,016,495 | no | left out: type .pt |
| `lead/claims/work/ci_small_run/summary.json` | 2,831,636 | no | left out: size |
</details>

## Where each measurement comes from

The table maps each line of the README subsection "Results on the first benchmark (commit 57d8c65)" that states a measurement to the files here that support it.
Line numbers are those of `README.md` in the commit that adds this directory; the subsection spans lines 288 to 365.
The rows come from `claims/final_report.md`, `claims/source_report.md` and the verdicts in `audit_results/verify_<area>.json`.
A script checked that every named file is here and holds the numbers that its row takes from it.
Line n of the final text in `claims/final_report.md` is README line n up to 321 and README line n + 1 from 322 on, because line 322 was added after that report.
`claims/source_report.md` numbers the lines of the draft (`L<n>`), which is not kept here; the last table of this section gives the README line of each line of the draft.
Lines 310, 322, 323, 351 and 359 state no measurement; neither do the item headings in lines 325, 335, 342, 347, 352 and 358.

| README line | Statement | Files under docs/audit-2026-12 | Note |
|---|---|---|---|
| 289 | setup: 40 generations, 60 genomes, 8 and 40 problems | `claims/revise/read_run0_summary.out`<br>`baseline_run0/summary.json` | run 0 only; the arguments of runs 1 and 2 are in no file |
| 290 | the current code has more baselines | `claims/work/ci_small_run.stdout`<br>`claims/final_report.md` | about the code of 2066118, not a measurement of 57d8c65 |
| 292 | caption: ratios clipped to [1/1000, 1000], a diverged run counts as 1000 | `claims/final_report.md`<br>`audit_results/audit_tasks.json` | code: `git show 57d8c65:evolve_update_rules.py`, lines 66, 157-160 and 176-185 |
| 296 | run 0, 30 steps: 0.595, 0.651 (AdaBelief), 0.895, 0.697 (Nesterov) | `claims/revise/read_run0_summary.out`<br>`method_verify/v1_run0.out`<br>`hygiene_verify/baseline_seed0.log`<br>`baseline_run0/summary.json` |  |
| 297 | run 0, 150 steps: 0.233, 0.326 (AdaBelief), 1.302, 0.720 (SGD) | `claims/revise/read_run0_summary.out`<br>`method_verify/v1_run0.out`<br>`hygiene_verify/baseline_seed0.log` |  |
| 298 | run 1, 30 steps: best tuned seeds 0.695 (AdaBelief), 0.743 (Nesterov) | `method_verify/v1_run1.out` | evolved columns 0.715 and 0.749: no file (README only) |
| 299 | run 1, 150 steps: best tuned seeds 0.356 (AdaBelief), 0.756 (SGD) | `method_verify/v1_run1.out` | evolved columns 0.602 and 0.848: no file (README only) |
| 300 | run 2, 30 steps: best tuned seeds 0.604 (AdaBelief), 0.627 (Nesterov) | `method_verify/v1_run2.out` | evolved columns 0.579 and 0.743: no file (README only) |
| 301 | run 2, 150 steps: best tuned seeds 0.332 (AdaBelief), 0.641 (SGD) | `method_verify/v1_run2.out` | evolved columns 0.253 and 1.117: no file (README only) |
| 303 | run 0: faster than AdaBelief on 32/40 and 40/40; p <= 1.1e-4 against each seed | `claims/revise/read_run0_summary.out`<br>`audit_results/verify_method.json` |  |
| 304 | run 2 in the order of run 0; run 1 slower than tuned AdaBelief (0.715 against 0.695, 0.602 against 0.356) | `method_verify/v1_run1.out`<br>`method_verify/v1_run2.out`<br>`audit_results/verify_method.json` | the evolved values of runs 1 and 2 (0.715 and 0.602; 0.579 and 0.253 for the order of run 2): README only |
| 305 | runs 1 and 2 were not rerun; their summary files are not in the repository | `audit_results/verify_method.json`<br>`audit_results/audit_method.json` | not a measurement |
| 306 | every row: the evolved rule has the higher validation ratio | `claims/revise/read_run0_summary.out`<br>`claims/final_report.md` | rows of runs 1 and 2: README only |
| 307 | run 0, 30 steps: lower validation than SGD on 2/40, than any other seed on at most 6/40, p <= 1.9e-6 | `claims/revise/read_run0_summary.out` |  |
| 308 | 150 steps: validation ratios 1.302; momentum, Adam, AdamW, AdaBelief, Lion 2.509 to 1.075 | `claims/revise/read_run0_summary.out` | 1.117 of run 2: README only |
| 309 | run 0, 150 steps: p >= 0.29 against the first four; lower than Lion on 10/40 (p = 3.8e-4) | `claims/revise/read_run0_summary.out` |  |
| 311 | among the fastest rules a faster fall goes with a higher validation loss | `tasks_verify/v12_regression_fixed.out`<br>`tasks_verify/v12_topk.py` |  |
| 312 | Spearman of area and validation over the 10 tuned seeds: -0.20, -0.61, -0.25 | `method_verify/v1_run0.out`<br>`method_verify/v1_run1.out`<br>`method_verify/v1_run2.out`<br>`audit_results/verify_method.json` | recomputed for this table from the held30 area and val columns of v1_run0/1/2.out: -0.20, -0.61, -0.25 |
| 313 | tuned AdaBelief: lowest validation at step 9; below the noise variance on 30/40 (2/40 at step 30) | `method_verify/v10.out`<br>`audit_results/audit_method.json` |  |
| 314 | run 0: validation log ratio of the best genome from -0.178 to -0.032 | `claims/revise/read_run0_summary.out`<br>`audit_results/verify_method.json` |  |
| 315 | seeds tuned over 10 learning-rate factors at 30 steps | `method_verify/v1_run0.out`<br>`claims/final_report.md` | code: `git show 57d8c65:evolve_update_rules.py`, line 62 |
| 316 | the best tuned seed of each cell is chosen on the held-out problems | `method_verify/v1_run0.out`<br>`audit_results/audit_method.json` |  |
| 317 | the AdaBelief of the table adds epsilon only to the root | `audit_results/audit_core.json`<br>`core_verify/v8_pipeline.out` | code: `git show 57d8c65:update_rule_graph.py`, lines 506-519 |
| 318 | epsilon 1e-16 in both places: 0.6511; 0.3257 against 0.3256 | `core_verify/v8_pipeline.out`<br>`core/q1_adabelief_pipeline_seed0.out`<br>`claims/revise/core-8-hygiene-6.txt` |  |
| 319 | epsilon 1e-8 in both places: 0.6605 and 0.3797; Adam 0.6572 and 0.3425 | `core_verify/v8_pipeline.out`<br>`core/q1_adabelief_pipeline_seed0.out` |  |
| 320 | run 0: 36 of 40 tests p < 0.05, all 36 after Holm | `claims/revise/read_run0_summary.out`<br>`audit_results/verify_method.json` | counted for this table: of the 40 p-values in read_run0_summary.out 36 are below 0.05, also after Holm |
| 326 | weights-only control: 0.6079, 0.6226, 0.6326 after 5 generations (300 evaluations) | `core/q3_three_arms.out`<br>`core/neat-config-weights-only`<br>`audit_results/audit_core.json`<br>`audit_results/verify_core.json` | `git show 57d8c65:neat-config-update-rules` differs from core/neat-config-weights-only in 8 rates |
| 327 | AdaBelief structure; faster than tuned AdaBelief on 30, 39, 40 of 40 (p <= 8.9e-6) | `core/q3_three_arms.out`<br>`audit_results/verify_core.json` |  |
| 328 | 53% of the gap on average (77%, 50%, 32%) | `claims/revise/percentages.out` | the verdict's 76% is corrected to 77% in claims/final_report.md |
| 329 | update size 1.56, 0.61, 0.63 at step 1 and 14.6, 8.7, 3.0 at step 30 | `core/q3_effective_schedule.out`<br>`core_verify/v1b_schedule_2.out`<br>`core/q3_effective_schedule.py` |  |
| 330 | the 10-generation rule of seed 0 stores 0.6356 times its second moment | `claims/revise/show_node_44.out` | the seed: `git show 57d8c65:update_rule_graph.py`, lines 512-514 |
| 331 | weight set to 1: update 0.98 times instead of 14.6; area 0.6444 instead of 0.6079 | `claims/revise/check_growth_slope.out`<br>`claims/revise/check_growth_intervention.out` |  |
| 332 | config of 57d8c65, 300 evaluations: 0.6419, 0.6405, 0.6553; faster on 33, 34, 29 of 40 | `core/q3_paired_arms.out` |  |
| 333 | 150 steps: faster on 32 and 40 of 40 (seeds 0 and 2), slower on all 40 (seed 1) | `core/q3_paired_arms.out` |  |
| 334 | no weights-only evolution of 40 generations | `audit_results/verify_core.json` | not a measurement |
| 336 | 10 evaluations per seed against 2400 for evolution | `audit_results/audit_method.json` |  |
| 337 | random searches with 60 evaluations close 10% to 65% of the gap | `method_verify/v7b.out`<br>`method_verify/v7_run0.out`<br>`audit_results/audit_method.json`<br>`claims/source_report.md` | 65% is the auditor's 60-evaluation control (0.6143) |
| 338 | 240 random: 50% (34% at 150 steps); 60 + 180 refinement: 74% and 70% (70% and 61%) | `method_verify/v7b.out`<br>`method_verify/v7_run0.out`<br>`method_verify/v7c_60.out`<br>`method/e8b_hyperparameter_refine.py` |  |
| 339 | the evolved rule stays faster than each control (p <= 0.032 and p <= 1.2e-7) | `method_verify/v7_run0.out`<br>`method_verify/v7b.out`<br>`method_verify/v7c_60.out`<br>`audit_results/verify_method.json` | 0.032 is the largest 30-step p, 0.0321 in v7_run0.out (evolved against the 240-evaluation search), rounded; the bound 1.2e-7 is in the verdict only, and the archived outputs reach 7.28e-08 |
| 340 | runs 1 and 2: 60-evaluation searches reach 0.668 to 0.676 and 0.582 to 0.587 | `method_verify/v7_run1.out`<br>`method_verify/v7_run2.out`<br>`method_verify/v7e_run1.out`<br>`method_verify/v7e_run2.out` |  |
| 341 | run 1 slower than tuned AdaBelief; run 2 (0.579) 0.4% below the faster search | `method_verify/v7e_run2.out`<br>`claims/revise/percentages.out` | the evolved values of runs 1 and 2 (0.579 itself and the order of run 1): README only |
| 343 | momentum (lr 0.3) at the cap on 0 of 8 meta-training, 2 of 40 and 5 of 40 held-out problems | `tasks_verify/v4_seeds.out` |  |
| 344 | momentum: 1.059 with the 2 problems, 0.738 without; median log ratio -0.162 | `tasks_verify/v4_seeds.out` |  |
| 345 | one problem at the cap moves a mean by 0.18, twice the gap of 0.09 | `claims/revise/percentages.out`<br>`audit_results/audit_tasks.json`<br>`claims/source_report.md` |  |
| 346 | mean validation difference against momentum -0.203; lower on 3 of 40 (median +0.174) | `claims/revise/read_run0_summary.out`<br>`audit_results/verify_method.json` | the median +0.174 is in the verdict only |
| 348 | a 3-generation run with final_validation returns -0.3907*gradient | `method/finalval_g3.stdout`<br>`method_verify/finalval_g3.stdout`<br>`claims/revise/count_finalval_g3_tests.out` |  |
| 349 | none of 20 validation tests below 0.05 (smallest p 0.156); floor 2/2^6 = 0.031 | `claims/revise/count_finalval_g3_tests.out`<br>`claims/source_report.md` |  |
| 350 | two of 20 training-area tests at the floor, one in each direction | `claims/revise/count_finalval_g3_tests.out` |  |
| 353 | validation-tuned seeds span 2.6% (SGD 0.6975, Lion 0.7160); 20 of 45 pairs, 6 after Bonferroni | `method_verify/v10.out`<br>`audit_results/audit_method.json` | v10.out prints "spread 2.7% (log 0.0262)"; the README follows the finding (2.6%), which matches the log spread |
| 354 | first 12 problems: 1 of 45 pairs at p < 0.05 | `tasks/q3_regression_fixed.out`<br>`audit_results/audit_tasks.json` |  |
| 355 | first 20 problems: tuned SGD 1.5% above kernel ridge regression | `tasks_verify/v3_analyze.out`<br>`audit_results/verify_tasks.json` |  |
| 356 | 8 meta-training problems: Spearman 0.81 over 78 pairs, -0.72 among the 10 fastest | `tasks_verify/v12_regression_fixed.out` |  |
| 357 | best SGD learning rate 0.3, 0.1, 0.01 at 30, 150, 1000 steps | `tasks_verify/v3_analyze.out`<br>`tasks_verify/v3_curves.py` |  |
| 360 | sign test: 6 of 6 give p = 0.031, 5 of 5 give 0.0625 | `claims/source_report.md` | scipy binomtest outputs recorded in C5 |
| 361 | three runs give at best p = 0.25; 2 of 3 runs are faster than tuned AdaBelief (p = 1) | `claims/source_report.md`<br>`claims/revise/read_run0_summary.out` | p = 0.25 and p = 1 from C5; run 0 from read_run0_summary.out; the evolved values of runs 1 and 2, on which the count 2 of 3 rests: README only |
| 362 | run 0: evolved minus tuned AdaBelief -0.0895 (95% interval -0.125 to -0.055) | `method_verify/v7_run0.out`<br>`audit_results/audit_method.json` |  |
| 363 | the table was transcribed by hand | `audit_results/audit_hygiene.json` | not a measurement |
| 364 | run 0 rerun: 0.5954 and 0.8945, 0.2331 and 1.3016; baseline columns of all runs agree | `baseline_run0/stdout.log`<br>`claims/revise/read_run0_summary.out`<br>`method_verify/v1_run0.out`<br>`method_verify/v1_run1.out`<br>`method_verify/v1_run2.out`<br>`audit_results/verify_method.json` |  |
| 365 | the evolved columns of runs 1 and 2 were not rerun | `audit_results/verify_method.json` | not a measurement |

These values of the subsection have no file here:

- The evolved-rule columns of runs 1 and 2 in lines 298 to 301 (0.715, 0.749, 0.602 and 0.848; 0.579, 0.743, 0.253 and 1.117) and their uses in lines 304, 306, 308, 341 and 361.
  Runs 1 and 2 were not rerun, and their summary files are not in the repository (line 305).
- The arguments of runs 1 and 2 in line 289; `baseline_run0/summary.json` holds those of run 0 only.

These values come from a verdict, or were counted for this table:

- The median +0.174 of line 346 and the bound p <= 1.2e-7 of line 339 are the method verifier's (`audit_results/verify_method.json`).
  The 150-step comparisons of line 339 that the outputs here print have p-values of at most 7.28e-08.
- Line 339 gives p <= 0.032 at 30 steps, as the finding and the verdict do; the 30-step comparisons of line 339 that the outputs here print have p-values of at most 0.0321 (`method_verify/v7_run0.out`).
- The Spearman correlations of line 312 and the 36 of 40 tests of line 320 were counted for this table from the outputs that the table names.
- Line 328 gives 77% where the verdict gives 76%; `claims/revise/percentages.out` gives 77%.
- Line 353 gives a spread of 2.6% where `method_verify/v10.out` prints 2.7%; the line follows the finding, whose 2.6% matches the log spread that v10.out prints on the same line (0.0262), while 0.7160 / 0.6975 = 1.0265 rounds to 2.7%.

<details>
<summary>Lines of the README draft and lines of the README</summary>

The draft is the file that line 4 of `claims/final_report.md` names; `claims/source_report.md` calls its lines `L1`, `L2` and so on.
The table compares it, with Python's `difflib`, with `README.md` of the commit that adds this directory.
"same text" marks lines that the README holds unchanged.
For each changed line `claims/final_report.md` names the source of its text, with the line numbers of the final text that the start of this section describes.

| Draft lines | README lines | Text |
|---|---|---|
| L1-L268 | 1-268 | same text |
| L269-L270 | 269-270 | changed |
| L271-L282 | 271-282 | same text |
| L283 | 283-285 | changed |
| L284-L287 | 286-289 | same text |
| L288 | 290 | changed |
| L289 | 291 | same text |
| L290 | 292 | changed |
| L291-L303 | 293-305 | same text |
| L304 | 306 | changed |
| L305 | 307 | same text |
| L306 | 308-309 | changed |
| L307 | 310 | same text |
| L308 | 311 | changed |
| L309-L310 | 312-313 | same text |
| L311-L312 | 314-315 | changed |
| L313-L314 | 316-317 | same text |
| L315-L316 | 318-319 | changed |
| L317-L318 | 320-321 | same text |
| none | 322 | added after the README work |
| L319-L321 | 323-325 | same text |
| L322 | 326 | changed |
| L323 | 327 | same text |
| L324-L327 | 328-333 | changed |
| L328-L331 | 334-337 | same text |
| L332 | 338 | changed |
| L333-L342 | 339-348 | same text |
| L343-L344 | 349-350 | changed |
| L345-L355 | 351-361 | same text |
| L356 | 362 | changed |
| L357 | 363 | same text |
| L358 | 364 | changed |
| L359-L576 | 365-582 | same text |
</details>

## Changes to the copies

The files that the agents wrote in `lead/audit_results/` wrap each report in fields of the workflow that ran the agent: `type`, `key`, `agentId`, `sessionId`, `remoteControlDeviceReport` and `toolsUsed`.
These fields name the session, the agent and the tools available to the session, and none of them is part of a finding or a verdict, so the copies here keep only the `result` field.
They are written with the indentation of the originals (`json.dumps` with `indent=1`, without a final newline), so every line of `result` is as the agent wrote it.
The two `.txt` files of `audit_results/` are unchanged.

| file | SHA-256 of the file the agent wrote | bytes | SHA-256 of the copy here | bytes |
|---|---|---|---|---|
| `audit_results/audit_core.json` | `eda4cee56ba53ec2647be6b00c32b27ec17af5d8cc721a09a20ff55245d57598` | 42,628 | `8b5313f2a41ee64d5dd538f234e20a0dacfab189725cdff2b050a9e6210ad593` | 42,206 |
| `audit_results/audit_hygiene.json` | `39f271cbc0dd39ccfe4952164224bce96c118ebab7fcd6c31a41670c47960dd1` | 50,040 | `19b68a93edb049e69b3c38eb980f4137c7b3a469d82f9324cf8968c92a535191` | 49,639 |
| `audit_results/audit_legacy.json` | `ca5a5b5b6f4047eaadfc682f4a80f91f9b1d1ccbea0b71161c6226c51e6cdc7c` | 46,715 | `edd060d94946e82cdc80828f00e7104f41b3d6e63dc343e6d9d94b590f933209` | 46,314 |
| `audit_results/audit_literature.json` | `bd1a3d3bdf3a14ecc5da9e66dcaf777952d293bc2af7a1ca0e17d283c91b3154` | 75,559 | `a011d1ca866ad85d7427cc08530748ecf96565600eb2fc0329fc7120ad59a8f3` | 75,054 |
| `audit_results/audit_method.json` | `90dc85470c9a9fc082e39fedbd18cc6d6409213e650a716bbbcdcdf11a7f0941` | 38,752 | `5cc44456cf2fbeb95b84ab86a96b088f118ec8d457822916c3ed05fd0c0cfd0d` | 38,469 |
| `audit_results/audit_tasks.json` | `39c218a37379dc2593dcad6ab7b8d5af8aa94ad9630f533c1f91330641b009a5` | 40,631 | `3580646b4bebc992bf146c106ec1897de9b5b5148e3b8490d3bc50b4fac25bb6` | 40,327 |
| `audit_results/audit_vaeempirical.json` | `8d11fe05ca3086bd83f801d2f390887da90d149f05ee4c3183020254f4dc3171` | 37,787 | `c6129599eefca1b5407cefaa485cf4a5254c56d6e6530da3da3fb8d61a352d59` | 37,473 |
| `audit_results/audit_vaestatic.json` | `208b7cac7e68c8a52c7fb05461667601f27005a7e676826564739c1e39961dc9` | 40,898 | `d2d62b6e566a7cd565b68dd470a2630974db93753007395f23c4125c5440dc29` | 40,446 |
| `audit_results/verify_core.json` | `a56ec72e60e53a6e478d44fc6c7abe1e36989eda833d4b463509f924ebd1c6bc` | 22,276 | `e7a9caf2c3cdc7004684ba10e31fb5673affeff200685cd1db27e31cdc618529` | 21,824 |
| `audit_results/verify_hygiene.json` | `fff128ef045a3d1f8270d7f694a713a178b1e430685ac48acaf21d0355a9674d` | 24,405 | `0060c7b4b8476aeab9490040cc227ff276b57dc32b798892f767ed90e5c4d841` | 24,014 |
| `audit_results/verify_legacy.json` | `e924544904757e25aeeb85324611ce4b86dfe7e522ab131c56f329ba0d281b0c` | 22,699 | `d8033c9ca309c2eb419efb7b4c5fa41f24575275a882ee504398223a7efc3515` | 22,287 |
| `audit_results/verify_literature.json` | `b888ccd05780be9af971f377114d206b90370c85a69071fbe500934696103b73` | 14,257 | `fde6eab20926cbada6c8c0fa154767493e99fd8923bb77040286b11e8eb5bfd1` | 13,899 |
| `audit_results/verify_method.json` | `0f8f2abf04a66a9dfe97f429c979b847860d2c8f8a66437da095aafb77fe5640` | 26,875 | `65c1aedbd452edd36987ced7acd3dce24ab6308d00a462c23c72d3669af66308` | 26,464 |
| `audit_results/verify_tasks.json` | `49fcd519e9ab8f71258c88c6d0e330351be06e0e29203016f410886486303e62` | 26,455 | `fa1d74ea7cd3186f5619eb4f8dea845df7b11c9a7f48a0bb6e9f2ad7270b43af` | 26,023 |
| `audit_results/verify_vaeempirical.json` | `55a5618f1d8bf62c7601436d1b50d923f37eef27fac742d5037343e81f99e0f9` | 23,374 | `73ee024f469487c59920810c648118377508102f6e334eb5fa2c5ae44ea6ccbf` | 22,942 |
| `audit_results/verify_vaestatic.json` | `58110e2f0f1e56dc3d476c2c4b16e8a63b11afabad358b6e86f2bffec348d5ac` | 23,807 | `cefe00a15045a4d60db3325bafe218c68f0afe1fca672d2f23542e85e3900aab` | 23,385 |

## Checksums

`SHA256SUMS` lists every file here except itself, with paths relative to this directory, sorted in the C locale.
This command checks them: `cd docs/audit-2026-12 && sha256sum -c --quiet SHA256SUMS`.
This command writes the list again after a change to this file: `cd docs/audit-2026-12 && find . -type f ! -name SHA256SUMS -printf '%P\n' | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS`.
