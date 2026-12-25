# Learning to Learn: Memory-Guided Evolution of Computation Graphs via Self-Compressing Fitness-Regularized Latent Space

## Contents
- [Setup and Tests](#setup-and-tests)
- [Existing Literature](#existing-literature)
  - [Neural Architecture Search](#neural-architecture-search)
- [Proposed Solution](#proposed-solution)
  - [Initial Population](#initial-population)
  - [Multi-Objective Fitness (Pareto Optimization)](#multi-objective-fitness-pareto-optimization)
  - [Canonicalized Metrics for Surrogate Guidance](#canonicalized-metrics-for-surrogate-guidance)
  - [Handling Invalid Guided Offspring](#handling-invalid-guided-offspring)
  - [Stabilizing Graph Decoding](#stabilizing-graph-decoding)
  - [Module Freeze Scheduling](#module-freeze-scheduling)
  - [Latent Decoder Relaxation](#latent-decoder-relaxation)
  - [Generative Cross-Species Crossover (Graph-VAE)](#generative-cross-species-crossover-graph-vae)
  - [Other explanations to incorporate](#other-explanations-to-incorporate-todo)
- [Update-Rule Search](#update-rule-search-added-25-december-2026)
  - [Why it exists](#why-it-exists)
  - [What it is](#what-it-is)
  - [Results on the first benchmark (commit 57d8c65)](#results-on-the-first-benchmark-commit-57d8c65)
  - [Graph VAE on update-rule graphs](#graph-vae-on-update-rule-graphs)
- [Experiment Tracking and CLI options](#experiment-tracking-and-cli-options)
- [Visualizing Final Population Snapshots](#visualizing-final-population-snapshots)
- [Other Papers that Might be Useful](#other-papers-that-might-be-useful)
- [Abbreviations](#abbreviations)
- [References](#references)
- [References](#references)

## Setup and Tests
The code is tested with Python 3.12.3 on Linux x86-64 with the CPU build of PyTorch 2.15.0. It does not use a GPU.
On 25 December 2026 the tests and a small update-rule search also passed under Python 3.13.18 with the newest versions that `requirements.txt` allowed (numpy 2.5.5, scipy 1.18.1), and the search gave the same numbers as under Python 3.12.

```
python3.12 -m venv .venv && source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt -c constraints-py312-cpu.txt
python -m pytest -q
```

- `constraints-py312-cpu.txt` lists the package versions with which the tests pass and with which the results in this README were produced. On another platform or Python version, install `requirements.txt` without it.
- Without the extra index, `pip` installs the CUDA build of PyTorch on Linux: about 3.2 GB of packages in place of 0.44 GB (resolver dry runs, 25 December 2026).
- `requirements.txt` holds `torch<2.16`. PyTorch 2.16.0 has no `torch.jit.script`, `torch.jit.load` or `torch.jit.save`, which `main.py` and the seed optimizers call.
- The tests need no generated files and write nothing into the repository. `main.py` needs the TorchScript file of every seed optimizer: build them with `python scripts/build_seed_optimizers.py` (`create-optimizer-graphs.sh` calls the same script).
- `.github/workflows/ci.yml` runs the formatters in check mode, a check for undefined names and star imports (`ruff check --select F821,F811,F823,F403,F405 .`), the tests, the seed build, `--help` of every entry point and a small run of the update-rule search on every pull request and on every push to `main` or to a `claude/` branch. A second job installs the newest package versions that `requirements.txt` allows, without the constraints file, and runs the tests under Python 3.12 and 3.13 every Monday.

## Existing Literature
### Neural Architecture Search
- Limitations of current methods
  - Limited adaptability: The final solution is static (even ones with continued online learning have a static learning paradigm)
  - Most focus only on topology and/or weights
     - “Such experimental trials convinced us that to solve the [Neural Architecture Search] dilemma, the connectionist paradigm alone is not adequate.” [1](#references)
  - Weight sharing speeds up the search by reducing the size of the search space but "there is evidence that [weight sharing] inhibits the search for optimal architectures (Yu et al., 2020)" though this would only apply under some circumstances. [5](#references)
  - Can take a while to find solution
     - [5](#references) addresses this by linearizing the loss function of untrained networks at the data points in each batch and using Kendall’s Tau correlation coefficient, which measures the strength and direction of association that exists between two variables, to determine that an initialized network is not worth training.
     It is uncertain whether this generalizes to harder tasks.
     It also remains to be seen whether it can be used for an unsupervised context.
     It might be adaptable to reinforcement learning but that has not been shown and could prove unstable due to the general sparsity of signal in the reinforcement context.
     It's also unclear if this method can be adapted to spiking neural networks.

## Proposed Solution
### Initial Population
`computation_graphs/optimizers/` includes TorchScript optimizers that seed generation 0. The following algorithms are available out of the box:

- Plain SGD family: `gradient_descent_backprop.py`, `momentum_sgd_backprop.py`, `nesterov_sgd_backprop.py`, `sgdw_backprop.py`
- Classic adaptive methods: `adagrad_backprop.py`, `rmsprop_backprop.py`, `adagrad_norm_backprop.py`, `rmsprop_norm_backprop.py`
- Adam-family variants: `adam_backprop.py`, `adamw_backprop.py`, `radam_backprop.py`, `qhadam_backprop.py`, `yogi_backprop.py`, `ada_belief_backprop.py`, `lamb_backprop.py`
- Other adaptive/normalized optimizers: `adafactor_backprop.py`, `adan_backprop.py`, `adanorm_backprop.py`
- Curvature- or Hessian-aware methods: `adahessian_backprop.py`, `lion_backprop.py`, `scaled_signsgd_backprop.py`
- Lookahead / proximal hybrids: `lookahead_adam_backprop.py`, `lookahead_rmsprop_backprop.py`, `ftrl_proximal_backprop.py`
- Resilient backprop family: `rprop_backprop.py`, `irprop_plus_backprop.py`

To generate the corresponding .pt files, run `python scripts/build_seed_optimizers.py` (from any directory).

### Multi-Objective Fitness (Pareto Optimization)

A central innovation is the use of **Pareto-based multi-objective optimization** for evaluating and selecting candidate networks.
Each network (or "individual") in the population is evaluated on multiple objectives rather than a single metric.
One set of objectives reflect task-specific performance and another reflects computational cost.
Instead of combining these objectives into a single weighted fitness score, the algorithm employs **Pareto ranking** via non-dominated sorting: an individual is considered fitter if it is *Pareto-superior*-that is, better in at least one objective without being worse in any other-compared to others in the population ([53](#references)).

Using Pareto-based selection yields a diverse **Pareto front** of solutions, each representing a different balance of objectives (for example, one network might be extremely simple but moderately accurate, while another is more complex but achieves higher accuracy).
This approach has several advantages for evolving learning systems:

* **Robust, Generalizable Solutions:**
Multi-objective evolution tends to produce more robust models than optimizing a single metric.
The algorithm doesn't commit to one arbitrary trade-off; instead, it preserves a spectrum of high-performing solutions.
Researchers can then analyze this Pareto front for insights into how different architectures trade off performance vs. complexity ([53](#references)).
* **Favoring Minimal Architectures:**
By explicitly treating computational cost as an objective to minimize, the evolution **naturally favors minimal efficient networks** that align with the Minimum Description principle-the best solution is the simplest one that explains the data ([55](#references)).
The smallest networks that still perform well can be seen as **minimum description estimates (MDEs)** of the task.
These MDEs are not just efficient; they are also scientifically interpretable, as they highlight the core components necessary to implement a given function or behavior.
* **No Manual Tuning of Trade-offs:**
Pareto ranking removes the need to hand-tune weights between objectives (such as how much to penalize complexity).
Instead of a single "optimal" network according to a weighted sum, a set of Pareto-optimal networks is obtained that captures different compromises.
This is especially useful in research contexts, where one might prefer simpler models for interpretation unless complexity is absolutely required for performance ([53](#references)).

In summary, multi-objective evolutionary selection ensures that the project optimizes not only for how well a network learns, but also for how elegant or tractable its design is.
This keeps the search grounded, preventing bloated solutions and steering evolution toward general-purpose networks that are both **high-performing and low-complexity**.

### Canonicalized Metrics for Surrogate Guidance

The Pareto sorter stays weight-free, but the surrogate (Graph-VAE + predictor) must reason about heterogeneous metrics whose raw scales differ by orders of magnitude.
Two mechanisms keep the guided offspring search well-behaved:

- **Signed log-space distances:**
Each metric advertises a best value (typically 0).
Before computing the surrogate loss raw scores are converted to `sign(best_value) * log1p(|best_value|)`, compressing large ranges so accuracy, time, and memory all yield comparable gradients.
- **Per-metric guidance weights:**
Metrics also expose a guidance weight that scales their contribution in the surrogate/predictor losses and the latent optimization loop.
Pareto ranking remains unbiased; weights only affect how the surrogate prioritizes improvements when generating children.

### Handling Invalid Guided Offspring

The guided decoder sometimes samples latent points that produce unusable computation graphs (e.g., no edges or incompatible tensor shapes), particularly in the first few generations.
To prevent these invalid or non-operative graphs from biasing the surrogate or inflating Pareto scores, every genome passes explicit validity filters before it is evaluated.
Any sample that fails (decodes to an empty DAG, cannot be rebuilt, or produces an optimizer that leaves model parameters unchanged) is assigned a deterministic penalty vector: each fitness metric is set to ±10^6 depending on its objective direction.
These penalties propagate into the population’s fitness log.
Invalid graphs are omitted from normalizations for pareto fronts, etc.
To keep these failures from overwhelming the surrogate model:

* Invalid graph/metric pairs are stored separately from the valid ones with a fixed penalty.
* Only a small, generation-proportional fraction of the invalid graphs are mixed into each training epoch (capped at 20% of the valid graphs), so early generations focus on valid data while later ones still learn which latent regions to avoid

This subsampling keeps the decoder from collapsing onto invalid DAGs while still providing a clear gradient signal to steer it back toward feasible graphs.

Whenever a guided graph fails these validity filters you can optionally snapshot the offending graph under `debug_guided_offspring/`. Enable this by setting `[GuidedPopulation] guided_debug_dump_enabled = true` in `neat-config`; override the saved-sample budget via `guided_debug_dump_limit` (defaults to 5). Dumps capture the raw Torch tensors that drove each rebuild so you can replay them locally. Separately, the Mermaid `.mmd` visualizations stay controlled by `guided_invalid_viz_enabled`, `guided_invalid_viz_dir`, `guided_invalid_viz_limit`, and `guided_invalid_viz_rankdir` $\element {"LR","RL","TB","BT"}$ (the format is always Mermaid). Use `guided_invalid_viz_limit` to cap how many `.mmd` diagrams are rendered per generation, while `guided_debug_dump_limit` caps how many raw tensor snapshots are serialized overall—the former keeps human-readable diagrams manageable, the latter bounds binary replay artifacts.

Guided offspring previously routed every decoded graph through a heavy repair operator; that entire stage has been removed. Now, if the decoder violates pin quotas, emits empty graphs, or produces duplicate adjacencies, the sample is rejected immediately and logged with a penalty. This keeps guided generation transparent—what you see in the debug dumps or Mermaid visualizations is exactly what the decoder produced—and shaves minutes off each generation because we no longer rebuild block registries or run validator probes twice per child.

The lifecycle table still records per-child latents, node/edge counts, and validator classifications so you can triage invalid bursts, but there is no longer a pre/post repair comparison or salvage accounting.

For deeper diagnostics, the analyzer records each sample’s latent vector and WL-subtree fingerprints:

- Pass `--latent-components k` (with an optional `--latent-csv path/to/coords.csv`) to compute a PCA projection of the buffered latents so you can spot whether the “almost inactive” offspring cluster in a specific region of the latent manifold.
- Structural drift is summarized through WL entropy/unique-color counts (`--wl-iterations` controls the histogram depth) so you can see if invalid children share a narrow motif family.

### Stabilizing Graph Decoding

The teacher-forced attribute pass is there because the attr-name GRU kept collapsing to immediate `<EOS>` tokens once the latent ARD mask pruned dimensions: nodes were still emitted, but their hyperparameter dictionaries were empty so the replay buffer could not rebuild optimizers.
Attribute values are only reconstructed after the GRU first names a field, so without positive supervision the sampler never leaves `<EOS>` and the reconstruction loss silently goes to zero.
Teacher forcing injects real attribute-name sequences so the decoder keeps emitting optimizer knobs while also keeping the node stop head synchronized with the enforced `min_pin_nodes`/required-IO quotas:

- The shared attribute vocabulary assigns explicit `<SOS>`/`<EOS>` tokens and exposes helpers that serialize each node’s dynamic attributes into deterministic name sequences.
  These targets supervise the attr-name GRU whenever ground-truth graphs exist.
- The graph decoder optionally consumes those targets, drives the GRU with embedded ground-truth tokens, and accumulates a per-step cross-entropy loss.
- The trainer groups batched node attributes, builds the token targets, passes them through the guide model, and blends the decoder’s cross-entropy into the feature reconstruction term.
- During that same pass the node-loop stop head is clamped to the larger of the teacher-provided node count and the enforced `min_pin_nodes`/IO quota, ensuring the decoder still synthesizes enough input/output pins even when the replay sample omitted them (mirrors `test_graph_decoder_teacher_forcing_extends_minimum_nodes`).

### Module Freeze Scheduling

The online trainer can rotate which submodules receive gradients each epoch to keep the decoder from collapsing while the surrogate heads learn.
Configure this with the `[GuidedPopulation]` keys `trainer_freeze_cycle` and `trainer_freeze_verbose` inside `neat-config`:

- `trainer_freeze_cycle` accepts a comma-separated list of phases.
Each phase is a `+`-delimited set of module aliases drawn from `{encoder, decoder, fitness}` (`all`/`*` expand to every available module).
Example: `trainer_freeze_cycle = decoder,encoder+fitness,all` spends one epoch on decoder-only updates, the next on encoder+fitness, and the third on a full joint update before repeating.
- `trainer_freeze_verbose = true` prints the active phase whenever it changes so you can correlate empty-graph spikes with a specific training slice.
These phases are also logged to MLflow via the `trainer_module_active_*` metrics and the `active_modules=...` suffix in trainer log lines.
- `trainer_attr_type_mismatch_skips` tracks how many nodes in that epoch skipped teacher-forced attribute/name/value supervision because the decoder predicted the wrong node type compared to the teacher graph’s `node_types`. When this value spikes, the attr-name RNN is being asked to learn for nodes whose op kind is already incorrect, so the trainer withholds the loss to avoid corrupting the schema-specific vocab; lowering it indicates the decoder is matching operator kinds before emitting attributes.

Leaving the cycle unset defaults to a balanced round-robin across whatever modules exist in the current guide.
The teacher-forcing refresh temporarily unfreezes all heads so the auxiliary rehearsal can update the entire stack regardless of the main-cycle state.

### Latent Decoder Relaxation

During guided offspring generation the latent optimizer now runs an extra "relaxed" decode after every gradient step. Instead of sampling discrete nodes/edges, this pass tracks the decoder's stop and edge logits directly, which keeps the computation graph differentiable. The relaxed decode penalizes latents whose expected node count falls below the enforced pin quota, whose continue probabilities collapse before hitting the output slots, or whose expected edge mass is near zero. This injects structural feedback early, so the ICNN fitness head is no longer the only source of gradients.

Fine-tune the behavior via the `[GuidedPopulation]` config keys:

- `guided_decoder_relax_weight` (default `0.3`): scales the penalty; set to `0` to disable.
- `guided_decoder_relax_steps` / `guided_decoder_relax_edge_depth`: cap how many GRU iterations the relaxed decode performs for nodes and edges.
- `guided_decoder_relax_min_continue`: target minimum continue probability for the first `min_pin_nodes` iterations.
- `guided_decoder_relax_edge_target` (defaults to the enforced pin budget) and `guided_decoder_relax_edge_weight` (default `2.0`): require a minimum expected edge mass and control how hard that constraint pushes.

The resulting statistics (expected nodes, edges, shortfall, etc.) are logged in the guided-offspring diagnostics so you can see whether latent updates are fighting decoder constraints or the surrogate fitness loss.

### Generative Cross-Species Crossover (Graph-VAE)

Another key innovation is a Variational Autoencoder (VAE) that enables unrestricted structural recombination of neural network architectures.
Traditional neuroevolution methods like NEAT use crossover within the same "species" of networks and rely on aligning genes (nodes and connections) based on historical markers to recombine two parents.
Those methods struggle to recombine vastly different topologies because the correspondence between parts of two very different networks is ambiguous.
The approach addresses this by **learning a continuous encoding of network graphs**, allowing any two networks-even of entirely different designs-to **mate** in a meaningful way ([54](#references)).

The implemented module (called *SelfCompressingFitnessRegularizedDAGVAE*, in [`search_space_compression.py`](search_space_compression.py)) acts as a **generative recombination mechanism** or a "cross-species mating system" for networks:

* **Graph Encoding and Decoding:**
The VAE is trained to take arbitrary computation graphs and encode them into a continuous latent vector space. It can then decode a latent vector back into a network graph.
This provides a common representation for all networks, regardless of their topology ([54](#references)).
* **Fitness-Regularized Compression:**
The VAE's training is not just a standard graph autoencoding.
It is **regularized with fitness prediction**: part of the VAE's objective is to predict the network's performance and complexity from the latent encoding.
This means the VAE is encouraged to organize the latent space such that important features (those that correlate with high fitness) are captured in the representation.
Dimensions of the latent vector that do not contribute to explaining variation in performance tend to be pruned out automatically (using techniques like Automatic Relevance Determination).
The result is a compressed, fitness-informed search space: a smooth landscape where distances reflect meaningful differences in network capability.
* **Convex ICNN Guidance:**
To keep latent descent smooth without losing the heteroscedastic fitness predictor, the guide model’s fitness head itself is an Input Convex Neural Network (ICNN) inspired by the convexity-regularized latent space optimization (CR-LSO) paper ([56](#references)).
The ICNN enforces non-negative skip weights so the latent-to-fitness surface stays convex, letting guided offspring generation follow a single, well-behaved gradient from the fitness predictor.
This reduces empty or duplicate decodes caused by jagged surrogate landscapes and eliminates the need for a parallel MLP head.
The ICNN predictor is jointly trained alongside the other signals (reconstruction from decoder, KL divergence, and learned L2 log-variance).
* **Cross-Species Mating via Latent Interpolation:**
Once networks are encoded in this latent space, **any two networks** can be recombined by interpolating or randomly mixing their latent vectors and then decoding the result.
In other words, the VAE enables **cross-species crossover**-two parent networks from entirely different niches or architectures can produce an offspring network.
This generative crossover bypasses the historical gene-matching problem that NEAT faced without needing to explicitly align nodes or connections between parents.
* **Sharing Innovations Across Lineages:** This mechanism effectively breaks down barriers between separate evolutionary lineages.
Useful innovations that arise in one species can be transferred to very different architectures. Because a portion of each generation's offspring are generated via latent-space recombination, **new architectures can emerge that combine traits from wildly different ancestors**. This helps inject novel structural patterns that pure mutation or traditional crossover (limited to similar parents) might never produce.
* **Expanded Exploration with Guided Search:** The VAE-driven crossover significantly **expands the exploration** of the search space while still being guided towards promising regions (due to the fitness-informed latent space).
It serves as a kind of **surrogate model** that directs evolution: by sampling in latent space, it effectively samples networks that are expected to be high-performing or at least valid.
This compresses the combinatorially vast search space of all possible networks into a more tractable form.
The net effect is **increased diversity** of candidate solutions and the ability to discover innovative network motifs that conventional genetic operators might miss ([54](#references)).
* **Weisfeiler–Lehman Structural Alignment (NASGEM-inspired):** During VAE training, the Weisfeiler–Lehman subtree histograms for each graph in a minibatch are computed and discrepancies between those topology-aware distances and the Euclidean distances among latent codes are penalized.
This WL alignment loss—controlled by `wl_kernel_loss_weight` and `wl_kernel_iterations`—keeps structurally similar optimizers close in latent space while pushing apart graphs with distinct WL fingerprints, mirroring NASGEM’s topology-aware encoder regularization [58].

Importantly, the evolutionary algorithm **combines** this Graph-VAE crossover with more traditional NEAT-style mating within species.
In practice, this means there are two crossover pathways: (1) standard crossover between similar individuals (preserving fine-tuned structures within a species), and (2) occasional **graph-VAE generated offspring** that mix across species.
This balance ensures both **exploitation and exploration**: the population can refine known good solutions while still injecting radically new variations.

### Other explanations to incorporate (!!TODO)

Immediately after the seed generation is evaluated, the self-compressing autoencoder (SCAE) undergoes a dedicated 100-epoch warm-up.

Linear ramp up of percentage of population created via guided mechanism to provide SCAE with more training examples before relying so heavily on it (mitigation of mode collapse).

Adaptive metric scaling for the fitness predictor uses a learned log-variance per metric inside the [`FitnessPredictor`](search_space_compression.py).
Each metric’s squared canonical error is modulated by `exp(-s_i)` and regularized by `s_i`, where `s_i` is the head’s log variance parameter (initialized at 0).
This keeps gradients for wildly different metrics (e.g., memory cost vs. AU task reward) much closer to the same numeric range without relying on per-generation normalization and still allows `metric_guidance_weights` to express explicit preferences.

*Learnable latent tether.* Guided decoding now keeps each latent within the encoder’s posterior by penalizing `||z_g - z_g^0||_2` with a softplus-parameterized weight that is optimized alongside the latents (and softly regularized toward a prior).
This lets “trust region” radii expand for confident tasks and tighten whenever the decoder starts collapsing to empty graphs.

*Teacher-forcing reconstruction refresh.* After every generation, the self-compressing autoencoder now runs an additional joint teacher-forcing pass on the valid graph replay buffer, temporarily unfreezing every module so the decoder, encoder, and surrogate heads stay synchronized.
This stage replays ground-truth node/attribute sequences for a few extra epochs (`teacher_force_epochs`, default 5) with an amplified cross-entropy weight (`teacher_force_weight`, default 2.0) so the decoder keeps producing non-empty graphs even as the latent mask prunes dimensions.
The refresh automatically ramps up to more epochs/weight when the previous generation reported many `empty_graph` failures and also mixes in “near-miss” decoder outputs (graphs that decoded with edges but failed later slot/optimizer checks) plus an explicit penalty whenever a decode terminates before creating edges.
That combination keeps the decoder anchored to the latent manifold that actually yields usable optimizers.
*Partial latent KL.* The `[GuidedPopulation]` block inside `neat-config` accepts `kl_partial_slice_ratio` (or an explicit `kl_partial_slice_dims`) plus `kl_partial_slice_start`, letting you clamp the KL divergence term to a contiguous slice of the latent bottleneck.
Set `kl_partial_slice_dims = -1` (the default) to rely on the ratio, or pin it to any non-negative integer to override the ratio entirely—`0` disables the KL term outright.
The remaining coordinates float freely until ARD pruning catches up, which helps keep a subset of latents well-structured without forcing every dimension to collapse—useful when the decoder was drifting toward empty graphs under full-latent KL pressure.

## Update-Rule Search (added 25 December 2026)
### Why it exists
On commit `15d6546`, `python scripts/diagnose_offspring_validity.py --mutations-per-seed 20` reports that all 26 seed optimizers update parameters as loaded, that 0 of 26 still do after a crossover with themselves and no mutation and that 0 of 520 do after one `mutate()`.
The cause is in `graph_builder.rebuild_and_script`: a genome without `serialized_module` or `graph_ir` is rebuilt as `DynamicOptimizerModule`, which adds slot values along edges and ignores each node's operation, and `OptimizerGenome.mutate()` clears `serialized_module`.
So no child of the TorchScript search, bred by NEAT or decoded by the graph VAE, could compute a gradient step, and a 6-generation `main.py --test` run produced 0 valid guided offspring of 88.
Connection genes hold only (source, target), so the argument order of a TorchScript node cannot be recovered from a genome; repairing the rebuild needs a change of representation.

### What it is
`update_rule_graph.py` defines a search space in which every acyclic graph executes.
A genome is a per-parameter update rule: a node computes `activation(bias + response * aggregation(weight_i * input_i))` on tensors, aggregations are commutative (sum, product, max, min) and the outer loop (autograd, the loop over parameters, three state slots) is fixed.
This is the kind of space searched by Bello et al. (2017, "Neural Optimizer Search with Reinforcement Learning", arXiv:1709.07417) and Chen et al. (2023, "Symbolic Discovery of Optimization Algorithms", arXiv:2302.06675); it gives up the evolution of control flow that the sections above describe.
Ten seed rules (SGD, sign-SGD, momentum, Nesterov, Adagrad, RMSProp, Adam, AdamW, AdaBelief, Lion) are built in the same format; `tests/test_update_rule_graph.py` checks seven of them against `torch.optim` step for step.

`evolve_update_rules.py` tunes each seed's learning rate on the meta-training tasks, evolves with NEAT under Pareto ranking of final validation loss, training-loss area and rule complexity, then compares the evolved rule with every tuned seed on tasks it never saw (paired Wilcoxon signed-rank test):

```
python evolve_update_rules.py --generations 40 --random-seed 0 --output-dir artifacts/update_rules/area_seed0
```

`--selection-objective` (`final_validation`, the default, `training_area` or `validation_area`) sets what the learning-rate tuning, the Pareto tie-break and the choice of the returned rule minimize.
Since commit `8f18dad` a run also searches with the same budget in two control arms (random search over each seed's own hyperparameters and an evolution that changes constants only), chooses the rule of every method on separate selection problems and scores on four problem families; `python evolve_update_rules.py --help` describes the protocol.

### Results on the first benchmark (commit 57d8c65)
These runs used the code of commit `57d8c65` (25 December 2026): 3 random seeds, 40 generations, 60 genomes, 8 meta-training and 40 held-out `RegressionTask` problems, seeds tuned in their learning rate only and no control arms.
The current code uses other problems and baselines (see [What it is](#what-it-is)); its results are not in this README yet.

Geometric mean over the 40 held-out problems of (mean training loss / initial training loss), lower is faster, and of (final validation loss / initial validation loss):

| run | horizon | evolved: training area | best tuned seed: training area | evolved: validation | best tuned seed: validation |
|---|---|---|---|---|---|
| 0 | 30 steps | 0.595 | 0.651 (AdaBelief) | 0.895 | 0.697 (Nesterov) |
| 0 | 150 steps | 0.233 | 0.326 (AdaBelief) | 1.302 | 0.720 (SGD) |
| 1 | 30 steps | 0.715 | 0.695 (AdaBelief) | 0.749 | 0.743 (Nesterov) |
| 1 | 150 steps | 0.602 | 0.356 (AdaBelief) | 0.848 | 0.756 (SGD) |
| 2 | 30 steps | 0.579 | 0.604 (AdaBelief) | 0.743 | 0.627 (Nesterov) |
| 2 | 150 steps | 0.253 | 0.332 (AdaBelief) | 1.117 | 0.641 (SGD) |

- In runs 0 and 2 the evolved rule lowers training loss faster than every tuned seed on held-out problems (faster than AdaBelief, the fastest seed, on 32 of 40 and 30 of 40 problems at 30 steps and on 40 of 40 and 39 of 40 at 150 steps, two-sided p <= 0.0011; against every other seed p <= 0.039). In run 1 it does not (faster than AdaBelief on 16 of 40, p = 0.044 against it).
- The same rules generalize worse. In runs 0 and 2 the evolved rule has higher validation loss than SGD on 38 of 40 and 35 of 40 problems at 30 steps, and at 150 steps its validation loss is above the initial value (ratios 1.302 and 1.117). Tuned Adam, AdamW and AdaBelief show the same pattern at 150 steps.
- So the search optimizes what it is asked to, and on this benchmark that is fitting noise faster. With `--selection-objective final_validation` a 3-generation run (6 held-out problems) returned plain SGD with a retuned step size and no significant difference from the tuned seeds. `RegressionTask` with the current models does not separate optimizers by generalization, so a claim that evolution finds a better optimizer needs other tasks.
- Limits: three runs; seeds are tuned over one learning-rate factor at 30 steps and are not retuned for 150; 10 seeds, 2 objectives and 2 horizons are compared without multiplicity correction.

### Graph VAE on update-rule graphs
`update_rule_vae_bridge.py` converts a genome to the VAE's graph format and back. The VAE has no edge attributes, so each connection becomes a node that carries the weight's sign and log10 magnitude; the round trip is exact for all ten seeds and preserves the updates of mutated rules (tested).
`scripts/evaluate_latent_guidance.py` trains `SelfCompressingFitnessRegularizedDAGVAE` on scored rules and measures prediction, reconstruction and proposals against mutation.
The table was measured at commit `57d8c65`, on the first benchmark; the decoder, the graph format and the script have changed since, and the table does not describe the current code:

| measurement | 240 training rules, 30 epochs | 10 training rules, 200 epochs |
|---|---|---|
| Spearman correlation of the latent fitness head with training-loss area, held-out rules | 0.31 (n = 60); ridge regression on six graph counts: 0.34 | not meaningful (n = 2) |
| training rules decoded from their own latent mean with the same structure | 0 of 100 | 0 of 10 |
| repairs needed per decoded graph (mean) | 19.4 | 15.4 |
| valid optimizers among decoded proposals (perturbed parents, descent on predicted area, prior samples) | 0 of 300 | 0 of 60 |
| valid optimizers among one-mutation children of the same parents | 72 of 100 (45 new structures) | 11 of 20 |
| seconds: training the VAE / scoring every rule | 2042 / 136 | 606 / 5 |

At these settings the VAE adds nothing to the search: its fitness head ranks held-out rules no better than a six-feature ridge regression, the decoder does not reproduce a rule it was trained on even when it has only ten to memorize and no decoded proposal was a valid optimizer.
Not established: whether the failure lies in training (teacher-forced losses that do not transfer to free-running decoding), in decoding at inference or in settings of this script (one latent size, one KL weight, at most 200 epochs). The memorization case is the one to debug first, because a decoder that cannot return ten memorized graphs cannot guide a search.

## Experiment Tracking and CLI options
Run `main.py` directly to evolve optimizers. The script now exposes switches for MLflow tracking and general configuration, so you can keep experiments reproducible:

```
python3 main.py \
  --config-file neat-config \
  --num-generations 250 \
  --enable-mlflow \
  --mlflow-experiment learning-to-learn \
  --mlflow-run-name warmup_run \
  --mlflow-tag stage=warmup --mlflow-tag dataset=cifar10
```

Key flags:

- `--config-file`: choose an alternate NEAT config.
- `--num-generations`: change the evolutionary horizon (default 1000).
- `--enable-mlflow`: turn on MLflow streaming. Pair it with `--mlflow-tracking-uri`, `--mlflow-experiment`, `--mlflow-run-name`, `--mlflow-tag KEY=VALUE`, and `--mlflow-nested` to match your tracking server layout.

When MLflow is enabled, the run logs population best/mean/worst fitnesses, species counts, genome complexity per generation, final winner metrics, the NEAT config artifact, and a JSON summary of invalid guided-offspring reasons. It now also captures:

- OnlineTrainer epoch summaries (adjacency/attribute reconstruction, KL terms, fitness loss, and totals) so the `Epoch … Loss terms per batch` lines end up in the MLflow run as metrics + `logs/progress.log` text.
- Per-metric fitness predictor losses (`trainer_metric_<metric_name>` metrics plus the CSV/HTML artifacts) so you can see which task objectives dominate each epoch.
- Guided offspring production stats (`guided_children_*` metrics for requested/created totals and invalid counts per reason) logged once per generation alongside your trainer curves.
- Attribute supervision health via `trainer_attr_type_mismatch_skips`: this MLflow metric (and the column in `trainer_losses.csv`) counts nodes whose teacher-forced attr loss was skipped because their predicted node type didn’t match the teacher graph. Sustained high values mean the decoder is generating the wrong operator kinds, so attribute CE/value losses are being withheld; once the count drops to near-zero, you know attr supervision is reaching almost every node again.
- Genetic-distance statistics, compatibility-threshold changes, and a per-generation species table (same columns as the NEAT stdout reporter) under `species/generation_*.json`.

This mirrors what shows up in stdout while giving you a permanent experiment record.

## Visualizing Final Population Snapshots
Once `main.py` finishes, it saves a serialized population snapshot under `artifacts/final_population/`.
You can turn those `.pt` files into Mermaid diagrams via `scripts/visualize_final_population.py`:

```
python3 scripts/visualize_final_population.py \
  --snapshot artifacts/final_population/population_gen00050_20260128-020455.pt \
  --top-k 12
```

Key behaviors:

- If `--snapshot` is omitted, the script grabs the newest `.pt` file under `--snapshot-dir` (default `artifacts/final_population`).
- For each selected genome it writes one or two `.mmd` files (decoded + repaired variants when available) that preview cleanly in VS Code, GitHub, or [Mermaid Live](https://mermaid.live).
- `--genome-id` (repeatable) filters by exact ids, `--include-invalid` keeps individuals flagged as invalid, and `--rankdir` flips between left-to-right and top-to-bottom layouts.
- A JSON manifest (default `summary.json`) is emitted alongside the figures so you can correlate filenames back to genome/fitness metadata.

## Other Papers that Might be Useful
- [On the Relationship Between Variational Inference and Auto-Associative Memory](https://arxiv.org/pdf/2210.08013.pdf)
  - "In order to improve the memory capacity, modern Hopfield networks [22, 21, 8] propose several variants of the energy function using polynomial or exponential interactions.
  Extending these models to the continuous case, [30] proposed the Modern Continuous Hopfield Network (MCHN) with update rules implementing self attention, that they relate to the transformer model [36].
  In [26], the authors introduce a general Hopfield network framework where the update rules are built using three components: a similarity function, a separation function, and a projection function."
  - "It has been shown that overparameterized auto-encoders also implement AM [28, 33].
  These methods embed the stored patterns as attractors through training, and retrieval is performed by iterating over the auto-encoding loop."
- [Multifactorial Evolutionary Algorithm with Online Transfer Parameter Estimation: MFEA-II](https://www.researchgate.net/profile/Abhishek-Gupta-17/publication/331729696_Multifactorial_Evolutionary_Algorithm_With_Online_Transfer_Parameter_Estimation_MFEA-II/links/5c98495892851cf0ae95ec75/Multifactorial-Evolutionary-Algorithm-With-Online-Transfer-Parameter-Estimation-MFEA-II.pdf)
- [STCA: Spatio-Temporal Credit Assignment with Delayed Feedback in Deep Spiking Neural Networks](https://www.ijcai.org/proceedings/2019/0189.pdf)
- [Sparse Distributed Memory using N-of-M Codes](https://doi.org/10.1016/j.neunet.2004.07.003)
- [A discrete time neural network model with spiking neurons: II: Dynamics with noise](https://arxiv.org/abs/1709.06206)
- [The Information Bottleneck Problem and Its Applications in Machine Learning](https://arxiv.org/pdf/2004.14941.pdf)
  - “The information bottleneck (IB) theory recently emerged as a bold information-theoretic paradigm for analyzing DL systems.
  Adopting mutual information as the figure of merit, it suggests that the best representation T should be maximally informative about Y while minimizing the mutual information with X.” (a.k.a. compression)
- [Neurons detect cognitive boundaries to structure episodic memories in humans](https://authors.library.caltech.edu/107546/4/41593_2022_1020_MOESM1_ESM.pdf)
- [Why think step-by-step? Reasoning emerges from the locality of experience](https://arxiv.org/pdf/2304.03843.pdf)
- [Accurate online training of dynamical spiking neural networks through Forward Propagation Through Time](https://arxiv.org/abs/2112.11231#:~:text=Here%2C%20we%20show%20how%20a,regularized%20risk%20on%20the%20loss.)
- [Dynamics-Aware Unsupervised Discovery of Skills](https://arxiv.org/abs/1907.01657)
- [Frahmentation Instability in Aggregating Systems](https://www.sciencedirect.com/science/article/abs/pii/S0378437122000930)
- [Rethinking the performance comparison between SNNs and ANNs](https://www.sciencedirect.com/science/article/abs/pii/S0893608019302667)
- [A survey on computationally efficient neural architecture search](https://www.sciencedirect.com/science/article/pii/S2949855422000028)
- [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)
- [Interpreting neural computations by examining intrinsic and embedding dimensionality of neural activity
](https://arxiv.org/abs/2107.04084)
  - "Task-relevant computations usually depend on structured neural activity whose dimensionality is lower than that of the state space"
  - "we refer to the number of Euclidean dimensions that are required to capture a given fraction of the structured activity as the embedding dimensionality of the data"
  - "While the embedding dimensionality carries information about structure, because of an assumption of linearity, it does not in general correspond to the number of independent variables needed to describe the data ... we call the number of independent variables the intrinsic dimension, and we refer to each independent variable describing the neural activity as a latent variable."
  - talks about instances that have been shown to have higher embedding than intrinsic dimensionality
  - "we focus on the key question of how latent variables and their embedding might relate to task variables and the underlying computations."
  - "the intrinsic dimensionality of neural activity is largely determined by three sources of information: (1) incoming stimuli, (2) ongoing movements, and (3) the multitude of latent variables that characterize prior experiences and future expectations."
  - "In early sensory areas, the intrinsic dimensionality is expected to be strongly associated with incoming stimuli."
  - "signals in the primary motor cortex seem to carry information about the upcoming movement without regard to higher order latent variables ... the intrinsic dimensionality in the late stages of the motor system seem to be strongly tied to ongoing movements"
  - "Although the general principles that govern embedding dimensionality are not known, several computationally inspired hypotheses have been proposed.
  One dominant hypothesis is that the information in any given brain area is extracted by other areas and peripheral systems through a linear readout.
  A linear readout scheme is a weighted average of the activity across neurons and has an intuitive geometric interpretation: it is a projection of the neural activity in the full Euclidean state space along a specific direction.
  One common strategy to evaluate this hypothesis is to quantify the degree to which a linear decoder can extract desired information from population activity in a brain area."
  - "An extension of this hypothesis is that embedding across a population of neurons is organized such that different linear decoders can extract information about different task-relevant variables without interference.
  For example, movement and movement preparation signals in monkeys’ motor cortex reside in orthogonal subspaces [53].
  This organization could ensure that preparation does not trigger movement [54,55], and may help protect previous motor memories [56]. Similar principles might govern interactions across cortical areas, by confining to orthogonal subspaces information that is private to an area and information that is communicated [57,58] ... We note however, that despite strong enthusiasm, direct evidence that the brain processes and/or communicates information through orthogonal linear decoders is wanting."
  - "In general, high-dimensional embeddings with more degrees of freedom can facilitate extraction of task-relevant variables without interference (Rigotti et al. 2013; Cayco-Gajic et al. 2017; Cayco-Gajic and Silver 2019; Litwin-Kumar et al. 2017; Lanore et al. 2021).
  However, embedding information in arbitrarily high dimensional subspaces can have adverse effects for generalization [64].
  To improve generalization, embeddings have to be appropriately constrained to capture the structural relationships and inherent invariances in the environment [10,38,65].
  A theory for the ensuing trade-offs has been recently developed for the case where the activity is organized in multiple disjoint manifolds corresponding to different categories [66] and applied to interpret representations in the visual system [67] and in deep networks [68].
  It is also possible to organize information embedding such that certain linear projection reflect information in more abstract form and therefore enable generalization, while others enable finer discrimination [15]."
  - "The utility of linear decodability however, becomes less clear for intermediate stages of information processing in higher brain areas that carry information about latent variables that support flexible mental computations.
  While an experimenter may apply linear decoders to find information about a hypothesized latent variable in a certain brain area, there is no a priori reason to assume that the brain relies on such decoders."
  - "For instance, ring-like manifolds, on which activity is represented by a single angular latent variable, can emerge from only weak structure in the connectivity"
- [Model-agnostic Measure of Generalization Difficulty](https://arxiv.org/abs/2305.01034)
- [Adaptive Inference through Early-Exit Networks: Design, Challenges and Directions](https://arxiv.org/abs/2106.05022)
  - very interesting paper about progressive inference using an exit policy based on context
  - probably use the "vanilla backbone networks, enhanced with early exits along their depth" approach because modularity would be useful for the gene representations
    - "when disentangling the backbone network’s design from the early exits, one can have the flexibility of lazily selecting the architecture of the latter ones"
  - "existence of residual connections spanning across early exits can help generalisability of the network"
  - "maintaining multiple feature size representations, can prove detrimental in terms of model footprint"
  - even though using a non-uniform architecture for the early exits increases the search space, it also allows for tradeoffs between "The number (and type) of exit-specific layers accuracy vs. their overhead"
  - "too many early classifiers can negatively impact convergence when training end-to-end"
  - equidistant vs variable distance "decision depends on the use-case, the exit rate and the accuracy of each early exit"
  - "inter-exit distance is not actual 'depth', but can be quantified by means of FLOPs or parameters in the network"
  - train network and early exits together
    - "joint loss function is shaped which sums intermediate and the last output losses (𝐿(𝑖)) in a 𝑡𝑎𝑠𝑘 weighted manner (Eq. 1) and then backpropagates the signals to the respective parts of the network"
    - "accuracy of this approach can be higher both for the intermediate (𝑦𝑖<𝑁) and the last exit (𝑦𝑁)" but "not guaranteed due to cross-talk between exits"
    - "interplay of multiple backpropagation signals and the relative weighting (𝑤𝑖) of the loss components" finnicky w.r.t. "enabl[ing] the extraction of reusable features across exits"
  - train separately
    - first train backbone then freeze it, place and train the exit policies
    - "means that each exit is only fine-tuning its own layers and does not affect the convergence of the rest of the network"
    - no "cross talk between classifiers nor need to hand-tune the loss function", which allows "more exit variants [to] be placed at arbitrary positions in the network and be trained in parallel, offering scalability in training while leaving the selection of exit heads for deployment time"
    - "more restrictive in terms of degrees of freedom on the overall model changes, and thus can yield lower accuracy than an optimised jointly trained variant."
  - can use knowledge distillation setup where "the student 𝑖 is typically an early exit and the teacher 𝑗 can be a subsequent or the last exit"
    - hyperparameters:
      - distillation temperature (𝑇) "controls how 'peaky' the teacher softmax (soft labels) should be"
      - alpha (𝛼) "balances the learning objective between ground truth (𝑦) and soft labels (𝑦𝑗)"
  - to deal with non-IID and inference-context-specific variation, can customize early exits "while retaining the performance of the last exit in the source global domain"
    - can still be used in conjunction with knowledge distillation
  - 3 main deployment methods: up to specific exit, full adaptive inference (each sample exits early depending on difficulty), budgeted adaptive inference ("maximise the throughput of correct predictions" given i.e. a total latency budget)
  - rule-based exiting "need[s] to manually define an arbitrary threshold"
  - learned early exiting can be modeled with or without independence from previous states of exit decisions
- [Network of Evolvable Neural Units: Evolving to Learn at a Synaptic Level](https://arxiv.org/abs/1912.07589)
  - uses 4-gate recurrent nodes (reset, update, cell, output)
  - each node uses same shared gate parameters
  - each gate is a single layer feedforward network with nonlinear activation that has the same number of outputs as there are memory states
  - this reduces the required chromosomes to two
- [Leveraging dendritic properties to advance machine learning and neuro-inspired computing](https://arxiv.org/abs/2306.08007)
- [Dendrites and Efficiency: Optimizing Performance and Resource Utilization](https://arxiv.org/abs/2306.07101)
- [Faith and Fate: Limits of Transformers on Compositionality](https://arxiv.org/pdf/2305.18654.pdf)
- [Building transformers from neurons and astrocytes](https://www.pnas.org/doi/epdf/10.1073/pnas.2219150120)

---

## Abbreviations
- CR-LSO: Convexity Regularized Latent Space Optimization
- ICNN: Input Convex Neural Network

## References
1. [An Empirical Review of Automated Machine Learning](https://www.mdpi.com/2073-431X/10/1/11#sec3-computers-10-00011)
2. [AutoML: A survey of the state-of-the-art](https://arxiv.org/pdf/1908.00709.pdf?arxiv.org)
3. [Automated machine learning: Review of the state-of-the-art and opportunities for healthcare](https://www.sciencedirect.com/science/article/pii/S0933365719310437)
4. [A Systematic Literature Review of the Successors of “NeuroEvolution of Augmenting Topologies”](https://direct.mit.edu/evco/article/29/1/1/97341/A-Systematic-Literature-Review-of-the-Successors)
5. [Neural Architecture Search without Training](https://arxiv.org/abs/2006.04647)
6. [Spiking Neural Networks and online learning: An overview and perspectives](https://arxiv.org/pdf/1908.08019.pdf)
7. [Supervised learning in spiking neural networks: A review of algorithms and evaluations](https://www.researchgate.net/profile/Xiangwen-Wang-3/publication/339481763_Supervised_learning_in_spiking_neural_networks_A_review_of_algorithms_and_evaluations/links/5e70ea344585150a0d167d97/Supervised-learning-in-spiking-neural-networks-A-review-of-algorithms-and-evaluations.pdf)
8. [A review of learning in biologically plausible spiking neural networks](https://orca.cardiff.ac.uk/id/eprint/126388/1/Aboozar%20Manuscript.pdf)
9. [Training Spiking Neural Networks Using Lessons From Deep Learning](https://arxiv.org/abs/2109.12894)
10. [Deep Residual Learning in Spiking Neural Networks](https://proceedings.neurips.cc/paper/2021/file/afe434653a898da20044041262b3ac74-Paper.pdf)
11. [Event-based backpropagation can compute exact gradients for spiking neural networks](https://arxiv.org/pdf/2009.08378.pdf)
12. [Symmetric spike timing-dependent plasticity at CA3–CA3 synapses optimizes storage and recall in autoassociative networks](https://www.nature.com/articles/ncomms11552)
13. [Attention Spiking Neural Networks](https://arxiv.org/abs/2209.13929)
14. [Foundations and Modeling of Dynamic Networks Using Dynamic Graph Neural Networks: A Survey](https://ieeexplore.ieee.org/abstract/document/9439502)
15. [The synchronized dynamics of time-varying networks](https://arxiv.org/pdf/2109.07618.pdf)
16. [Multimodality in Meta-Learning: A Comprehensive Survey](https://arxiv.org/pdf/2109.13576)
17. [Meta-Learning in Neural Networks: A Survey](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=9428530)
18. [Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks](https://arxiv.org/abs/1703.03400)
19. [Perceiver: General Perception with Iterative Attention](https://arxiv.org/abs/2103.03206)
20. [A Generalist Agent](https://openreview.net/pdf?id=1ikK0kHjvj)
21. [PaLM-E: An Embodied Multimodal Language Model](https://arxiv.org/abs/2303.03378)
22. [Attention is all you need](https://arxiv.org/abs/1706.03762)
23. [Investigating the Limitations of Transformers with Simple Arithmetic Tasks](https://arxiv.org/abs/2102.13019)
24. [Transformers In Vision: A Survey](https://arxiv.org/pdf/2101.01169.pdf)
25. [Coinductive guide to inductive transformer heads](https://www.arxiv-vanity.com/papers/2302.01834/)
26. [Addressing Some Limitations Of Transformers With Feedback Memory](https://arxiv.org/abs/2002.09402)
27. [Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?](https://arxiv.org/abs/2202.12837)
28. [Why Can GPT Learn In-Context? Language Models Secretly Perform Gradient Descent as Meta-Optimizers](https://arxiv.org/pdf/2212.10559.pdf)
29. [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
30. [Emergence of Scale-free Graphs in Dynamical Spiking Neural Networks](https://filip.piekniewski.info/stuff/papers/poster2007.pdf)
31. [Learning place cells, grid cells and invariances with excitatory and inhibitory plasticity](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5927772/)
32. [On the approximation by single hidden layer feedforward neural networks with fixed weights](https://arxiv.org/pdf/1708.06219.pdf)
33. [Compressive Transformers For Long-Range Sequence Modelling](https://arxiv.org/pdf/1911.05507.pdf)
34. [Compressed Learning: A Deep Neural Network Approach](https://arxiv.org/pdf/1610.09615.pdf)
35. [Rethinking Lossy Compression: The Rate-Distortion-Perception Tradeoff](https://proceedings.mlr.press/v97/blau19a/blau19a.pdf)
36. [Lecture from Stanford by Jack Rae - Compression for AGI](https://www.youtube.com/live/dO4TPJkeaaU?feature=share)
37. [How learning unfolds in the brain: toward an optimization view](https://www.sciencedirect.com/science/article/pii/S0896627321006772)
38. [Orbitofrontal Cortex as a Cognitive Map of Task Space](https://www.sciencedirect.com/science/article/pii/S0896627313010398)
39. [Population coding in the cerebellum: a machine learning perspective](https://pubmed.ncbi.nlm.nih.gov/33112717/)
40. [A bio-inspired bistable recurrent cell allows for long-lasting memory](https://arxiv.org/abs/2006.05252)
41. [Scale-Invariant Memory Representations Emerge from Moiré Interference between Grid Fields That Produce Theta Oscillations: A Computational Model](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6672484/)
42. [Scale-Invariance and Self-Similar 'Wavelet' Transforms: an Analysis of Natural Scenes and Mammalian Visual Systems](https://redwood.psych.cornell.edu/papers/field-1993.pdf)
43. [A Comprehensive Survey of Continual Learning: Theory, Method and Application](https://arxiv.org/pdf/2302.00487.pdf)
44. [Riemannian walk for incremental learning: Understanding forgetting and intransigence](https://arxiv.org/abs/1801.10112)
45. [Gradient Episodic Memory for Continual Learning](https://arxiv.org/abs/1706.08840)
46. [Signaling Mechanisms Linking Neuronal Activity to Gene Expression](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2728073/)
47. [Plasticity of the Nervous System & Neuronal Activity–Regulated Gene Transcription in Synapse Development and Cognitive Function](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3098681/)
48. [Neural Coding in Spiking Neural Networks: A Comparative Study for Robust Neuromorphic Systems](https://www.frontiersin.org/articles/10.3389/fnins.2021.638474/full)
49. [Lifelong learning of human actions with deep neural network self-organization](https://www.sciencedirect.com/science/article/pii/S0893608017302034)
50. [Brain-inspired learning in artificial neural networks: a review](https://arxiv.org/pdf/2305.11252.pdf)
51. [There's Plenty of Room Right Here: Biological Systems as Evolved, Overloaded, Multi-scale Machines](https://arxiv.org/abs/2212.10675)
52. [Universal Mechanical Polycomputation in Granular Matter](https://arxiv.org/pdf/2305.17872.pdf)
53. [A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II](https://sci2s.ugr.es/sites/default/files/files/Teaching/OtherPostGraduateCourses/Metaheuristicas/Deb_NSGAII.pdf)
54. [GraphVAE: Towards Generation of Small Graphs Using Variational Autoencoders](https://arxiv.org/pdf/1802.03480.pdf)
55. [Modeling by shortest data description](https://doi.org/10.1016/0005-1098(78)90005-5)
56. [X. Rao, B. Zhao, and D. Liu, “CR-LSO: Convex Neural Architecture Optimization in the Latent Space of Graph Variational Autoencoder with Input Convex Neural Networks,” arXiv, Nov. 2022, doi: 10.48550/arXiv.2211.05950.](https://arxiv.org/abs/2211.05950)
57. [Y. Chen, H. Li, and Q. Zhang, “CTFGNAS: Constraint-Triggered Feasible Graph Neural Architecture Search,” Applied Soft Computing, vol. 136, 2023.]
58. [A. Luo, Q. Chen, and G. Zhang, “NASGEM: Neural Architecture Search via Graph Embedding Matching,” arXiv, 2020.](https://arxiv.org/abs/2007.04452)
