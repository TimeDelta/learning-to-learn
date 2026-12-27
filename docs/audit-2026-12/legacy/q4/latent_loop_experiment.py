"""How much does the latent 'optimisation' of generate_guided_offspring change the surrogate objective?

Runs main.py --test (seeded) up to the first call of GuidedPopulation.generate_guided_offspring, i.e. after the
generation-0 surrogate warm-up and teacher forcing, then repeats the latent loop of population.py:2313-2391 on the
same starting latents in two variants:
  A  as written in the repository: 50 loss evaluations, then ONE zero_grad/backward/step after the loop;
  B  the same code with zero_grad/backward/step inside the loop (50 steps).
and prints the loop's objective before and after.  Then exits.

usage: python latent_loop_experiment.py SEED --test --num-generations 1 --final-population-dir DIR
"""
import random
import runpy
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
seed = int(sys.argv[1])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(1)

import population  # noqa: E402

GP = population.GuidedPopulation
canonical_log_distance = population.canonical_log_distance


def compare(self, starting_genomes, latent_steps=50, latent_lr=1e-2, tether_init=1e-3, tether_prior=1e-4):
    predictor_dim = self.guide.fitness_predictor.output_dim

    def pad(values, fill):
        tensor = torch.as_tensor(values, dtype=torch.float32)
        if tensor.numel() < predictor_dim:
            tensor = F.pad(tensor, (0, predictor_dim - tensor.numel()), value=fill)
        return tensor[:predictor_dim].unsqueeze(0)

    best = pad(self.metric_best_values, 0.0)
    weight = pad(self.metric_guidance_weights, 1.0)
    data_list = []
    for genome in sorted(starting_genomes, key=lambda g: g.fitness, reverse=True)[:4]:
        if getattr(genome, "graph_dict", None) is None:
            self.genome_to_data(genome)
        graph = genome.graph_dict
        data_list.append(Data(node_types=graph["node_types"].clone().detach().long(),
                              edge_index=graph["edge_index"].clone().detach().long(),
                              node_attributes=graph["node_attributes"]))
    with torch.no_grad():
        encoded = self._encode_graph_batch(data_list)
    z0 = torch.cat([encoded, torch.randn(4, encoded.size(1))], dim=0).detach()
    count = z0.size(0)

    def objective(z):
        """Deterministic part of the loop's loss: weighted squared canonical distance + both latent penalties."""
        with torch.no_grad():
            predicted, _ = self.guide.fitness_predictor(z)
            canonical = canonical_log_distance(predicted, best.expand(count, -1))
            distance = (canonical.pow(2) * weight).sum(dim=1).mean()
            total = distance + self._latent_structure_penalty(z) + self._latent_decoder_relax_penalty(z)
        return float(distance), float(total)

    def run(step_inside_loop):
        torch.manual_seed(1234)
        z = z0.clone().requires_grad_(True)
        init = torch.full((count, 1), float(tether_init))
        logit = torch.log(torch.expm1(init)).clamp(min=-20.0, max=20.0).detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([z, logit], lr=latent_lr)
        steps_taken = 0
        for _ in range(latent_steps):
            predicted, _ = self.guide.fitness_predictor(z)
            canonical = canonical_log_distance(predicted, best.expand(count, -1))
            if self.guided_pareto_enabled and predictor_dim > 1:
                loss = self._pareto_latent_loss(canonical, weight.expand(count, -1))
            else:
                loss = (canonical.pow(2) * weight.expand(count, -1)).sum(dim=1).mean()
            loss = loss + self._latent_structure_penalty(z) + self._latent_decoder_relax_penalty(z)
            per_latent_tether = F.mse_loss(z, z0, reduction="none").mean(dim=1)
            weights = F.softplus(logit).view(-1)
            loss = loss + (weights * per_latent_tether).mean()
            loss = loss + tether_prior * F.mse_loss(weights, torch.full_like(weights, float(tether_init)))
            if step_inside_loop:
                opt.zero_grad()
                loss.backward()
                opt.step()
                steps_taken += 1
        if not step_inside_loop:
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps_taken += 1
        return z.detach(), steps_taken

    d0, t0 = objective(z0)
    print(f"[latent-loop] {count} latents of dimension {z0.size(1)}, mean |z0| = {float(z0.norm(dim=1).mean()):.3f}", flush=True)
    print(f"[latent-loop] start                         : surrogate distance {d0:.5f}  total objective {t0:.5f}", flush=True)
    for label, inside in (("A repository code (step after the loop)", False), ("B step inside the loop             ", True)):
        z, steps = run(inside)
        d, t = objective(z)
        moved = float((z - z0).norm(dim=1).mean())
        print(f"[latent-loop] {label}: optimizer steps {steps:2d}  mean |z - z0| = {moved:.4f}  "
              f"surrogate distance {d:.5f} ({100 * (d - d0) / d0:+.2f}%)  total objective {t:.5f} ({100 * (t - t0) / t0:+.2f}%)",
              flush=True)


_orig_generate = GP.generate_guided_offspring


def _generate(self, starting_genomes, *args, **kwargs):
    compare(self, starting_genomes)
    raise SystemExit(0)


GP.generate_guided_offspring = _generate
sys.argv = [REPO + "/main.py"] + sys.argv[2:]
runpy.run_path(REPO + "/main.py", run_name="__main__")
