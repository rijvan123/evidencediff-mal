# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : this file is third-party code under the BSD 3-Clause License (LICENSE in this folder, Copyright (c) 2024,
#           pamattei); modifications (c) 2026 Rijvan Beg under the same licence.
#
# Upstream: P.-A. Mattei and J. Frellsen, "MIWAE: Deep generative modelling and imputation of incomplete data sets,"
#           ICML 2019. Code: https://github.com/pamattei/miwae, commit 6e9d12c83907fff3d8a23fa7694b06a66c8d6163:
#           "Pytorch notebooks/MIWAE_Pytorch_exercises_demo_ProbAI.ipynb" (SHA-256 ddc40146...) for the model, bound,
#           single imputation and training loop, and "Tensorflow 2 notebooks/MIWAE_UCI_single_multiple-imputation.ipynb"
#           (SHA-256 241463c1...) for the latent dimension used on UCI data (d = 10) and multiple imputation by sampling
#           importance resampling (SIR).
# Modifications (Stage S6): the notebook cells are gathered into one class; .cuda() calls are removed (CPU); the
# encoder/decoder are module attributes instead of notebook globals; SIR multiple imputation is written in PyTorch
# following the TF2 notebook; seeds are set. The architecture (Gaussian encoder, Student-t decoder, h = 128, three
# linear layers each, orthogonal initialisation), the importance-weighted bound with K = 20, Adam (lr 1e-3) and
# batch size 64 are those of the PyTorch notebook.
import numpy as np
import torch
import torch.distributions as td
from torch import nn, optim


def weights_init(layer):
    if type(layer) == nn.Linear:
        torch.nn.init.orthogonal_(layer.weight)


class MIWAE:
    def __init__(self, p, h=128, d=10, K=20, lr=1e-3, seed=0):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.p, self.h, self.d, self.K = p, h, d, K
        self.p_z = td.Independent(td.Normal(loc=torch.zeros(d), scale=torch.ones(d)), 1)
        self.decoder = nn.Sequential(
            torch.nn.Linear(d, h), torch.nn.ReLU(),
            torch.nn.Linear(h, h), torch.nn.ReLU(),
            torch.nn.Linear(h, 3 * p))  # mean, scale and degrees of freedom of the Student-t observation model
        self.encoder = nn.Sequential(
            torch.nn.Linear(p, h), torch.nn.ReLU(),
            torch.nn.Linear(h, h), torch.nn.ReLU(),
            torch.nn.Linear(h, 2 * d))  # mean and diagonal scale of q(z | x_obs)
        self.encoder.apply(weights_init)
        self.decoder.apply(weights_init)
        self.optimizer = optim.Adam(list(self.encoder.parameters()) + list(self.decoder.parameters()), lr=lr)

    def n_params(self):
        return int(sum(p.numel() for p in list(self.encoder.parameters()) + list(self.decoder.parameters())))

    def miwae_loss(self, iota_x, mask):
        p, d, K = self.p, self.d, self.K
        batch_size = iota_x.shape[0]
        out_encoder = self.encoder(iota_x)
        q_zgivenxobs = td.Independent(td.Normal(loc=out_encoder[..., :d], scale=torch.nn.Softplus()(out_encoder[..., d:(2 * d)])), 1)
        zgivenx = q_zgivenxobs.rsample([K])
        zgivenx_flat = zgivenx.reshape([K * batch_size, d])
        out_decoder = self.decoder(zgivenx_flat)
        all_means_obs_model = out_decoder[..., :p]
        all_scales_obs_model = torch.nn.Softplus()(out_decoder[..., p:(2 * p)]) + 0.001
        all_degfreedom_obs_model = torch.nn.Softplus()(out_decoder[..., (2 * p):(3 * p)]) + 3
        data_flat = torch.Tensor.repeat(iota_x, [K, 1]).reshape([-1, 1])
        tiledmask = torch.Tensor.repeat(mask, [K, 1])
        all_log_pxgivenz_flat = torch.distributions.StudentT(loc=all_means_obs_model.reshape([-1, 1]), scale=all_scales_obs_model.reshape([-1, 1]),
                                                             df=all_degfreedom_obs_model.reshape([-1, 1])).log_prob(data_flat)
        all_log_pxgivenz = all_log_pxgivenz_flat.reshape([K * batch_size, p])
        logpxobsgivenz = torch.sum(all_log_pxgivenz * tiledmask, 1).reshape([K, batch_size])
        logpz = self.p_z.log_prob(zgivenx)
        logq = q_zgivenxobs.log_prob(zgivenx)
        neg_bound = -torch.mean(torch.logsumexp(logpxobsgivenz + logpz - logq, 0))
        return neg_bound

    def train_epochs(self, xhat_0, mask, n_epochs, bs=64, log=None):
        """Random reshuffling SGD as in the notebook (np.array_split of the shuffled data into n/bs batches)."""
        n = xhat_0.shape[0]
        for ep in range(1, n_epochs + 1):
            perm = np.random.permutation(n)
            batches_data = np.array_split(xhat_0[perm, ], n / bs)
            batches_mask = np.array_split(mask[perm, ], n / bs)
            tot = 0.0
            for it in range(len(batches_data)):
                self.optimizer.zero_grad()
                self.encoder.zero_grad()
                self.decoder.zero_grad()
                b_data = torch.from_numpy(batches_data[it]).float()
                b_mask = torch.from_numpy(batches_mask[it]).float()
                loss = self.miwae_loss(iota_x=b_data, mask=b_mask)
                loss.backward()
                self.optimizer.step()
                tot += loss.item()
            if log:
                log(f"MIWAE epoch {ep}/{n_epochs} mean negative bound {tot / len(batches_data):.4f}")

    @torch.no_grad()
    def miwae_impute_multiple(self, iota_x, mask, L=1000, num_samples=10):
        """Importance weights as in the notebook's miwae_impute; multiple imputation by SIR as in the TF2 notebook
        (Categorical(logits = log importance weights) sampled num_samples times; each draw is the sampled x | z)."""
        p, d = self.p, self.d
        batch_size = iota_x.shape[0]
        out_encoder = self.encoder(iota_x)
        q_zgivenxobs = td.Independent(td.Normal(loc=out_encoder[..., :d], scale=torch.nn.Softplus()(out_encoder[..., d:(2 * d)])), 1)
        zgivenx = q_zgivenxobs.rsample([L])
        zgivenx_flat = zgivenx.reshape([L * batch_size, d])
        out_decoder = self.decoder(zgivenx_flat)
        all_means_obs_model = out_decoder[..., :p]
        all_scales_obs_model = torch.nn.Softplus()(out_decoder[..., p:(2 * p)]) + 0.001
        all_degfreedom_obs_model = torch.nn.Softplus()(out_decoder[..., (2 * p):(3 * p)]) + 3
        data_flat = torch.Tensor.repeat(iota_x, [L, 1]).reshape([-1, 1])
        tiledmask = torch.Tensor.repeat(mask, [L, 1])
        all_log_pxgivenz_flat = torch.distributions.StudentT(loc=all_means_obs_model.reshape([-1, 1]), scale=all_scales_obs_model.reshape([-1, 1]),
                                                             df=all_degfreedom_obs_model.reshape([-1, 1])).log_prob(data_flat)
        all_log_pxgivenz = all_log_pxgivenz_flat.reshape([L * batch_size, p])
        logpxobsgivenz = torch.sum(all_log_pxgivenz * tiledmask, 1).reshape([L, batch_size])
        logpz = self.p_z.log_prob(zgivenx)
        logq = q_zgivenxobs.log_prob(zgivenx)
        xgivenz = td.Independent(td.StudentT(loc=all_means_obs_model, scale=all_scales_obs_model, df=all_degfreedom_obs_model), 1)
        log_imp_weights = logpxobsgivenz + logpz - logq                       # L x batch
        xms = xgivenz.sample().reshape([L, batch_size, p])
        sir = td.Categorical(logits=log_imp_weights.T).sample([num_samples])   # num_samples x batch
        xmul = xms[sir, torch.arange(batch_size)[None]]                       # num_samples x batch x p
        return mask[None] * iota_x[None] + (1 - mask[None]) * xmul
