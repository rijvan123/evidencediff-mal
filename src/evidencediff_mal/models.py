# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Model ladder. Every reconstructor works on standardised evidence (training mean and s.d.), returns K samples of
shape (K, n, d) whose observed cells equal the acquired values, and never touches a cell that was not acquired.

R0  no reconstruction: oracle (complete evidence), floor (missing cells filled with the training mean), and the
    native missing-value baseline (boosted trees on NaN plus missing indicators; see downstream.py).
R1  classical imputation: mean, median, k-nearest neighbours, MICE (iterative Bayesian ridge, posterior draws),
    MissForest-style iterative extra-trees, and for E1 last observation carried forward and linear interpolation.
R2  deep generative imputation: denoising autoencoder (MC dropout), GAIN, MIWAE and not-MIWAE (self-masking MNAR).
P   EvidenceDiff-Mal: mask-conditioned denoiser (S2 design), DDPM training on the missing cells (equations (6)-(7)),
    DDIM sampling (equation (8)), K posterior samples (equation (9))."""
import copy
import math
import os

import numpy as np
import torch
import torch.nn as nn

from . import masks as M

T_DIM, C_DIM = 64, 16
N_TYPES = len(M.TYPE_ID)
torch.set_num_threads(int(os.environ.get("EDM_THREADS", "2")))   # 1 when two runs share the 2 vCPUs (no oversubscription)


# --------------------------------------------------------------------------------------------- shared helpers
ZCLIP = 10.0      # network and imputer inputs are winsorised at +/-10 training s.d.; the acquired values themselves
#                   are never changed (observed cells are merged back from the unclipped evidence)


def zin(x):
    """Model input: NaN -> 0 and standardised values winsorised at +/- ZCLIP."""
    return np.clip(np.nan_to_num(x), -ZCLIP, ZCLIP).astype(np.float32)


def neighbours(inc, offsets=(-2, -1, 1, 2)):
    """Row indices of neighbouring windows of the same incident (-1 where none); rows are in time order."""
    n = len(inc)
    idx = np.arange(n)
    out = np.full((n, len(offsets)), -1, dtype=np.int64)
    for j, o in enumerate(offsets):
        k = idx + o
        ok = (k >= 0) & (k < n)
        ok[ok] &= inc[k[ok]] == inc[idx[ok]]
        out[ok, j] = k[ok]
    return out


def context(nb, xin, obs):
    """Context block for E1: values (0 where missing) and masks of the neighbouring windows."""
    if nb is None:
        return None
    vals = np.where(obs, zin(xin), 0.0).astype(np.float32)
    parts = []
    for j in range(nb.shape[1]):
        k = nb[:, j]
        v = np.where(k[:, None] >= 0, vals[np.maximum(k, 0)], 0.0)
        m = np.where(k[:, None] >= 0, obs[np.maximum(k, 0)], False)
        parts += [v, m.astype(np.float32)]
    return np.concatenate(parts, 1).astype(np.float32)


def merge(samples, xin, obs):
    """Force observed cells back to the acquired values (reconstructions never overwrite acquired evidence)."""
    return np.where(obs[None], xin[None], samples)


def support_of(Z, maxu=20):
    """Finite training supports: {feature: sorted distinct values} for every feature with at most `maxu` distinct
    values in the model-fitting data (in E3 these are hashed import, export and section entries and binary flags)."""
    out = {}
    for j in range(Z.shape[1]):
        u = np.unique(Z[:, j])
        if len(u) <= maxu:
            out[j] = u.astype(np.float32)
    return out


def project_support(samples, support):
    """Project each sampled value of a finite-support feature onto the nearest value seen in training."""
    if not support:
        return samples
    out = samples.copy()
    for j, u in support.items():
        if len(u) == 1:
            out[..., j] = u[0]
            continue
        v = out[..., j]
        idx = np.clip(np.searchsorted(u, v), 1, len(u) - 1)
        lft, rgt = u[idx - 1], u[idx]
        out[..., j] = np.where(np.abs(v - lft) <= np.abs(rgt - v), lft, rgt)
    return out


def time_embedding(t, dim=T_DIM):
    half = dim // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    ang = t.float()[:, None] * freq[None, :]
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)


class Denoiser(nn.Module):
    """Mask-conditioned noise predictor eps_theta(u_t, t, m, c[, context]) (S2 design: merged input, two residual
    hidden layers of width h)."""

    def __init__(self, d, n_ctx, h, n_hidden=2):
        super().__init__()
        self.type_emb = nn.Embedding(N_TYPES, C_DIM)
        self.inp = nn.Linear(2 * d + n_ctx * 2 * d + T_DIM + C_DIM, h)
        self.hidden = nn.ModuleList(nn.Linear(h, h) for _ in range(n_hidden))
        self.out = nn.Linear(h, d)
        self.act = nn.SiLU()

    def forward(self, u, m, t, c, ctx=None):
        parts = [u, m] + ([ctx] if ctx is not None else []) + [time_embedding(t), self.type_emb(c)]
        z = self.act(self.inp(torch.cat(parts, dim=1)))
        for layer in self.hidden:
            z = z + self.act(layer(z))
        return self.out(z)


# --------------------------------------------------------------------------------------------- P: EvidenceDiff-Mal
class EvidenceDiff:
    name = "EvidenceDiff-Mal"

    def __init__(self, d, n_ctx=0, h=256, seed=0, T=1000, lr=1e-3, p_unknown_type=0.2, lo=None, hi=None, param="v"):
        """param='v': the network predicts v = sqrt(abar) eps - sqrt(1 - abar) x0 (v-prediction), so that
        x0_hat = sqrt(abar) u - sqrt(1 - abar) v_hat keeps an identity skip at low noise; an MLP whose hidden width is
        smaller than d (E3: 512 < 2,381) cannot pass d independent noise values through, so eps-prediction stalls.
        In eps terms the v-loss is equation (7) weighted by 1/abar_t. param='eps' keeps plain eps-prediction."""
        torch.manual_seed(seed)
        self.param = param
        self.rng = np.random.default_rng(seed)
        self.seed, self.T, self.n_ctx = seed, T, n_ctx
        self.net = Denoiser(d, n_ctx, h)
        betas = torch.linspace(1e-4, 0.02, T)
        self.ab = torch.cumprod(1.0 - betas, 0)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        self.p_unknown = p_unknown_type
        lo = None if lo is None else np.maximum(lo, -ZCLIP)
        hi = None if hi is None else np.minimum(hi, ZCLIP)
        self.lo = None if lo is None else torch.tensor(lo, dtype=torch.float32)
        self.hi = None if hi is None else torch.tensor(hi, dtype=torch.float32)
        self.ema = copy.deepcopy(self.net)                                  # exponential moving average of the
        for q in self.ema.parameters():                                     # weights, used for sampling
            q.requires_grad_(False)
        self.ema_decay, self.step = 0.999, 0
        self.support = None

    def set_support(self, Z, maxu=20):
        """Discrete-support output layer: sampled values of features with at most `maxu` distinct training values are
        projected onto the nearest training value (observed cells are never changed). Used for E3 (S5 decision)."""
        self.support = support_of(Z, maxu)
        return self

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())

    def set_lr(self, lr):
        for g in self.opt.param_groups:
            g["lr"] = lr

    def save(self, path):
        torch.save({"net": self.net.state_dict(), "ema": self.ema.state_dict(), "step": self.step,
                    "param": self.param, "p_unknown": self.p_unknown}, path)

    def load(self, path):
        st = torch.load(path, weights_only=False)
        self.net.load_state_dict(st["net"])
        self.ema.load_state_dict(st["ema"])
        self.step = st["step"]
        return self

    def train_epoch(self, Z, xin, obs, native, typ, nb=None, batch=512):
        """One epoch of the masked denoising loss (equation (7)) on cells that were acquired and then lost.
        Z: complete evidence; xin: degraded evidence (observed cells used as conditioning); obs, native: masks."""
        self.net.train()
        n = len(Z)
        ctx_all = context(nb, xin, obs)
        perm = self.rng.permutation(n)
        tot, cnt = 0.0, 0
        for b in range(0, n, batch):
            i = perm[b:b + batch]
            x0 = torch.from_numpy(zin(Z[i]))                                # targets winsorised like the inputs
            m = torch.from_numpy(obs[i].astype(np.float32))
            L = torch.from_numpy((~obs[i] & native[i]).astype(np.float32))
            if L.sum() == 0:
                continue
            xo = torch.from_numpy(zin(xin[i]))
            t = torch.randint(0, self.T, (len(i),))
            eps = torch.randn_like(x0)
            a = self.ab[t][:, None]
            u = m * xo + (1 - m) * (a.sqrt() * x0 + (1 - a).sqrt() * eps)
            c = torch.from_numpy(np.where(self.rng.random(len(i)) < self.p_unknown, 0, typ[i]).astype(np.int64))
            ctx = None if ctx_all is None else torch.from_numpy(ctx_all[i])
            target = a.sqrt() * eps - (1 - a).sqrt() * x0 if self.param == "v" else eps
            loss = ((L * (target - self.net(u, m, t, c, ctx))) ** 2).sum() / L.sum()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            dcy = min(self.ema_decay, (1 + self.step) / (10 + self.step))
            with torch.no_grad():
                for pe, pn in zip(self.ema.parameters(), self.net.parameters()):
                    pe.mul_(dcy).add_(pn.detach(), alpha=1 - dcy)
            self.step += 1
            tot += loss.item() * len(i)
            cnt += len(i)
        return tot / max(1, cnt)

    @torch.no_grad()
    def sample(self, xin, obs, typ, K=10, S=50, nb=None, seed=0, chunk=4096, fixed=None, x_fixed=None):
        """K reconstructions by deterministic DDIM over S steps (equation (8)) with the EMA weights; observed cells
        are kept fixed. `fixed` marks cells whose value is known without being evidence (E1 channels that were never
        acquired keep their zero representation x_fixed): they stay in the 'missing' slot the model was trained with,
        but their x0 estimate is clamped to x_fixed at every step, so they follow the forward-noised known value."""
        net = self.ema
        net.eval()
        n, d = xin.shape
        ts = np.unique(np.linspace(0, self.T - 1, S).round().astype(int))[::-1]
        ctx_all = context(nb, xin, obs)
        g = torch.Generator().manual_seed(int(seed))
        out = np.empty((K, n, d), dtype=np.float32)
        rows = np.repeat(np.arange(n)[None], K, 0).ravel()                 # K copies stacked along the batch
        ks = np.repeat(np.arange(K), n)
        for b in range(0, len(rows), chunk):
            r, kk = rows[b:b + chunk], ks[b:b + chunk]
            m = torch.from_numpy(obs[r].astype(np.float32))
            xo = torch.from_numpy(zin(xin[r]))
            c = torch.from_numpy(typ[r].astype(np.int64))
            ctx = None if ctx_all is None else torch.from_numpy(ctx_all[r])
            fx = None if fixed is None else torch.from_numpy(fixed[r])
            xf = None if fixed is None else torch.from_numpy(np.asarray(x_fixed, dtype=np.float32)[r])
            u = m * xo + (1 - m) * torch.randn(len(r), d, generator=g)
            for j, t in enumerate(ts):
                tt = torch.full((len(r),), int(t), dtype=torch.long)
                F = net(u, m, tt, c, ctx)
                a = self.ab[t]
                if self.param == "v":
                    x0 = a.sqrt() * u - (1 - a).sqrt() * F
                    eps = (1 - a).sqrt() * u + a.sqrt() * F
                else:
                    eps = F
                    x0 = (u - (1 - a).sqrt() * eps) / a.sqrt()
                if self.lo is not None:                                     # keep x0 in the training range and
                    x0 = torch.maximum(torch.minimum(x0, self.hi), self.lo)  # make eps consistent with the clipped
                if fx is not None:                                          # known non-evidence cells
                    x0 = torch.where(fx, xf, x0)
                if self.lo is not None or fx is not None:
                    eps = (u - a.sqrt() * x0) / (1 - a).sqrt()               # x0, or the chain can diverge
                if j == len(ts) - 1:
                    nxt = x0
                else:
                    a2 = self.ab[ts[j + 1]]
                    nxt = a2.sqrt() * x0 + (1 - a2).sqrt() * eps
                u = m * xo + (1 - m) * nxt
            out[kk, r] = u.numpy() if fx is None else torch.where(fx, xf, u).numpy()
        if self.support:
            out = project_support(out, self.support)
        return merge(out, xin, obs)

    def state_digest(self):
        import hashlib
        h = hashlib.sha256()
        for k, v in sorted(self.ema.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().numpy().tobytes())
        for j, u in sorted((self.support or {}).items()):                  # the output layer is part of the model
            h.update(str(j).encode())
            h.update(u.tobytes())
        return h.hexdigest()


# --------------------------------------------------------------------------------------------- R1: classical
class Classical:
    """mean, median, knn, mice, missforest: fitted on complete training evidence (the best case for them)."""

    def __init__(self, kind, seed=0, max_fit_rows=3000, d=None):
        self.kind, self.seed, self.max_fit_rows = kind, seed, max_fit_rows
        self.name = {"mean": "Mean", "median": "Median", "knn": "kNN", "mice": "MICE", "missforest": "MissForest"}[kind]
        self.d = d

    def fit(self, Z):
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer, KNNImputer
        from sklearn.ensemble import ExtraTreesRegressor
        from sklearn.linear_model import BayesianRidge
        rng = np.random.default_rng(self.seed)
        sub = Z[rng.choice(len(Z), min(len(Z), self.max_fit_rows), replace=False)]
        self.center = np.mean(Z, 0) if self.kind == "mean" else np.median(Z, 0)
        nn_feat = min(Z.shape[1], 30 if Z.shape[1] <= 128 else 10)
        if self.kind == "knn":
            self.model = KNNImputer(n_neighbors=5).fit(sub)
        elif self.kind == "mice":
            # posterior draws need a positive predictive variance: a 1e-3 s.d. jitter keeps exactly predictable
            # (e.g. constant) features from collapsing it to zero
            self.model = IterativeImputer(BayesianRidge(), max_iter=5 if Z.shape[1] <= 128 else 2, sample_posterior=True,
                                          n_nearest_features=min(nn_feat, 15) if Z.shape[1] <= 128 else nn_feat, random_state=self.seed, skip_complete=False
                                          ).fit(sub + rng.normal(0, 1e-3, sub.shape))
        elif self.kind == "missforest":
            self.model = IterativeImputer(ExtraTreesRegressor(n_estimators=20 if Z.shape[1] <= 128 else 8, max_depth=10,
                                                              random_state=self.seed, n_jobs=1),
                                          max_iter=5 if Z.shape[1] <= 128 else 2, n_nearest_features=nn_feat,
                                          random_state=self.seed, skip_complete=False).fit(sub)
        return self

    def sample(self, xin, obs, K=10, **_):
        x = np.where(obs, zin(xin), np.nan)
        if self.kind in ("mean", "median"):
            draws = [np.where(obs, xin, self.center[None])]
        elif self.kind == "mice":
            draws = [self.model.transform(x) for _ in range(K)]               # posterior draws
        else:
            draws = [self.model.transform(x)]
        s = np.stack(draws).astype(np.float32)
        return merge(np.repeat(s, K // len(s), 0) if len(s) == 1 else s, xin, obs)


class Sequential:
    """E1 only: last observation carried forward (then backward) and linear interpolation within an incident."""

    def __init__(self, kind, inc):
        self.kind, self.inc = kind, inc
        self.name = {"locf": "LOCF", "interp": "Linear interpolation"}[kind]

    def fit(self, Z):
        self.center = Z.mean(0)
        return self

    def sample(self, xin, obs, K=10, rows=None, **_):
        import pandas as pd
        inc = self.inc if rows is None else self.inc[rows]
        df = pd.DataFrame(np.where(obs, xin, np.nan))
        g = df.groupby(inc, sort=False)
        if self.kind == "locf":
            out = g.ffill()
            out = out.fillna(df.groupby(inc, sort=False).bfill())
        else:
            out = g.transform(lambda s: s.interpolate(limit_direction="both"))
        out = out.fillna(pd.Series(self.center)).to_numpy(np.float32)
        return merge(np.repeat(out[None], K, 0), xin, obs)


# --------------------------------------------------------------------------------------------- R2: deep generative
def _mlp(i, h, o, p_drop=0.0):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Dropout(p_drop), nn.Linear(h, h), nn.SiLU(), nn.Dropout(p_drop), nn.Linear(h, o))


class DAE:
    """Denoising autoencoder trained on the same masks and ground truth as EvidenceDiff-Mal (the controlled
    non-diffusion ablation); K samples by Monte Carlo dropout."""
    name = "DAE"

    def __init__(self, d, h=256, seed=0, lr=1e-3, p_drop=0.1):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.net = _mlp(2 * d, h, d, p_drop)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)

    def train_epoch(self, Z, xin, obs, native, batch=512, **_):
        self.net.train()
        perm, tot = self.rng.permutation(len(Z)), 0.0
        for b in range(0, len(Z), batch):
            i = perm[b:b + batch]
            m = torch.from_numpy(obs[i].astype(np.float32))
            L = torch.from_numpy((~obs[i] & native[i]).astype(np.float32))
            if L.sum() == 0:
                continue
            x = torch.from_numpy(Z[i])
            xo = torch.from_numpy(zin(xin[i])) * m
            loss = ((L * (self.net(torch.cat([xo, m], 1)) - x)) ** 2).sum() / L.sum()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            tot += loss.item() * len(i)
        return tot / len(Z)

    @torch.no_grad()
    def sample(self, xin, obs, K=10, seed=0, **_):
        torch.manual_seed(seed)
        self.net.train()                                                   # dropout on: MC samples
        m = torch.from_numpy(obs.astype(np.float32))
        xo = torch.from_numpy(zin(xin)) * m
        s = np.stack([self.net(torch.cat([xo, m], 1)).numpy() for _ in range(K)])
        return merge(s, xin, obs)


class GAIN:
    """Generative adversarial imputation nets (hint rate 0.9, alpha 10), trained on observed cells only, as
    published; K samples from K noise draws."""
    name = "GAIN"

    def __init__(self, d, h=256, seed=0, lr=1e-3, hint=0.9, alpha=10.0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.G, self.D = _mlp(2 * d, h, d), _mlp(2 * d, h, d)
        self.oG = torch.optim.Adam(self.G.parameters(), lr=lr)
        self.oD = torch.optim.Adam(self.D.parameters(), lr=lr)
        self.hint, self.alpha = hint, alpha

    def train_epoch(self, Z, xin, obs, native, batch=512, **_):
        perm, tot = self.rng.permutation(len(Z)), 0.0
        for b in range(0, len(Z), batch):
            i = perm[b:b + batch]
            m = torch.from_numpy((obs[i] & native[i]).astype(np.float32))
            x = torch.from_numpy(zin(xin[i])) * m
            xin_ = m * x + (1 - m) * torch.randn_like(x)
            g = self.G(torch.cat([xin_, m], 1))
            xh = m * x + (1 - m) * g
            B = (torch.rand_like(m) < self.hint).float()
            H = B * m + 0.5 * (1 - B)
            dp = torch.sigmoid(self.D(torch.cat([xh.detach(), H], 1)))
            lD = -(m * torch.log(dp + 1e-8) + (1 - m) * torch.log(1 - dp + 1e-8)).mean()
            self.oD.zero_grad()
            lD.backward()
            self.oD.step()
            dp = torch.sigmoid(self.D(torch.cat([xh, H], 1)))
            lG = -((1 - m) * torch.log(dp + 1e-8)).mean() + self.alpha * ((m * (g - x)) ** 2).sum() / m.sum().clamp(min=1)
            self.oG.zero_grad()
            lG.backward()
            self.oG.step()
            tot += lG.item() * len(i)
        return tot / len(Z)

    @torch.no_grad()
    def sample(self, xin, obs, K=10, seed=0, **_):
        torch.manual_seed(seed)
        m = torch.from_numpy(obs.astype(np.float32))
        x = torch.from_numpy(zin(xin)) * m
        s = np.stack([self.G(torch.cat([m * x + (1 - m) * torch.randn_like(x), m], 1)).numpy() for _ in range(K)])
        return merge(s, xin, obs)


class MIWAE:
    """MIWAE (importance-weighted VAE on observed cells; Gaussian decoder). With self_masking=True it is
    not-MIWAE: a logistic self-masking model p(m_j | x_j) is added to the bound (MNAR). Imputation by sampling
    importance-resampled latent draws."""

    def __init__(self, d, h=256, latent=None, seed=0, lr=1e-3, n_iw=20, self_masking=False):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.p = latent or max(4, min(32, d // 2))
        self.enc = _mlp(2 * d, h, 2 * self.p)
        self.dec = _mlp(self.p, h, 2 * d)
        self.sm = self_masking
        self.W = nn.Parameter(torch.zeros(d))
        self.b = nn.Parameter(torch.zeros(d))
        params = list(self.enc.parameters()) + list(self.dec.parameters()) + ([self.W, self.b] if self_masking else [])
        self.opt = torch.optim.Adam(params, lr=lr)
        self.n_iw = n_iw
        self.name = "not-MIWAE" if self_masking else "MIWAE"

    def _bound(self, x, m, L, sample=False):
        mu_q, lv_q = self.enc(torch.cat([x * m, m], 1)).chunk(2, 1)
        lv_q = lv_q.clamp(-8, 8)
        q = torch.distributions.Normal(mu_q, (0.5 * lv_q).exp())
        z = q.rsample((L,))                                                   # L x B x p
        mu_x, ls_x = self.dec(z).chunk(2, -1)
        ls_x = ls_x.clamp(-5, 3)
        px = torch.distributions.Normal(mu_x, ls_x.exp())
        lpx = (px.log_prob(x[None]) * m[None]).sum(-1)
        lw = lpx + torch.distributions.Normal(0, 1).log_prob(z).sum(-1) - q.log_prob(z).sum(-1)
        if self.sm:                                                           # p(m | x) with x_mis ~ p(x | z)
            xs = m[None] * x[None] + (1 - m[None]) * px.rsample()
            logit = self.W * xs + self.b
            lw = lw + (torch.distributions.Bernoulli(logits=logit).log_prob(m[None])).sum(-1)
        if sample:
            return lw, px
        return -(torch.logsumexp(lw, 0) - math.log(L)).mean()

    def train_epoch(self, Z, xin, obs, native, batch=512, **_):
        perm, tot = self.rng.permutation(len(Z)), 0.0
        for b in range(0, len(Z), batch):
            i = perm[b:b + batch]
            m = torch.from_numpy((obs[i] & native[i]).astype(np.float32))
            x = torch.from_numpy(zin(xin[i])) * m
            loss = self._bound(x, m, self.n_iw)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            tot += loss.item() * len(i)
        return tot / len(Z)

    @torch.no_grad()
    def sample(self, xin, obs, K=10, seed=0, L=50, chunk=1024, **_):
        torch.manual_seed(seed)
        out = np.empty((K,) + xin.shape, dtype=np.float32)
        for b in range(0, len(xin), chunk):
            sl = slice(b, b + chunk)
            m = torch.from_numpy(obs[sl].astype(np.float32))
            x = torch.from_numpy(zin(xin[sl])) * m
            lw, px = self._bound(x, m, L, sample=True)                       # L x B
            w = torch.softmax(lw, 0)
            draws = px.sample()                                              # L x B x d
            idx = torch.multinomial(w.T, K, replacement=True)                # B x K
            out[:, sl] = draws[idx.T, torch.arange(len(x))[None]].numpy()
        return merge(out, xin, obs)
