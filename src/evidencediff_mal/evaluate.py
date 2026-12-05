# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Reconstruction metrics, split-conformal calibration, risk-controlled abstention, finding stability, false-
insertion rate and recovery ratio (equations (9)-(17)). All errors are in standardised units (training s.d.), so
the s.d. in equation (11) is 1. Scored cells are cells that were acquired and then lost or flagged: only there is
the complete evidence known."""
import numpy as np
from scipy.stats import beta


def summary(samples):
    """Posterior median and s.d. over the K samples (equation (9))."""
    return np.median(samples, 0), samples.std(0)


def point_errors(mu, x, scored):
    e = (mu - x)[scored]
    return {"nrmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))), "n_cells": int(scored.sum())}


def crps(samples, x, scored):
    """Sample CRPS (equation (10)) averaged over scored cells; sum_{k,l}|x_k - x_l| = 2 sum_k (2k - K - 1) x_(k)."""
    S = samples[:, scored]
    K = S.shape[0]
    t1 = np.abs(S - x[scored][None]).mean(0)
    Ss = np.sort(S, 0)
    w = (2 * np.arange(1, K + 1) - K - 1)[:, None]
    t2 = (2 * (w * Ss).sum(0)) / (K * K)
    return float(np.mean(t1 - 0.5 * t2))


def conformal_fit(samples, x, scored, cell_group, alpha=0.10, gamma=0.01, min_n=30):
    """Split-conformal quantiles of nu = |x - mu| / (s + gamma) per feature group (equation (12)); groups with
    fewer than `min_n` calibration cells fall back to the pooled quantile."""
    mu, s = summary(samples)
    nu = (np.abs(x - mu) / (s + gamma))[scored]
    g = np.broadcast_to(cell_group[None], x.shape)[scored]

    def q(v):
        n = len(v)
        r = min(n, int(np.ceil((n + 1) * (1 - alpha))))
        return float(np.sort(v)[r - 1])
    pooled = q(nu)
    qhat = {"_pooled": pooled}
    for k in np.unique(g):
        v = nu[g == k]
        qhat[str(k)] = q(v) if len(v) >= min_n else pooled
    return qhat


def conformal_apply(samples, x, scored, cell_group, qhat, gamma=0.01):
    """Intervals mu +/- q_g (s + gamma); returns coverage, mean width (standardised units) and per-cell half-widths."""
    mu, s = summary(samples)
    qg = np.vectorize(lambda k: qhat.get(str(k), qhat["_pooled"]))(cell_group).astype(np.float32)
    half = qg[None] * (s + gamma)
    inside = np.abs(x - mu) <= half
    return {"coverage": float(inside[scored].mean()), "width": float(2 * half[scored].mean())}, half


def record_width(half, scored):
    """Normalised mean interval half-width per record over its scored cells (w-bar in equation (14))."""
    n = scored.sum(1)
    return np.where(n > 0, (half * scored).sum(1) / np.maximum(n, 1), 0.0)


def clopper_pearson_ucb(k, n, delta):
    return 1.0 if n == 0 else float(beta.ppf(1 - delta, k + 1, n - k)) if k < n else 1.0


def risk_control(w, loss, phi=0.05, delta=0.10, grid=None):
    """Largest threshold tau (fixed-sequence test from strict to lenient) whose accepted records have a
    Clopper-Pearson upper confidence bound on the loss rate at most phi (equation (14)). Returns tau and the
    accepted share; tau = -inf means abstain on everything."""
    grid = np.unique(np.quantile(w, np.linspace(0.05, 1.0, 20))) if grid is None else np.sort(grid)
    tau = -np.inf
    for t in grid:
        acc = w <= t
        if clopper_pearson_ucb(int(loss[acc].sum()), int(acc.sum()), delta) <= phi:
            tau = float(t)
        else:
            break
    return tau, float((w <= tau).mean())


def stability(pred_k):
    """Finding as the mode over K samples and its stability share (equation (17)); pred_k: K x n integer labels."""
    K, n = pred_k.shape
    mode = np.array([np.bincount(pred_k[:, i]).argmax() for i in range(n)])
    return mode, (pred_k == mode[None]).mean(0)


def false_insertion(find_rec, find_full, truth):
    """False-insertion rate (equation (15)) over sets of findings (list of sets per record)."""
    ins = tot = 0
    for r, f, t in zip(find_rec, find_full, truth):
        tot += len(r)
        ins += len(r - (f | t))
    return ins / tot if tot else 0.0


def recovery_ratio(m_rec, m_deg, m_full):
    """Equation (16); undefined (NaN) when degradation does not lower the metric."""
    den = m_full - m_deg
    return float((m_rec - m_deg) / den) if abs(den) > 1e-9 else float("nan")
