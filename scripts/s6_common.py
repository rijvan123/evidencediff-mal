# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S6: the S5 protocol (data, split, mask families, settings, random streams, downstream models and metrics)
# rebuilt for one modality and seed, so that published imputers run from their original code are evaluated on the
# identical masked evidence and test units as every S5 method. Every function below copies the corresponding code
# in s5_main.py; nothing is re-tuned.
import hashlib
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def setup(src, proc, runs, MOD, SEED):
    sys.path.insert(0, str(src))
    from evidencediff_mal import data, downstream as ds, evaluate as ev, masks   # noqa: E402
    proc, runs = Path(proc), Path(runs)
    CFG = {"E1": dict(pool=25), "E2": dict(pool=25), "E3": dict(pool=15)}[MOD]
    D = {"E1": data.load_e1, "E2": data.load_e2, "E3": data.load_e3}[MOD](proc)
    X, mu, sd, NAT = D["X"], D["mu"], D["sd"], D["native"]
    zf = lambda a: ((a - mu) / sd).astype(np.float32)
    rawf = lambda z: (z * sd + mu).astype(np.float32)
    SP = {k: v for k, v in np.load(runs / MOD / "split.npz").items()}
    fit, cal, within, test = SP["fit"], SP["cal"], SP["within"], SP["test"]
    CLOSED = np.zeros(len(X), dtype=bool)
    if MOD == "E3":
        CLOSED[SP["closed"]] = True
    GEN = ["mcar_cell", "mcar_group", "mar_group", "mnar_cell", "mnar_group"]
    TECH = {"E1": masks.E1_TECHNIQUES, "E2": [(t, v) for t in masks.E2_TECHNIQUES for v in ("tamper", "missing")],
            "E3": [(t, v) for t in masks.E3_TECHNIQUES for v in ("tamper", "missing")]}[MOD]
    TRAIN_FAMS = GEN + (["mcar_window"] if MOD == "E1" else []) + TECH
    fname = lambda f: f if isinstance(f, str) else f"{f[0]}/{f[1]}"
    SWEEP = {"E1": ["mcar_cell", "mar_group", "mnar_cell", "T1685.005"],
             "E2": ["mcar_cell", "mar_group", "mnar_cell", ("T1014", "missing")],
             "E3": ["mcar_cell", "mar_group", "mnar_cell", ("T1027.002", "missing")]}[MOD]
    REST = [f for f in GEN + (["mcar_window"] if MOD == "E1" else []) + TECH if f not in SWEEP]
    RATES5, RATES3 = (0.1, 0.3, 0.5, 0.7, 0.9), (0.1, 0.5, 0.9)
    SETTINGS = [(f, r) for f in SWEEP for r in (RATES5 if f in (SWEEP[0], SWEEP[3]) else RATES3)] + [(f, 0.5) for f in REST]
    keys = [f"{si:02d}_{fname(f).replace('/', '-')}@{r}" for si, (f, r) in enumerate(SETTINGS)]

    def apply(fam, rows, rate, rng, Xs=None):
        name, kw = (fam, {}) if isinstance(fam, str) else (fam[0], {"variant": fam[1]})
        return masks.make(MOD, name, X[rows] if Xs is None else Xs, rate, rng, data.spec_of(D, rows), **kw)

    def mask_pool(n_sets, rng):
        """Identical to s5_main.mask_pool: the training evidence every S5 reconstructor saw."""
        pool = []
        for _ in range(n_sets):
            xt, obs = X[fit].copy(), np.ones((len(fit), X.shape[1]), dtype=bool)
            typ = np.zeros(len(fit), dtype=np.int64)
            units = [np.where(D["inc"][fit] == k)[0] for k in np.unique(D["inc"][fit])] if MOD == "E1" else \
                np.array_split(rng.permutation(len(fit)), max(1, len(fit) // 256))
            for u in units:
                x_, o_, _, ty = apply(TRAIN_FAMS[rng.integers(len(TRAIN_FAMS))], fit[u], rng.uniform(0.1, 0.9), rng)
                xt[u], obs[u], typ[u] = x_, o_, ty
            pool.append((zf(xt), obs, typ))
        return pool

    return SimpleNamespace(MOD=MOD, SEED=SEED, D=D, X=X, mu=mu, sd=sd, NAT=NAT, zf=zf, rawf=rawf, fit=fit, cal=cal,
                           within=within, test=test, CLOSED=CLOSED, SETTINGS=SETTINGS, keys=keys, fname=fname,
                           apply=apply, mask_pool=mask_pool, CFG=CFG, ds=ds, ev=ev, masks=masks, runs=runs, proc=proc)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def s5_mask_hashes(ns):
    """mask_sha256 of every test setting as written to the S5 evidence ledger of this modality and seed."""
    out = {}
    f = ns.runs / ns.MOD / "main" / f"seed{ns.SEED}" / "ledger.jsonl"
    for line in f.read_text().splitlines():
        b = json.loads(line).get("body", {})
        ev_, m = b.get("evidence", ""), b.get("mask_sha256")
        if b.get("action") == "reconstruct" and ev_.startswith(f"{ns.MOD}/test/") and m:
            out[ev_.split("/", 2)[2]] = m                 # a re-run setting keeps its last (identical) entry
    return out


class Downstream:
    """Downstream models of S5 (fixed per modality and seed) and the S5 metric functions, copied verbatim."""

    def __init__(self, ns):
        self.ns = ns
        self.DS = pickle.load(open(ns.runs / ns.MOD / "main" / f"seed{ns.SEED}" / "models" / "downstream.pkl", "rb"))
        self.CODE_FULL = self.findings(self.down_scores(ns.X[ns.test])[None])[0]

    def clamp(self, smp, rows):
        ns = self.ns
        return smp if ns.MOD != "E1" else np.where(ns.NAT[rows][None], smp, ns.zf(ns.X[rows])[None])

    def down_scores(self, Xraw):
        ns = self.ns
        if ns.MOD in ("E1", "E2"):
            return self.DS["det"].proba(Xraw)
        return self.DS["det"].proba(np.clip(ns.zf(Xraw), -10, 10))

    def down_metrics(self, Pmean, rows):
        ns, D, ds = self.ns, self.ns.D, self.ns.ds
        if ns.MOD == "E1":
            u, Sinc = ds.E1Detector.incident_scores(Pmean, D["inc"][rows])
            lab = D["has_label"][u]
            m = ds.E1Detector.metrics(D["Y_inc"][u][lab], Sinc[lab])
            from sklearn.metrics import average_precision_score
            Y = D["Y_inc"][u][lab]
            prs = [average_precision_score(Y[:, j], Sinc[lab][:, j]) for j in range(Y.shape[1]) if 0 < Y[:, j].sum() < len(Y)]
            return {"macro_roc_auc": m["macro_roc_auc"], "macro_pr_auc": float(np.mean(prs)) if prs else float("nan")}, Sinc
        if ns.MOD == "E2":
            return ds.E2Detector.metrics(D["y"][rows], Pmean), Pmean
        cls = self.DS["det"].m.classes_
        cl_rows = ns.CLOSED[rows]
        pred = cls[Pmean.argmax(1)]
        from sklearn.metrics import f1_score, roc_auc_score
        fam = D["family"][rows]
        conf = Pmean.max(1)
        acc = (pred[cl_rows] == fam[cl_rows])
        bins = np.minimum((conf[cl_rows] * 10).astype(int), 9)
        ece = sum(abs(acc[bins == b].mean() - conf[cl_rows][bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
        osa = roc_auc_score(cl_rows.astype(int), conf) if 0 < cl_rows.sum() < len(cl_rows) else float("nan")
        return {"accuracy": float(acc.mean()), "macro_f1": float(f1_score(fam[cl_rows], pred[cl_rows], average="macro")),
                "ece": float(ece), "open_set_auroc": float(osa)}, Pmean

    def findings(self, Pk):
        ns = self.ns
        if ns.MOD == "E1":
            thr = np.array(self.DS["thr"])
            B = (Pk >= thr).astype(np.int64)
            return (B * (2 ** np.arange(B.shape[-1]))).sum(-1)
        if ns.MOD == "E2":
            return (Pk >= 0.5).astype(np.int64)
        return Pk.argmax(-1)

    def fir_loss(self, code_rec, code_full, rows):
        ns, D = self.ns, self.ns.D
        if ns.MOD == "E1":
            T = len(self.DS["thr"])
            bits = lambda c: (c[:, None] >> np.arange(T)) & 1
            rec, full = bits(code_rec), bits(code_full)
            truth = D["Y_inc"][D["inc"][rows]]
            ins = rec & (1 - full) & (1 - truth)
            return ins.any(1).astype(int), int(ins.sum()), int(rec.sum())
        if ns.MOD == "E2":
            ins = (code_rec == 1) & (code_full == 0) & (D["y"][rows] == 0)
            return ins.astype(int), int(ins.sum()), int((code_rec == 1).sum())
        cls = self.DS["det"].m.classes_
        pr, pf, tr = cls[code_rec], cls[code_full], D["family"][rows]
        ok = ns.CLOSED[rows]
        ins = ok & (pr != pf) & (pr != tr)
        return ins.astype(int), int(ins.sum()), int(ok.sum())


def unit_sums(ns, samples, Z, scored, rows):
    med = np.median(samples, 0)
    e = np.where(scored, med - Z, 0.0)
    Kk = samples.shape[0]
    Ss = np.sort(samples, 0)
    w = (2 * np.arange(1, Kk + 1) - Kk - 1)[:, None, None]
    cr = np.abs(samples - Z[None]).mean(0) - (2 * (w * Ss).sum(0)) / (Kk * Kk) * 0.5
    cr = np.where(scored, cr, 0.0)
    u = ns.D["inc"][rows] if ns.MOD == "E1" else rows
    uu, inv = np.unique(u, return_inverse=True)
    agg = lambda v: np.bincount(inv, weights=v.sum(1), minlength=len(uu))
    return {"units": uu, "sse": agg(e ** 2), "sae": agg(np.abs(e)), "crps": agg(cr), "n": agg(scored.astype(float))}


def raw_cov(samples, Z, scored):
    q = np.quantile(samples, [0.05, 0.95], axis=0)
    inside = (Z >= q[0]) & (Z <= q[1])
    return float(inside[scored].mean()), float((q[1] - q[0])[scored].mean())


def merge_obs(smp, xz, obs):
    """Observed cells are never altered: acquired evidence is copied into every sample (as in models.merge)."""
    return np.where(obs[None], xz[None], smp).astype(np.float32)


def evaluate_samples(ns, dsm, smp, xz, obs, Z, scored, K=10, S_MIN=0.8):
    """Metrics of one method on one setting, exactly as s5_main.evaluate_rows computes them for a sampled method."""
    ev, rows = ns.ev, ns.test
    if smp.shape[0] != K:
        smp = np.repeat(smp[:1], K, 0)
    smp = dsm.clamp(merge_obs(smp, xz, obs), rows)
    r = {**ev.point_errors(np.median(smp, 0), Z, scored), "crps": ev.crps(smp, Z, scored)}
    r["raw90_coverage"], r["raw90_width"] = raw_cov(smp, Z, scored)
    us = unit_sums(ns, smp, Z, scored, rows)
    arrays = {k_: us[k_] for k_ in ("units", "sse", "sae", "crps", "n")}
    Pk = np.stack([dsm.down_scores(ns.rawf(smp[k])) for k in range(K)])
    mets, unit_out = dsm.down_metrics(Pk.mean(0), rows)
    r["down"] = mets
    arrays["down"] = unit_out
    codes = dsm.findings(Pk)
    mode, stab = ev.stability(codes)
    loss, ins, tot = dsm.fir_loss(mode, dsm.CODE_FULL, rows)
    r["fir"] = ins / max(1, tot)
    r["stability_mean"] = float(stab.mean())
    r["share_stable"] = float((stab >= S_MIN).mean())
    return r, arrays, smp
