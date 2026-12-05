# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S5 extra experiments on the trained main models (resumable, one JSON per experiment):
#   gap      gap and tamper detection per technique (E1 windows, E2 and E3 records), D1 and D3 replays (Fig. 9a)
#   mia      memorisation: membership-inference AUC and distance to the closest training record (Fig. 10b)
#   ledger   ledger overhead and tamper-detection trials (Fig. 10a)
#   cost     sampling cost and accuracy against S and K (Fig. 10d; ablation A5)
#   depend   share of each finding's attribution that rests on inferred cells (Fig. 10c)
#   cond     conditioning ablations: other channels, event types, plugins or groups hidden at inference (P3)
#   firk     false-insertion rate against the number of samples K (E1 and E3; Fig. 9d)
# Usage: python3 -I s5_extras.py <src_dir> <proc_dir> <runs_dir> <E1|E2|E3> <seed> <experiment>
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import data, evaluate as ev, masks, models  # noqa: E402
from evidencediff_mal.ledger import Ledger, merkle_root  # noqa: E402

proc, runs, MOD, SEED, EXP = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6]
out = runs / MOD / "main" / f"seed{SEED}"
dest = runs / "extras" / f"{EXP}_{MOD}_seed{SEED}.json"
dest.parent.mkdir(parents=True, exist_ok=True)
if dest.exists():
    sys.exit(0)
T0 = time.time()
K, S = 10, 50
D = {"E1": data.load_e1, "E2": data.load_e2, "E3": data.load_e3}[MOD](proc)
X, mu, sd, NAT = D["X"], D["mu"], D["sd"], D["native"]
zf = lambda a: ((a - mu) / sd).astype(np.float32)
rawf = lambda z: (z * sd + mu).astype(np.float32)
lo_z, hi_z = zf(D["lo"][None])[0], zf(D["hi"][None])[0]
SP = {k: v for k, v in np.load(runs / MOD / "split.npz").items()}
fit, cal, within, test = SP["fit"], SP["cal"], SP["within"], SP["test"]
CFG = {"E1": dict(h=512, n_ctx=4), "E2": dict(h=256, n_ctx=0), "E3": dict(h=512, n_ctx=0)}[MOD]
rng = np.random.default_rng([SEED, 4242, int(hashlib.sha256(EXP.encode()).hexdigest(), 16) % 1000])   # reproducible
nbf = (lambda rows: models.neighbours(D["inc"][rows])) if MOD == "E1" else (lambda rows: None)
FX = (lambda rows: {"fixed": ~NAT[rows], "x_fixed": zf(X[rows])}) if MOD == "E1" else (lambda rows: {})
clampx = lambda smp, rows: smp if MOD != "E1" else np.where(NAT[rows][None], smp, zf(X[rows])[None])
fname = lambda f: f if isinstance(f, str) else f"{f[0]}/{f[1]}"
TECH = {"E1": masks.E1_TECHNIQUES, "E2": [(t, "tamper") for t in masks.E2_TECHNIQUES],
        "E3": [(t, "tamper") for t in masks.E3_TECHNIQUES]}[MOD]


def apply(fam, rows, rate, Xs=None, spec=None):
    name, kw = (fam, {}) if isinstance(fam, str) else (fam[0], {"variant": fam[1]})
    return masks.make(MOD, name, X[rows] if Xs is None else Xs, rate, rng, spec or data.spec_of(D, rows), **kw)


def load_P():
    P = models.EvidenceDiff(X.shape[1], n_ctx=CFG["n_ctx"], h=CFG["h"], seed=SEED, lo=lo_z, hi=hi_z)
    P.load(out / "models" / "P.pt")
    if MOD == "E3":                                                  # discrete-support output layer (S5 decision)
        P.set_support(zf(X[fit]), 20)
    return P


res = {"modality": MOD, "seed": SEED, "experiment": EXP}

# ------------------------------------------------------------------------------------------------ gap and tamper
if EXP == "gap":
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    cols = D["cols"] if MOD == "E1" else None

    def e1_features(xseen, rows, inc):
        """Window features an investigator can compute from what survived: the window, per-channel totals, the
        neighbouring windows' totals, the incident's median channel totals, relative position and marker flags."""
        chans = ("sysmon", "security", "powershell", "system")
        cnt = np.array([c[1] == "count" for c in cols])
        tot = np.stack([np.expm1(np.clip(xseen[:, (D["channel"] == c) & cnt], 0, None)).sum(1) for c in chans], 1)
        prev, nxt, med, pos = np.zeros_like(tot), np.zeros_like(tot), np.zeros_like(tot), np.zeros(len(rows))
        mk = np.zeros((len(rows), 2))
        i1102 = [j for j, c in enumerate(cols) if c[0] == "security" and str(c[2]) == "1102"]
        i104 = [j for j, c in enumerate(cols) if c[0] == "system" and str(c[2]) == "104"]
        for k in np.unique(inc):
            r = np.where(inc == k)[0]
            prev[r[1:]], nxt[r[:-1]] = tot[r[:-1]], tot[r[1:]]
            med[r] = np.median(tot[r], 0)
            pos[r] = np.arange(len(r)) / max(1, len(r) - 1)
            mk[r, 0] = (xseen[r][:, i1102] > 0).any()
            mk[r, 1] = (xseen[r][:, i104] > 0).any()
        return np.concatenate([xseen, np.log1p(tot), np.log1p(prev), np.log1p(nxt), np.log1p(med),
                               np.log1p(tot) - np.log1p(med), pos[:, None], mk], 1)

    def degraded(fam, rows, rate):
        xt, obs, tam, _ = apply(fam, rows, rate)
        seen = np.where(obs | tam, np.nan_to_num(xt), 0.0) if MOD == "E1" else np.where(obs | tam, np.nan_to_num(xt), np.nan)
        lab = ((~obs & NAT[rows]) | tam).any(1).astype(int)
        return seen, lab

    if MOD == "E1":
        Xtr, ytr = [], []
        for _ in range(6):                                              # mixed technique masks plus clean incidents
            fams = TECH + ["none"]
            for k in np.unique(D["inc"][fit]):
                r = fit[D["inc"][fit] == k]
                f = fams[rng.integers(len(fams))]
                if f == "none":
                    seen, lab = X[r], np.zeros(len(r), dtype=int)
                else:
                    seen, lab = degraded(f, r, rng.uniform(0.1, 0.9))
                Xtr.append(e1_features(seen, r, D["inc"][r]))
                ytr.append(lab)
        Xtr, ytr = np.concatenate(Xtr), np.concatenate(ytr)
    else:
        Xtr, ytr = [], []
        for f in TECH:
            seen, lab = degraded(f, fit, 0.5)
            Xtr.append(seen)
            ytr.append(lab)
        Xtr, ytr = np.concatenate(Xtr), np.concatenate(ytr)
    detg = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=SEED, n_jobs=2, verbose=-1).fit(Xtr, ytr)
    res["train_rows"], res["train_positive_share"] = int(len(ytr)), float(ytr.mean())
    res["per_technique"] = {}
    for f in TECH:
        seen, lab = degraded(f, test, 0.5)
        F = e1_features(seen, test, D["inc"][test]) if MOD == "E1" else seen
        s = detg.predict_proba(F)[:, 1]
        if 0 < lab.sum() < len(lab):
            from sklearn.metrics import roc_curve
            fpr, tpr, _ = roc_curve(lab, s)
            res["per_technique"][fname(f)] = {"roc_auc": float(roc_auc_score(lab, s)), "positive_share": float(lab.mean()),
                                              "roc": [np.interp(np.linspace(0, 1, 51), fpr, tpr).round(4).tolist()]}
    if MOD == "E1":                                                     # real replays: destroyed windows as positives
        reps = []
        for r in D["replays"]:
            rows = r["inc_rows"]
            obs = NAT[rows].copy()
            loc = np.searchsorted(rows, r["rows_global"])
            obs[np.ix_(loc, np.where(D["channel"] == r["channel"])[0])] = False
            seen = np.where(obs, X[rows], 0.0)
            lab = np.zeros(len(rows), dtype=int)
            lab[loc] = 1
            s = detg.predict_proba(e1_features(seen, rows, D["inc"][rows]))[:, 1]
            reps.append({"incident": r["descriptor"].split("/")[-1], "technique": r["technique"], "status": r["status"],
                         "roc_auc": float(roc_auc_score(lab, s)) if 0 < lab.sum() < len(lab) else None,
                         "mean_score_destroyed": float(s[lab == 1].mean()), "mean_score_kept": float(s[lab == 0].mean()) if (lab == 0).any() else None})
        res["replays"] = reps

# ------------------------------------------------------------------------------------------------ memorisation
if EXP == "mia":
    import torch
    from sklearn.metrics import roc_auc_score
    P = load_P()
    deep = {k: torch.load(out / "models" / f"{k}.pt", weights_only=False) for k in ("DAE", "GAIN", "MIWAE")}
    cl = pickle.load(open(out / "models" / "classical.pkl", "rb"))
    n = {"E1": 1000, "E2": 1000, "E3": 200}[MOD]
    mem = np.sort(rng.choice(fit, min(n, len(fit)), replace=False))
    non = np.sort(rng.choice(within, min(n, len(within)), replace=False))
    if MOD == "E1":                                                     # keep whole incidents for the context
        mem = fit[np.isin(D["inc"][fit], rng.choice(np.unique(D["inc"][fit]), 40, replace=False))]
        mem = mem[:2000]
        non = within
    res["members"], res["non_members"] = int(len(mem)), int(len(non))

    def per_unit_err(name, rows):
        xt, obs, _, ty = apply("mcar_cell", rows, 0.5)
        Z = zf(X[rows])
        sc = ~obs & NAT[rows]
        if name == "EvidenceDiff-Mal":
            smp = P.sample(zf(xt), obs, np.full(len(rows), ty), K=K, S=S, nb=nbf(rows), seed=SEED + 5, **FX(rows))
        elif name in deep:
            smp = deep[name].sample(zf(xt), obs, K=K, seed=SEED + 5)
        else:
            smp = cl["knn"].sample(zf(xt), obs, K=1)
        med = np.median(clampx(smp, rows), 0)
        e = np.where(sc, (med - Z) ** 2, 0).sum(1) / np.maximum(1, sc.sum(1))
        return e, med
    res["methods"] = {}
    for name in ("EvidenceDiff-Mal", "DAE", "GAIN", "MIWAE", "kNN"):
        e_m, _ = per_unit_err(name, mem)
        e_n, med_n = per_unit_err(name, non)
        y = np.r_[np.ones(len(e_m)), np.zeros(len(e_n))]
        auc = roc_auc_score(y, -np.r_[e_m, e_n])
        # distance to the closest training record: reconstruction of non-members versus the true non-member records
        Zf = zf(X[fit[:: max(1, len(fit) // 3000)]])
        def dcr(A):
            dmin = np.full(len(A), np.inf)
            for b in range(0, len(Zf), 1000):
                dd = ((A[:, None, :] - Zf[None, b:b + 1000, :]) ** 2).sum(-1) if A.shape[1] < 300 else \
                     (A ** 2).sum(1)[:, None] + (Zf[b:b + 1000] ** 2).sum(1)[None] - 2 * A @ Zf[b:b + 1000].T
                dmin = np.minimum(dmin, dd.min(1))
            return np.sqrt(np.maximum(dmin, 0))
        sub = np.arange(min(500, len(non)))
        d_rec, d_true = dcr(np.clip(med_n[sub], -10, 10)), dcr(np.clip(zf(X[non][sub]), -10, 10))
        res["methods"][name] = {"mia_auc": float(auc), "mia_advantage": float(2 * abs(auc - 0.5)),
                                "dcr_ratio_median": float(np.median(d_rec / np.maximum(d_true, 1e-6))),
                                "dcr_reconstruction_median": float(np.median(d_rec)), "dcr_true_median": float(np.median(d_true))}

# ------------------------------------------------------------------------------------------------ ledger overhead
if EXP == "ledger":
    import os
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    led = Ledger(tmp / "l.jsonl", tmp / "k.pem", study="bench", W=1024)
    smp = rng.standard_normal((K, 1, X.shape[1])).astype(np.float32)
    N = 10240
    t = time.time()
    for i in range(N):
        h = hashlib.sha256(smp.tobytes() + i.to_bytes(8, "big")).hexdigest()
        led.append("reconstruct", evidence=f"bench/{i}", records=1, label="inferred", samples_sha256=h,
                   model_sha256="0" * 64, seed=i, mask_sha256=h, K=K, S=S)
    t_app = time.time() - t
    led.close_batch()
    size = os.path.getsize(tmp / "l.jsonl")
    lines = [json.loads(x) for x in (tmp / "l.jsonl").read_text().splitlines()]
    t = time.time()
    prev = hashlib.sha256(b"bench ledger v1").digest()
    batch, ok = [], True
    for rec in lines:
        if rec["kind"] == "entry":
            raw = json.dumps(rec["body"], sort_keys=True, separators=(",", ":")).encode()
            prev = hashlib.sha256(raw + prev).digest()
            ok &= prev.hex() == rec["h"]
            batch.append(prev)
        else:
            ok &= merkle_root(batch).hex() == rec["root"]
            batch = []
    t_ver = time.time() - t

    def verify(ls):
        prev = hashlib.sha256(b"bench ledger v1").digest()
        batch = []
        for rec in ls:
            if rec["kind"] == "entry":
                raw = json.dumps(rec["body"], sort_keys=True, separators=(",", ":")).encode()
                prev = hashlib.sha256(raw + prev).digest()
                if prev.hex() != rec["h"]:
                    return False
                batch.append(prev)
            else:
                if merkle_root(batch).hex() != rec["root"]:
                    return False
                batch = []
        return lines[-1]["root"] == ls[-1].get("root") if ls and ls[-1]["kind"] == "root" else False   # pinned final root
    import copy
    trials = {"altered digest": 0, "deleted entry": 0, "swapped entries": 0, "relabel inferred as observed": 0, "truncated tail": 0}
    ent = [i for i, r in enumerate(lines) if r["kind"] == "entry"]
    for tname in trials:
        det_ = 0
        for _ in range(200):
            L2 = copy.deepcopy(lines)
            i = int(rng.choice(ent[1:-1]))
            if tname == "altered digest":
                L2[i]["body"]["samples_sha256"] = hashlib.sha256(os.urandom(8)).hexdigest()
            elif tname == "deleted entry":
                del L2[i]
            elif tname == "swapped entries":
                j = i + 1 if L2[i + 1]["kind"] == "entry" else i - 1
                L2[i], L2[j] = L2[j], L2[i]
            elif tname == "relabel inferred as observed":
                L2[i]["body"]["label"] = "observed"
            else:
                L2 = L2[:i]
            det_ += not verify(L2)
        trials[tname] = det_ / 200
    res.update({"entries": N, "append_ms_per_1000": 1000 * t_app / N * 1000, "bytes_per_entry": size / N,
                "verify_ms_per_1000": 1000 * t_ver / N * 1000, "chain_ok": bool(ok), "tamper_detection_rate": trials,
                "note": "final Merkle root pinned in the report; Ed25519 signing with a local key"})

# ------------------------------------------------------------------------------------------------ cost and K, S
if EXP == "cost":
    P = load_P()
    rows = test[:500] if MOD != "E3" else test[:150]
    if MOD == "E1":
        rows = test[np.isin(D["inc"][test], np.unique(D["inc"][test])[:15])]
    xt, obs, _, ty = apply("mcar_cell", rows, 0.5)
    Z = zf(X[rows])
    sc = ~obs & NAT[rows]
    grid = []
    for S_ in (5, 10, 20, 50):
        for K_ in (1, 2, 5, 10):
            t = time.time()
            smp = P.sample(zf(xt), obs, np.full(len(rows), ty), K=K_, S=S_, nb=nbf(rows), seed=SEED + 11, **FX(rows))
            el = time.time() - t
            grid.append({"S": S_, "K": K_, "ms_per_record": 1000 * el / len(rows), "nrmse": ev.point_errors(np.median(smp, 0), Z, sc)["nrmse"],
                         "crps": ev.crps(smp, Z, sc) if K_ > 1 else float("nan")})
    res["grid"] = grid
    res["records"] = int(len(rows))
    res["train_log"] = json.loads((out / "train_log.json").read_text())
    res["fit_rows"] = int(len(fit))

# ------------------------------------------------------------------------------------------------ dependence
if EXP == "depend":
    P = load_P()
    DS = pickle.load(open(out / "models" / "downstream.pkl", "rb"))
    res["per_technique"] = {}
    for f in TECH if MOD != "E2" else []:
        f2 = f if MOD == "E1" else (f[0], "missing")
        xt, obs, tam, ty = apply(f2, test, 0.5)
        smp = P.sample(zf(xt), obs, np.full(len(test), ty), K=K, S=S, nb=nbf(test), seed=SEED + 21, **FX(test))
        med = rawf(np.median(clampx(smp, test), 0))
        inf_ = ~obs & NAT[test]
        if MOD == "E1":
            shares = []
            for j, m in enumerate(DS["det"].ms):
                if not DS["det"].ok[j]:
                    continue
                pj = m.predict_proba(med)[:, 1]
                fnd = pj >= DS["thr"][j]
                if fnd.sum() == 0:
                    continue
                C = m.predict(med[fnd], pred_contrib=True)[:, :-1]
                a = np.abs(C)
                shares.append((a * inf_[fnd]).sum(1) / np.maximum(a.sum(1), 1e-12))
            sh = np.concatenate(shares) if shares else np.array([])
        else:
            Zm = np.clip(zf(med), -10, 10)
            Pm = DS["det"].proba(Zm)
            c = Pm.argmax(1)
            W = DS["det"].m.coef_[c]
            contrib = np.abs(W * (Zm - np.clip(zf(X[fit]), -10, 10).mean(0)))
            sh = (contrib * inf_).sum(1) / np.maximum(contrib.sum(1), 1e-12)
            sh = sh[inf_.any(1)]
        res["per_technique"][fname(f2)] = {"findings": int(len(sh)), "dependence_mean": float(sh.mean()) if len(sh) else float("nan"),
                                           "dependence_quartiles": np.quantile(sh, [0.25, 0.5, 0.75]).tolist() if len(sh) else [],
                                           "inferred_cell_share": float(inf_.sum() / max(1, NAT[test].sum()))}

# ------------------------------------------------------------------------------------------------ conditioning ablations
if EXP == "cond":
    P = load_P()
    res["settings"] = {}
    plan = {"E1": [("mcar_group", "other event types and channels hidden"), ("T1685.005", "other channels hidden"),
                   ("T1685.001", "other channels hidden")],
            "E2": [("mcar_group", "other plugin groups hidden")], "E3": [("mcar_group", "other feature groups hidden")]}[MOD]
    for fam, what in plan:
        rows = test
        if MOD == "E1" and fam != "mcar_group":                         # multi-channel incidents only
            multi = [k for k in np.unique(D["inc"][test]) if len(D["incidents"][k]["channels_collected"]) >= 2]
            rows = test[np.isin(D["inc"][test], multi)]
            if len(rows) == 0:
                continue
        xt, obs, _, ty = apply(fam, rows, 0.5)
        Z = zf(X[rows])
        sc = ~obs & NAT[rows]
        full = P.sample(zf(xt), obs, np.full(len(rows), ty), K=K, S=S, nb=nbf(rows), seed=SEED + 31, **FX(rows))
        if MOD == "E1" and fam != "mcar_group":
            lost = D["channel"][None, :] == np.array([D["channel"][np.where(sc[i])[0][0]] if sc[i].any() else "" for i in range(len(rows))])[:, None]
            hid = obs & ~lost                                           # keep only the lost channel's own cells
        else:
            g = D["groups"]
            hid = obs.copy()
            for i in range(len(rows)):
                miss_g = np.unique(g[sc[i]])
                hid[i] = obs[i] & np.isin(g, miss_g)                    # keep only cells of the lost groups
        obs_h = obs & hid
        red = P.sample(zf(np.where(obs_h, xt, np.nan)), obs_h, np.full(len(rows), ty), K=K, S=S,
                       nb=None if MOD != "E1" else nbf(rows), seed=SEED + 31, **FX(rows))
        res["settings"][f"{fam}@0.5"] = {"hidden": what, "rows": int(len(rows)), "scored_cells": int(sc.sum()),
                                         "full": {**ev.point_errors(np.median(full, 0), Z, sc), "crps": ev.crps(full, Z, sc)},
                                         "hidden_context": {**ev.point_errors(np.median(red, 0), Z, sc), "crps": ev.crps(red, Z, sc)}}

# ------------------------------------------------------------------------------------------------ FIR against K
if EXP == "firk" and MOD in ("E1", "E3"):
    P = load_P()
    DSm = pickle.load(open(out / "models" / "downstream.pkl", "rb"))
    fams = {"E1": ["T1685.005", "T1685.001", "T1685"], "E3": [("T1027.002", "missing"), ("T1027", "missing")]}[MOD]
    res["by_K"] = {}
    for f in fams:
        xt, obs, tam, ty = apply(f, test, 0.5)
        smp = clampx(P.sample(zf(xt), obs, np.full(len(test), ty), K=K, S=S, nb=nbf(test), seed=SEED + 41, **FX(test)), test)
        out_k = {}
        if MOD == "E1":
            Pk = np.stack([DSm["det"].proba(rawf(smp[k])) for k in range(K)])
            thr = np.array(DSm["thr"])
            full = DSm["det"].proba(X[test]) >= thr
            truth = D["Y_inc"][D["inc"][test]].astype(bool)
            for K_ in (1, 2, 5, 10):
                rec = Pk[:K_].mean(0) >= thr                             # finding from the mean probability of K_ samples
                ins = rec & ~full & ~truth
                out_k[str(K_)] = {"fir": float(ins.sum() / max(1, rec.sum())), "findings": int(rec.sum())}
        else:
            cls = DSm["det"].m.classes_
            Pk = np.stack([DSm["det"].proba(np.clip(zf(rawf(smp[k])), -10, 10)) for k in range(K)])
            closed_t = np.isin(test, SP["closed"])
            pf = cls[DSm["det"].proba(np.clip(zf(X[test]), -10, 10)).argmax(1)]
            tr = D["family"][test]
            for K_ in (1, 2, 5, 10):
                pr = cls[Pk[:K_].mean(0).argmax(1)]
                ins = closed_t & (pr != pf) & (pr != tr)
                out_k[str(K_)] = {"fir": float(ins.sum() / max(1, closed_t.sum())), "findings": int(closed_t.sum())}
        res["by_K"][fname(f)] = out_k

res["seconds"] = round(time.time() - T0, 1)
dest.write_text(json.dumps(res, indent=1, default=float))
print(f"{EXP} {MOD} seed {SEED} done in {res['seconds']} s")
