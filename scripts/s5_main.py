# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S5: one modality, one seed, one variant — train every reconstructor on mixed masks, then evaluate every
# method on every mask setting of the test period. Resumable: models and each setting's results are written to
# disk as soon as they exist and are skipped when present.
#   variant main      every tier (R0, R1, R2, EvidenceDiff-Mal) on the full grid; conformal, abstention, replays, D3
#   variant notype    EvidenceDiff-Mal trained without the mask-type embedding (ablation)
#   variant noctx     E1 only: EvidenceDiff-Mal without neighbouring windows (ablation)
#   variant heldout   EvidenceDiff-Mal trained without one technique family, tested on it (robustness)
#   variant eps       EvidenceDiff-Mal with eps-prediction instead of v-prediction (ablation)
# Usage: python3 -I s5_main.py <src_dir> <proc_dir> <runs_dir> <E1|E2|E3> <seed> <variant> [budget_s]
import hashlib
import json
import math
import pickle
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import data, downstream as ds, evaluate as ev, masks, models  # noqa: E402
from evidencediff_mal.ledger import Ledger  # noqa: E402

proc, runs, MOD, SEED, VAR = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6]
BUDGET = float(sys.argv[7]) if len(sys.argv) > 7 else 1e9
SMOKE = len(sys.argv) > 8 and sys.argv[8] == "smoke"
T0 = time.time()
K, S, ALPHA, PHI, DELTA, GAMMA, S_MIN = 10, 50, 0.10, 0.05, 0.10, 0.01, 0.8
N_CONF_SEEDS = 3                                   # conformal, abstention and within-period runs on seeds 0-2
HELDOUT = {"E1": "T1685.005", "E2": ("T1014", "missing"), "E3": ("T1027.002", "missing")}
CFG = {"E1": dict(h=512, n_ctx=4, batch=512, ep_P=150, ep_dae=60, ep_gain=60, ep_miwae=20, n_iw=10, pool=25, cap=40),
       "E2": dict(h=256, n_ctx=0, batch=512, ep_P=300, ep_dae=60, ep_gain=60, ep_miwae=20, n_iw=10, pool=25,
                  n_test=2000, n_cal=1000, n_within=1000),
       "E3": dict(h=512, n_ctx=0, batch=128, ep_P=100, ep_dae=60, ep_gain=60, ep_miwae=15, n_iw=5, pool=15,
                  n_open=130, n_cal=200, n_within=200)}[MOD]
if VAR == "noctx":
    CFG["n_ctx"] = 0
if SMOKE:                                                           # harness test: tiny budgets
    CFG.update(ep_P=2, ep_dae=2, ep_gain=2, ep_miwae=2, pool=2)
D = {"E1": data.load_e1, "E2": data.load_e2, "E3": data.load_e3}[MOD](proc)
X, mu, sd, NAT = D["X"], D["mu"], D["sd"], D["native"]
zf = lambda a: ((a - mu) / sd).astype(np.float32)
rawf = lambda z: (z * sd + mu).astype(np.float32)
lo_z, hi_z = zf(D["lo"][None])[0], zf(D["hi"][None])[0]
GROUP_ID = np.unique(D["groups"], return_inverse=True)[1]
out = runs / MOD / VAR / f"seed{SEED}"
(out / "models").mkdir(parents=True, exist_ok=True)
(out / "results").mkdir(parents=True, exist_ok=True)
log = lambda *a: print(f"[{MOD}/{VAR}/s{SEED} {time.time() - T0:6.0f}s]", *a, flush=True)


def over_budget():
    return time.time() - T0 > BUDGET


# ---------------------------------------------------------------------------------------- 1. fixed split (all seeds)
def make_split():
    rng = np.random.default_rng(20261129)
    sp = {}
    if MOD == "E1":
        incs = D["incidents"]
        tr = [k for k, i in enumerate(incs) if i["split"] == "train" and not i["is_replay"]]
        te = [k for k, i in enumerate(incs) if i["split"] == "test" and not i["is_replay"]]
        part = {"fit": [], "cal": [], "within": []}
        for y in sorted({incs[k]["year"] for k in tr}):
            ks = rng.permutation([k for k in tr if incs[k]["year"] == y])
            a, b = int(round(0.70 * len(ks))), int(round(0.85 * len(ks)))
            part["fit"] += ks[:a].tolist(); part["cal"] += ks[a:b].tolist(); part["within"] += ks[b:].tolist()
        inc = D["inc"]

        def capped(ks):
            rows = []
            for k in sorted(ks):
                r = np.where(inc == k)[0]
                if len(r) > CFG["cap"]:
                    s0 = rng.integers(0, len(r) - CFG["cap"] + 1)
                    r = r[s0:s0 + CFG["cap"]]
                rows.append(r)
            return np.concatenate(rows)
        sp["fit"] = np.where(np.isin(inc, part["fit"]))[0]
        sp["cal"], sp["within"], sp["test"] = capped(part["cal"]), capped(part["within"]), capped(te)
    elif MOD == "E2":
        tr = np.where(D["train"])[0]
        g = np.where(D["y"][tr] == 1, D["sample"][tr], tr.astype(str))
        ug = rng.permutation(np.unique(g))
        a, b = int(0.70 * len(ug)), int(0.85 * len(ug))
        gs = {"fit": set(ug[:a]), "cal": set(ug[a:b]), "within": set(ug[b:])}
        for k in ("fit", "cal", "within"):
            sp[k] = tr[np.array([x in gs[k] for x in g])]
        strat = lambda rows, n: np.sort(np.concatenate([rng.choice(rows[(D["year"][rows] * 10 + D["y"][rows]) == s],
                 max(1, int(round(n * ((D["year"][rows] * 10 + D["y"][rows]) == s).mean()))), replace=False)
                 for s in np.unique(D["year"][rows] * 10 + D["y"][rows])]))
        sp["cal"], sp["within"] = strat(sp["cal"], CFG["n_cal"]), strat(sp["within"], CFG["n_within"])
        sp["test"] = strat(np.where(D["test"])[0], CFG["n_test"])
    else:
        tr = rng.permutation(np.where(D["train"])[0])
        a, b = int(0.70 * len(tr)), int(0.85 * len(tr))
        sp["fit"], sp["cal"], sp["within"] = np.sort(tr[:a]), np.sort(tr[a:b])[:CFG["n_cal"]], np.sort(tr[b:])[:CFG["n_within"]]
        fam = D["family"]
        cnt = {f: int((fam[sp["fit"]] == f).sum()) for f in np.unique(fam[sp["fit"]])}
        closed = np.array([cnt.get(f, 0) >= 5 for f in fam])
        te = np.where(D["test"])[0]
        sp["test"] = np.sort(np.concatenate([te[closed[te]], rng.choice(te[~closed[te]], CFG["n_open"], replace=False)]))
        sp["closed"] = np.where(closed)[0]
    return sp


spf = runs / MOD / "split.npz"
if not spf.exists():
    spf.parent.mkdir(parents=True, exist_ok=True)
    np.savez(spf, **make_split())
SP = {k: v for k, v in np.load(spf).items()}
fit, cal, within, test = SP["fit"], SP["cal"], SP["within"], SP["test"]
CLOSED = np.zeros(len(X), dtype=bool)
if MOD == "E3":
    CLOSED[SP["closed"]] = True

# ---------------------------------------------------------------------------------------- 2. mask families
GEN = ["mcar_cell", "mcar_group", "mar_group", "mnar_cell", "mnar_group"]
TECH = {"E1": masks.E1_TECHNIQUES, "E2": [(t, v) for t in masks.E2_TECHNIQUES for v in ("tamper", "missing")],
        "E3": [(t, v) for t in masks.E3_TECHNIQUES for v in ("tamper", "missing")]}[MOD]
TRAIN_FAMS = GEN + (["mcar_window"] if MOD == "E1" else []) + TECH
if VAR == "heldout":
    TRAIN_FAMS = [f for f in TRAIN_FAMS if f != HELDOUT[MOD]]
fname = lambda f: f if isinstance(f, str) else f"{f[0]}/{f[1]}"
SWEEP = {"E1": ["mcar_cell", "mar_group", "mnar_cell", "T1685.005"],
         "E2": ["mcar_cell", "mar_group", "mnar_cell", ("T1014", "missing")],
         "E3": ["mcar_cell", "mar_group", "mnar_cell", ("T1027.002", "missing")]}[MOD]
REST = [f for f in GEN + (["mcar_window"] if MOD == "E1" else []) + TECH if f not in SWEEP]
RATES5, RATES3 = (0.1, 0.3, 0.5, 0.7, 0.9), (0.1, 0.5, 0.9)
SETTINGS = [(f, r) for f in SWEEP for r in (RATES5 if f in (SWEEP[0], SWEEP[3]) else RATES3)] + [(f, 0.5) for f in REST]
if VAR != "main":                                                   # ablations: every family at 50%
    SETTINGS = [(f, 0.5) for f in SWEEP + REST]
if VAR == "heldout":
    SETTINGS = [(HELDOUT[MOD], r) for r in (0.1, 0.3, 0.5, 0.7, 0.9)] + [(f, 0.5) for f in ("mcar_cell", "mnar_cell")]
if SMOKE:
    SETTINGS = SETTINGS[:1] + [s_ for s_ in SETTINGS if not isinstance(s_[0], str) or s_[0].startswith("T")][-1:]


def apply(fam, rows, rate, rng, Xs=None):
    name, kw = (fam, {}) if isinstance(fam, str) else (fam[0], {"variant": fam[1]})
    return masks.make(MOD, name, X[rows] if Xs is None else Xs, rate, rng, data.spec_of(D, rows), **kw)


def mask_pool(n_sets, rng):
    """Training masks: per set, a random family and rate (0.1-0.9) per incident (E1) or per 256 records."""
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


# ---------------------------------------------------------------------------------------- 3. training
d = X.shape[1]
Zfit = zf(X[fit])
nb = (lambda rows: models.neighbours(D["inc"][rows])) if (MOD == "E1" and CFG["n_ctx"] > 0) else (lambda rows: None)
P = models.EvidenceDiff(d, n_ctx=CFG["n_ctx"], h=CFG["h"], seed=SEED, lo=lo_z, hi=hi_z,
                        p_unknown_type=1.0 if VAR == "notype" else 0.2, param="eps" if VAR == "eps" else "v")
mdir = out / "models"
train_log = {}
need_deep = VAR == "main" and not all((mdir / f"{k}.pt").exists() for k in ("DAE", "GAIN", "MIWAE", "not-MIWAE"))
if not (mdir / "P.pt").exists() or need_deep:
    rng_t = np.random.default_rng([SEED, 1])
    train_log = json.loads((out / "train_log.json").read_text()) if (out / "train_log.json").exists() else {}
    train_P = not (mdir / "P.pt").exists()
    t = time.time()
    pool = mask_pool(CFG["pool"], rng_t)
    train_log["mask_pool_s"] = round(time.time() - t, 1)
    deep = {}
    if need_deep:
        deep = {"DAE": (models.DAE(d, h=CFG["h"], seed=SEED), CFG["ep_dae"]),
                "GAIN": (models.GAIN(d, h=min(CFG["h"], 256), seed=SEED), CFG["ep_gain"]),
                "MIWAE": (models.MIWAE(d, h=min(CFG["h"], 256), seed=SEED, n_iw=CFG["n_iw"]), CFG["ep_miwae"]),
                "not-MIWAE": (models.MIWAE(d, h=min(CFG["h"], 256), seed=SEED, n_iw=CFG["n_iw"], self_masking=True), CFG["ep_miwae"])}
    secs = {"EvidenceDiff-Mal": 0.0, **{k: 0.0 for k in deep}}
    nb_fit = nb(fit)
    E = CFG["ep_P"] if train_P else 0
    for ep in range(max([E] + [e for _, e in deep.values()])):
        xin, obs, typ = pool[ep % len(pool)]
        if ep < E:
            P.set_lr(1e-3 * max(0.05, 0.5 * (1 + math.cos(math.pi * ep / E))))
            t = time.time()
            P.train_epoch(Zfit, xin, obs, NAT[fit], typ, nb=nb_fit, batch=CFG["batch"])
            secs["EvidenceDiff-Mal"] += time.time() - t
        for k, (m, e) in deep.items():
            if ep < e:
                t = time.time()
                m.train_epoch(Zfit, xin, obs, NAT[fit], batch=CFG["batch"] if k != "MIWAE" and k != "not-MIWAE" else 256)
                secs[k] += time.time() - t
    train_log.setdefault("train_s", {}).update({k: round(v, 1) for k, v in secs.items() if k != "EvidenceDiff-Mal" or train_P})
    train_log.setdefault("epochs", {}).update({**({"EvidenceDiff-Mal": E} if train_P else {}), **{k: e for k, (_, e) in deep.items()}})
    import torch
    for k, (m, _) in deep.items():
        torch.save(m, mdir / f"{k}.pt")
    if VAR == "main" and not (mdir / "downstream.pkl").exists():     # classical imputers and downstream models
        t = time.time()
        cl = {k: models.Classical(k, seed=SEED).fit(Zfit) for k in ("mean", "median", "knn") +
              (("mice",) if SEED < N_CONF_SEEDS else ()) + (("missforest",) if MOD != "E3" else ())}
        train_log["classical_fit_s"] = round(time.time() - t, 1)
        pickle.dump(cl, open(mdir / "classical.pkl", "wb"))
        t = time.time()
        Xd = np.where(pool[0][1], rawf(pool[0][0]), np.nan)        # degraded training evidence (first mask set)
        if MOD == "E1":
            Yr = D["Y_inc"][D["inc"][fit]]
            det = ds.E1Detector(D["tactics"], seed=SEED).fit(X[fit], Yr)
            Pfit = det.proba(X[fit])
            thr = []
            for j in range(len(D["tactics"])):                     # per-tactic threshold maximising window F1
                best_f1, best_q = -1.0, 0.5
                for q in np.unique(np.quantile(Pfit[:, j], np.linspace(0.5, 0.995, 40))):
                    pr = Pfit[:, j] >= q
                    f1 = 2 * (pr & (Yr[:, j] == 1)).sum() / max(1, pr.sum() + (Yr[:, j] == 1).sum())
                    if f1 > best_f1:
                        best_f1, best_q = f1, float(q)
                thr.append(best_q)
            nat_l = ds.E1Detector(D["tactics"], seed=SEED).fit(np.concatenate([Xd, np.isnan(Xd)], 1), Yr)
            import xgboost as xgb
            nat_x = [xgb.XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, subsample=0.8, n_jobs=2,
                                       random_state=SEED, verbosity=0).fit(np.concatenate([Xd, np.isnan(Xd)], 1), Yr[:, j])
                     if 0 < Yr[:, j].sum() < len(Yr) else None for j in range(len(D["tactics"]))]
            pickle.dump({"det": det, "thr": thr, "native_lgbm": nat_l, "native_xgb": nat_x}, open(mdir / "downstream.pkl", "wb"))
        elif MOD == "E2":
            det = ds.E2Detector(seed=SEED).fit(X[fit], D["y"][fit])
            nat = ds.NativeNaN(seed=SEED).fit(Xd, D["y"][fit])
            pickle.dump({"det": det, "native_lgbm": nat}, open(mdir / "downstream.pkl", "wb"))
        else:
            cf = fit[CLOSED[fit]]
            det = ds.E3Detector(seed=SEED).fit(np.clip(Zfit[CLOSED[fit]], -10, 10), D["family"][cf])
            import lightgbm as lgb
            nat = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=15, min_child_samples=3,
                                     colsample_bytree=0.3, random_state=SEED, n_jobs=2, verbose=-1)
            Xdc = Xd[CLOSED[fit]]
            nat.fit(np.concatenate([Xdc, np.isnan(Xdc)], 1), D["family"][cf])
            from sklearn.linear_model import LogisticRegression          # linear missing-indicator model: boosted
            Zd = np.clip(np.nan_to_num((Xdc - mu) / sd), -10, 10)        # trees cope poorly with ~100 small classes
            nat_lr = LogisticRegression(max_iter=300, C=0.5).fit(np.concatenate([Zd, np.isnan(Xdc)], 1), D["family"][cf])
            pickle.dump({"det": det, "native_lgbm": nat, "native_lr": nat_lr}, open(mdir / "downstream.pkl", "wb"))
        train_log["downstream_fit_s"] = round(time.time() - t, 1)
    if train_P:
        P.save(mdir / "P.pt")                                       # written last: marks training as complete
    else:
        P.load(mdir / "P.pt")
    train_log["params"] = P.n_params()
    import torch as _t
    train_log.setdefault("torch_threads", {})[f"seed{SEED}_{VAR}"] = _t.get_num_threads()
    (out / "train_log.json").write_text(json.dumps(train_log, indent=1))
    log("trained", train_log.get("train_s"))
else:
    P.load(mdir / "P.pt")
if MOD == "E3":                         # discrete-support output layer: chosen on calibration data (s5_support_check.py)
    P.set_support(Zfit, 20)
if over_budget():
    sys.exit(0)

import torch  # noqa: E402
deep = {}
if VAR == "main":
    deep = {k: torch.load(mdir / f"{k}.pt", weights_only=False) for k in ("DAE", "GAIN", "MIWAE", "not-MIWAE")}
    cl = pickle.load(open(mdir / "classical.pkl", "rb"))
    DS = pickle.load(open(mdir / "downstream.pkl", "rb"))
    if MOD == "E1":
        seqm = {"LOCF": models.Sequential("locf", D["inc"]).fit(Zfit), "Linear interpolation": models.Sequential("interp", D["inc"]).fit(Zfit)}

# ---------------------------------------------------------------------------------------- 4. downstream helpers
units_of = lambda rows: D["inc"][rows] if MOD == "E1" else rows
FIXED = (lambda rows: (~NAT[rows], zf(X[rows]))) if MOD == "E1" else (lambda rows: (None, None))


def clamp(smp, rows):
    """Channels that were never acquired keep their zero representation in every reconstruction (all methods)."""
    return smp if MOD != "E1" else np.where(NAT[rows][None], smp, zf(X[rows])[None])


def down_scores(Xraw, rows):
    """Downstream outputs on one (raw) evidence matrix: E1 window tactic probabilities, E2 malicious probability,
    E3 family probabilities."""
    if MOD == "E1":
        return DS["det"].proba(Xraw)
    if MOD == "E2":
        return DS["det"].proba(Xraw)
    return DS["det"].proba(np.clip(zf(Xraw), -10, 10))


def down_metrics(Pmean, rows):
    if MOD == "E1":
        u, Sinc = ds.E1Detector.incident_scores(Pmean, D["inc"][rows])
        lab = D["has_label"][u]
        m = ds.E1Detector.metrics(D["Y_inc"][u][lab], Sinc[lab])
        from sklearn.metrics import average_precision_score
        Y = D["Y_inc"][u][lab]
        prs = [average_precision_score(Y[:, j], Sinc[lab][:, j]) for j in range(Y.shape[1]) if 0 < Y[:, j].sum() < len(Y)]
        return {"macro_roc_auc": m["macro_roc_auc"], "macro_pr_auc": float(np.mean(prs)) if prs else float("nan")}, Sinc
    if MOD == "E2":
        return ds.E2Detector.metrics(D["y"][rows], Pmean), Pmean
    cls = DS["det"].m.classes_
    cl_rows = CLOSED[rows]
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


PRIMARY = {"E1": "macro_roc_auc", "E2": "roc_auc", "E3": "accuracy"}[MOD]


def findings(Pk, rows):
    """Per-sample findings (K x n integer codes) and the record-level finding sets for FIR (equation (15))."""
    if MOD == "E1":
        thr = np.array(DS["thr"])
        B = (Pk >= thr).astype(np.int64)                                  # K x n x T
        return (B * (2 ** np.arange(B.shape[-1]))).sum(-1)               # tactic set as an integer code
    if MOD == "E2":
        return (Pk >= 0.5).astype(np.int64)
    return Pk.argmax(-1)


def fir_loss(code_rec, code_full, rows):
    """Per-unit false insertion (1 if the reconstruction yields a finding absent from both the truth and the
    complete-evidence finding) and the counts for the rate."""
    if MOD == "E1":
        T = len(DS["thr"])
        bits = lambda c: (c[:, None] >> np.arange(T)) & 1
        rec, full = bits(code_rec), bits(code_full)
        truth = D["Y_inc"][D["inc"][rows]]
        ins = rec & (1 - full) & (1 - truth)
        return ins.any(1).astype(int), int(ins.sum()), int(rec.sum())
    if MOD == "E2":
        ins = (code_rec == 1) & (code_full == 0) & (D["y"][rows] == 0)
        return ins.astype(int), int(ins.sum()), int((code_rec == 1).sum())
    cls = DS["det"].m.classes_
    pr, pf, tr = cls[code_rec], cls[code_full], D["family"][rows]
    ok = CLOSED[rows]
    ins = ok & (pr != pf) & (pr != tr)
    return ins.astype(int), int(ins.sum()), int(ok.sum())


def unit_sums(samples, Z, scored, rows):
    """Per-unit (incident or record) sums of squared and absolute error of the median, CRPS and cell counts."""
    med = np.median(samples, 0)
    e = np.where(scored, med - Z, 0.0)
    Kk = samples.shape[0]
    Ss = np.sort(samples, 0)
    w = (2 * np.arange(1, Kk + 1) - Kk - 1)[:, None, None]
    cr = np.abs(samples - Z[None]).mean(0) - (2 * (w * Ss).sum(0)) / (Kk * Kk) * 0.5
    cr = np.where(scored, cr, 0.0)
    u = units_of(rows)
    uu, inv = np.unique(u, return_inverse=True)
    agg = lambda v: np.bincount(inv, weights=v.sum(1), minlength=len(uu))
    return {"units": uu, "sse": agg(e ** 2), "sae": agg(np.abs(e)), "crps": agg(cr), "n": agg(scored.astype(float))}


def raw_cov(samples, Z, scored):
    q = np.quantile(samples, [0.05, 0.95], axis=0)
    inside = (Z >= q[0]) & (Z <= q[1])
    return float(inside[scored].mean()), float((q[1] - q[0])[scored].mean())


ledger = Ledger(out / "ledger.jsonl", proc.parent / "secret" / "ledger_ed25519.pem", study=f"EvidenceDiff-Mal S5 {MOD} {VAR} seed {SEED}")
sha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def methods_for(rows):
    """Reconstructors evaluated on these rows: name -> (sampler, deterministic)."""
    ms = {"EvidenceDiff-Mal": (lambda xz, o, ty, sd_: P.sample(xz, o, ty, K=K, S=S, nb=nb(rows), seed=sd_,
                                                               fixed=FIXED(rows)[0], x_fixed=FIXED(rows)[1]), False)}
    if VAR != "main":
        return ms
    for k, m in deep.items():
        ms[k] = ((lambda m_: lambda xz, o, ty, sd_: m_.sample(xz, o, K=K, seed=sd_))(m), False)
    for k, m in cl.items():
        det_ = k != "mice"
        ms[m.name] = ((lambda m_, dt: lambda xz, o, ty, sd_: m_.sample(xz, o, K=1 if dt else (K if MOD != "E3" else 1)))(m, det_),
                      det_ or MOD == "E3")
    if MOD == "E1":
        for k, m in seqm.items():
            ms[k] = ((lambda m_: lambda xz, o, ty, sd_: m_.sample(xz, o, K=1, rows=rows))(m), True)
    return ms


# ---------------------------------------------------------------------------------------- 5. evaluation per setting
def evaluate_rows(rows, fam, rate, rng, tag, sd_, with_down=True, method_names=None):
    xt, obs, tam, ty = apply(fam, rows, rate, rng)
    Z = zf(X[rows])
    xz = zf(xt)
    scored = ~obs & NAT[rows]
    typ = np.full(len(rows), ty)
    res, arrays, P_samples = {"imposed_share": float(scored.sum() / max(1, NAT[rows].sum())), "tampered_cells": int(tam.sum())}, {}, None
    ms = methods_for(rows)
    if method_names is not None:
        ms = {k: v for k, v in ms.items() if k in method_names}
    for name, (fn, det_) in ms.items():
        t = time.time()
        smp = fn(xz, obs, typ, sd_)
        if smp.shape[0] != K:
            smp = np.repeat(smp[:1], K, 0)
        smp = clamp(smp, rows)
        el = time.time() - t
        r = {**ev.point_errors(np.median(smp, 0), Z, scored), "crps": ev.crps(smp, Z, scored), "seconds": round(el, 2)}
        if not det_:
            r["raw90_coverage"], r["raw90_width"] = raw_cov(smp, Z, scored)
        us = unit_sums(smp, Z, scored, rows)
        arrays[f"{name}|units"] = us["units"]
        for k_ in ("sse", "sae", "crps", "n"):
            arrays[f"{name}|{k_}"] = us[k_]
        if with_down and VAR == "main":
            Pk = np.stack([down_scores(rawf(smp[k]), rows) for k in range(1 if det_ else K)])
            mets, unit_out = down_metrics(Pk.mean(0), rows)
            r["down"] = mets
            arrays[f"{name}|down"] = unit_out
            codes = findings(Pk, rows)
            mode, stab = ev.stability(codes) if codes.shape[0] > 1 else (codes[0], np.ones(codes.shape[1]))
            loss, ins, tot = fir_loss(mode, CODE_FULL[tag], rows)
            r["fir"] = ins / max(1, tot)
            r["stability_mean"] = float(stab.mean())
            r["share_stable"] = float((stab >= S_MIN).mean())
        res[name] = r
        if name == "EvidenceDiff-Mal":
            P_samples = smp
    if with_down and VAR == "main":                                    # floor (zero fill) and native NaN models
        xz0 = np.where(obs, xt, 0.0)
        mets, unit_out = down_metrics(down_scores(xz0, rows), rows)
        res["Floor (zero fill)"] = {"down": mets}
        arrays["Floor (zero fill)|down"] = unit_out
        Xd = np.where(obs, xt, np.nan)
        F = np.concatenate([Xd, np.isnan(Xd)], 1)
        if MOD == "E1":
            for nm, mdl in (("Native-NaN LightGBM", DS["native_lgbm"]), ("Native-NaN XGBoost", None)):
                if mdl is not None:
                    Pn = mdl.proba(F)
                else:
                    Pn = np.stack([m.predict_proba(F)[:, 1] if m is not None else np.zeros(len(F)) for m in DS["native_xgb"]], 1)
                mets, unit_out = down_metrics(Pn, rows)
                res[nm] = {"down": mets}
                arrays[f"{nm}|down"] = unit_out
        elif MOD == "E2":
            mets, unit_out = down_metrics(DS["native_lgbm"].proba(Xd), rows)
            res["Native-NaN LightGBM"] = {"down": mets}
            arrays["Native-NaN LightGBM|down"] = unit_out
        else:
            nat = DS["native_lgbm"]
            Pn = np.zeros((len(rows), len(DS["det"].m.classes_)))
            Pp = nat.predict_proba(F)
            idx = np.searchsorted(DS["det"].m.classes_, nat.classes_)
            Pn[:, idx] = Pp
            mets, unit_out = down_metrics(Pn, rows)
            res["Native-NaN LightGBM"] = {"down": mets}
            arrays["Native-NaN LightGBM|down"] = unit_out
            if "native_lr" in DS:
                Zd = np.clip(np.nan_to_num((Xd - mu) / sd), -10, 10)
                Pl = np.zeros((len(rows), len(DS["det"].m.classes_)))
                Pl[:, np.searchsorted(DS["det"].m.classes_, DS["native_lr"].classes_)] = DS["native_lr"].predict_proba(np.concatenate([Zd, np.isnan(Xd)], 1))
                mets, unit_out = down_metrics(Pl, rows)
                res["Native-NaN indicator LR"] = {"down": mets}
                arrays["Native-NaN indicator LR|down"] = unit_out
    return res, arrays, (xt, obs, tam, ty, scored, Z, P_samples)


CODE_FULL = {}
if VAR == "main":
    for tag, rows in (("test", test), ("cal", cal), ("within", within)):
        CODE_FULL[tag] = findings(down_scores(X[rows], rows)[None], rows)[0]
    oracle = {tag: down_metrics(down_scores(X[rows], rows), rows)[0] for tag, rows in (("test", test), ("within", within))}
    (out / "oracle.json").write_text(json.dumps(oracle, indent=1))

for si, (fam, rate) in enumerate(SETTINGS):
    key = f"{si:02d}_{fname(fam).replace('/', '-')}@{rate}"
    if (out / "results" / f"{key}.json").exists():
        continue
    if over_budget():
        log("budget reached; resumable")
        sys.exit(0)
    t_set = time.time()
    res, arrays, (xt, obs, tam, ty, scored, Z, Psmp) = evaluate_rows(test, fam, rate, np.random.default_rng([SEED, si, 0]), "test", SEED * 1000 + si)
    ledger.append("reconstruct", evidence=f"{MOD}/test/{key}", records=int(len(test)), label="inferred",
                  samples_sha256=sha(Psmp), model_sha256=P.state_digest(), seed=SEED * 1000 + si, mask_sha256=sha(obs), K=K, S=S)
    techn = not isinstance(fam, str) or fam.startswith("T")
    if techn and VAR == "main" and SEED < (1 if MOD == "E3" else N_CONF_SEEDS):   # no technique hypothesis given
        r_u = P.sample(zf(xt), obs, np.zeros(len(test), dtype=np.int64), K=K, S=S, nb=nb(test), seed=SEED * 1000 + si,
                       fixed=FIXED(test)[0], x_fixed=FIXED(test)[1])
        res["EvidenceDiff-Mal (no technique hypothesis)"] = {**ev.point_errors(np.median(r_u, 0), Z, scored), "crps": ev.crps(r_u, Z, scored)}
    if SEED < N_CONF_SEEDS and VAR in ("main", "heldout"):           # conformal calibration and abstention
        xc, oc, _, tyc = apply(fam, cal, rate, np.random.default_rng([SEED, si, 1]))
        sc_c = ~oc & NAT[cal]
        smp_c = P.sample(zf(xc), oc, np.full(len(cal), tyc), K=K, S=S, nb=nb(cal), seed=SEED * 1000 + si + 500,
                         fixed=FIXED(cal)[0], x_fixed=FIXED(cal)[1])
        Zc = zf(X[cal])
        conf = {}
        for a_ in (0.05, 0.10, 0.20):
            qh = ev.conformal_fit(smp_c, Zc, sc_c, GROUP_ID, alpha=a_, gamma=GAMMA)
            cv, half = ev.conformal_apply(Psmp, Z, scored, GROUP_ID, qh, gamma=GAMMA)
            conf[str(a_)] = {"test_coverage": cv["coverage"], "test_width": cv["width"]}
            if a_ == ALPHA:
                q10, half10 = qh, half
        if SEED == 0:                                                   # within-period coverage (P4)
            xw, ow, _, tyw = apply(fam, within, rate, np.random.default_rng([SEED, si, 2]))
            sc_w = ~ow & NAT[within]
            smp_w = P.sample(zf(xw), ow, np.full(len(within), tyw), K=K, S=S, nb=nb(within), seed=SEED * 1000 + si + 700,
                             fixed=FIXED(within)[0], x_fixed=FIXED(within)[1])
            for a_ in (0.05, 0.10, 0.20):
                qh = ev.conformal_fit(smp_c, Zc, sc_c, GROUP_ID, alpha=a_, gamma=GAMMA)
                cv, _ = ev.conformal_apply(smp_w, zf(X[within]), sc_w, GROUP_ID, qh, gamma=GAMMA)
                conf[str(a_)].update({"within_coverage": cv["coverage"], "within_width": cv["width"]})
            uw = ev.summary(smp_w)
            res["within_point"] = ev.point_errors(uw[0], zf(X[within]), sc_w)
        res["conformal"] = conf
        if VAR == "main":                                               # risk-controlled abstention (equation (14))
            _, half_c = ev.conformal_apply(smp_c, Zc, sc_c, GROUP_ID, q10, gamma=GAMMA)
            Pc = np.stack([down_scores(rawf(smp_c[k]), cal) for k in range(K)])
            mode_c, _ = ev.stability(findings(Pc, cal))
            loss_c, _, _ = fir_loss(mode_c, CODE_FULL["cal"], cal)
            w_c = ev.record_width(half_c, sc_c)
            tau, acc_c = ev.risk_control(w_c, loss_c, phi=PHI, delta=DELTA)
            Pt = np.stack([down_scores(rawf(Psmp[k]), test) for k in range(K)])
            mode_t, stab_t = ev.stability(findings(Pt, test))
            loss_t, _, _ = fir_loss(mode_t, CODE_FULL["test"], test)
            w_t = ev.record_width(half10, scored)
            acc = w_t <= tau
            curve = []
            for q in np.linspace(0.05, 1.0, 20):
                th = np.quantile(w_t, q)
                a_m = w_t <= th
                e_m = np.where(scored[a_m], (np.median(Psmp, 0) - Z)[a_m], np.nan)
                curve.append([float(a_m.mean()), float(np.sqrt(np.nanmean(e_m ** 2))) if a_m.any() and scored[a_m].any() else float("nan"),
                              float(loss_t[a_m].mean()) if a_m.any() else float("nan")])
            res["abstention"] = {"tau": tau, "accepted_cal": acc_c, "accepted_test": float(acc.mean()),
                                 "unit_fir_accepted": float(loss_t[acc].mean()) if acc.any() else float("nan"),
                                 "unit_fir_all": float(loss_t.mean()), "stability_mean": float(stab_t.mean()),
                                 "risk_coverage": curve}
    res["seconds"] = round(time.time() - t_set, 1)
    np.savez_compressed(out / "results" / f"{key}.npz", **arrays)
    (out / "results" / f"{key}.json").write_text(json.dumps({"family": fname(fam), "rate": rate, **res}, indent=1, default=float))
    log(key, f"P NRMSE {res['EvidenceDiff-Mal']['nrmse']:.3f}", f"({res['seconds']:.0f}s)")

# ---------------------------------------------------------------------------------------- 6. replays and D3 (main)
if over_budget():
    log("budget reached before replays; resumable")
    sys.exit(0)
if VAR == "main" and MOD == "E1" and not (out / "results" / "replays.json").exists():
    rep = []
    for r in D["replays"]:
        rows = r["inc_rows"]
        obs = NAT[rows].copy()
        cc = D["channel"] == r["channel"]
        if r.get("cells"):
            cc &= np.isin(np.array([c[2] for c in D["cols"]]), r["cells"])
        loc = np.searchsorted(rows, r["rows_global"])
        obs[np.ix_(loc, np.where(cc)[0])] = False
        scored = ~obs & NAT[rows]
        xz = zf(np.where(obs, X[rows], np.nan))
        Z = zf(X[rows])
        rr = {"incident": r["descriptor"].split("datasets/")[-1], "technique": r["technique"], "channel": r["channel"],
              "status": r["status"], "windows": int(len(rows)), "destroyed_windows": int(len(loc)), "scored_cells": int(scored.sum()), "methods": {}}
        for name, (fn, det_) in methods_for(rows).items():
            smp = fn(xz, obs, np.full(len(rows), masks.TYPE_ID[r["technique"]]), SEED + 77)
            if smp.shape[0] != K:
                smp = np.repeat(smp[:1], K, 0)
            smp = clamp(smp, rows)
            rr["methods"][name] = {**ev.point_errors(np.median(smp, 0), Z, scored), "crps": ev.crps(smp, Z, scored)}
            if name == "EvidenceDiff-Mal" and SEED == 0:
                np.savez_compressed(out / "results" / f"replay_{r['iid']}.npz", samples=smp, Z=Z, obs=obs, win=D["win"][rows])
        rep.append(rr)
        ledger.append("reconstruct", evidence=f"E1/replay/{r['iid']}", records=int(len(rows)), label="inferred", seed=SEED + 77)
    (out / "results" / "replays.json").write_text(json.dumps(rep, indent=1, default=float))
    log("replays done")

if over_budget():
    log("budget reached before D3; resumable")
    sys.exit(0)
if VAR == "main" and MOD == "E1" and not (out / "results" / "d3.json").exists():
    z3 = np.load(proc / "d3_dataset.npz")
    m3 = json.loads((proc / "d3_meta.json").read_text())
    recs = m3["records"]                                               # inc3 indexes this list (kept archives only)
    X3, inc3 = z3["X"], z3["inc"]
    keep = [recs[k] for k in np.unique(inc3)]
    # D3 shares the D1 column layout; every channel with events in an archive counts as acquired
    chan = D["channel"]
    nat3 = np.zeros(X3.shape, dtype=bool)
    for k in np.unique(inc3):
        r = recs[k]
        rows_k = inc3 == k
        for ci, c in enumerate(("sysmon", "security", "powershell", "system")):
            if r["events_by_channel"][ci] > 0:
                nat3[np.ix_(rows_k, chan == c)] = True
    Y3 = np.array([[t in r["tactics"] for t in D["tactics"]] for r in recs], dtype=int)
    res3 = {"windows": int(len(X3)), "archives": len(keep), "settings": {}}
    spec3 = {"native": nat3, "groups": D["groups"], "mu": mu, "sd": sd, "inc": inc3, "cols": D["cols"]}
    nb3 = models.neighbours(inc3) if CFG["n_ctx"] > 0 else None
    P3full = DS["det"].proba(X3)
    u3, S3 = ds.E1Detector.incident_scores(P3full, inc3)
    res3["complete_macro_roc_auc"] = ds.E1Detector.metrics(Y3[u3], S3)["macro_roc_auc"]
    for si, fam in enumerate(["mcar_cell", "mnar_cell", "T1685.005", "T1685"]):
        rng = np.random.default_rng([SEED, 900 + si])
        xt, obs, tam, ty, = masks.make("E1", fam, X3, 0.5, rng, spec3)[:4]
        sc3 = ~obs & nat3
        Z3 = zf(X3)
        st = {}
        for name, (fn, det_) in methods_for(np.arange(len(X3))).items():
            if name in ("LOCF", "Linear interpolation"):
                smp = models.Sequential("locf" if name == "LOCF" else "interp", inc3).fit(Zfit).sample(zf(xt), obs, K=1)
            elif name == "EvidenceDiff-Mal":
                smp = P.sample(zf(xt), obs, np.full(len(X3), ty), K=K, S=S, nb=nb3, seed=SEED + 900 + si, fixed=~nat3, x_fixed=zf(X3))
            else:
                smp = fn(zf(xt), obs, np.full(len(X3), ty), SEED + 900 + si)
            if smp.shape[0] != K:
                smp = np.repeat(smp[:1], K, 0)
            smp = np.where(nat3[None], smp, zf(X3)[None])
            Pm = np.mean([DS["det"].proba(rawf(smp[k])) for k in range(1 if det_ else K)], 0)
            _, S3r = ds.E1Detector.incident_scores(Pm, inc3)
            st[name] = {**ev.point_errors(np.median(smp, 0), Z3, sc3), "crps": ev.crps(smp, Z3, sc3),
                        "macro_roc_auc": ds.E1Detector.metrics(Y3[u3], S3r)["macro_roc_auc"]}
        _, S3d = ds.E1Detector.incident_scores(DS["det"].proba(np.where(obs, xt, 0.0)), inc3)
        st["Floor (zero fill)"] = {"macro_roc_auc": ds.E1Detector.metrics(Y3[u3], S3d)["macro_roc_auc"]}
        res3["settings"][f"{fam}@0.5"] = st
    reps3 = []
    for k in np.unique(inc3):
        r = recs[k]
        for p in r["replay_plans"]:
            rows = np.where(inc3 == k)[0]
            obs = nat3[rows].copy()
            cc = chan == p["channel"]
            if p.get("cells"):
                cc &= np.isin(np.array([c[2] for c in D["cols"]]), p["cells"])
            obs[np.ix_(np.array(p["rows"], dtype=int), np.where(cc)[0])] = False
            sc = ~obs & nat3[rows]
            if sc.sum() == 0:
                continue
            Z = zf(X3[rows])
            xz = zf(np.where(obs, X3[rows], np.nan))
            smp = P.sample(xz, obs, np.full(len(rows), masks.TYPE_ID[p["technique"]]), K=K, S=S,
                           nb=models.neighbours(inc3[rows]) if CFG["n_ctx"] > 0 else None, seed=SEED + 950,
                           fixed=~nat3[rows], x_fixed=zf(X3[rows]))
            rr = {"archive": r["zip"].split("/")[-1], "channel": p["channel"], "status": p["status"], "scored_cells": int(sc.sum()),
                  "EvidenceDiff-Mal": {**ev.point_errors(np.median(smp, 0), Z, sc), "crps": ev.crps(smp, Z, sc)}}
            mf = methods_for(rows)
            for name in [n for n in ("Mean", "kNN", "MICE", "DAE") if n in mf]:   # MICE runs on seeds 0-2 only
                fn, det_ = mf[name]
                s2 = fn(xz, obs, None, SEED + 950)
                rr[name] = {**ev.point_errors(np.median(s2, 0), Z, sc)}
            reps3.append(rr)
    res3["replays"] = reps3
    (out / "results" / "d3.json").write_text(json.dumps(res3, indent=1, default=float))
    log("D3 done")
ledger.close_batch()
import torch as _t2  # noqa: E402
(out / "done.json").write_text(json.dumps({"seconds": round(time.time() - T0, 1), "torch_threads": _t2.get_num_threads(),
                                           "peak_rss_GB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 3)}))
log("all settings done")
