# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S4: dry run of the whole harness on a 5% time-stratified subset of one modality. It exercises every tier
# (R0 oracle, floor and native missing-value trees; R1 classical; R2 deep generative; EvidenceDiff-Mal), the mask
# families, conformal calibration, risk-controlled abstention, finding stability, the ledger and, for E1, the real
# replays. Its numbers check that the pipeline runs and how long it takes; they are not results.
# Usage: python3 -I s4_dry_run.py <src_dir> <proc_dir> <out_dir> <ledger.jsonl> <ledger_key.pem> <E1|E2|E3> [epochs]
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import data, downstream as ds, evaluate as ev, masks, models  # noqa: E402
from evidencediff_mal.ledger import Ledger  # noqa: E402

proc, out = Path(sys.argv[2]), Path(sys.argv[3])
ledger = Ledger(Path(sys.argv[4]), Path(sys.argv[5]), study="EvidenceDiff-Mal S4 dry run")
MOD = sys.argv[6]
EPOCHS = int(sys.argv[7]) if len(sys.argv) > 7 else 6
K, S, SEED, ALPHA, PHI, DELTA, GAMMA = 10, 50, 0, 0.10, 0.05, 0.10, 0.01
rng = np.random.default_rng(20261128)
torch_seed = SEED
log = {"modality": MOD, "K": K, "S": S, "epochs": EPOCHS, "alpha": ALPHA, "phi": PHI, "delta": DELTA,
       "note": "dry run on a 5% time-stratified subset: checks the pipeline and its cost; not results"}
T0 = time.time()


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def stratified(rows, strata, frac, min_per=1):
    pick = []
    for s_ in np.unique(strata[rows]):
        r = rows[strata[rows] == s_]
        pick.append(rng.choice(r, min(len(r), max(min_per, int(round(frac * len(r))))), replace=False))
    return np.sort(np.concatenate(pick))


# ------------------------------------------------------------------ data and the 5% time-stratified subset
D = {"E1": data.load_e1, "E2": data.load_e2, "E3": data.load_e3}[MOD](proc)
X, mu, sd = D["X"], D["mu"], D["sd"]
zf = lambda a: ((a - mu) / sd).astype(np.float32)
lo_z, hi_z = zf(D["lo"][None])[0], zf(D["hi"][None])[0]
if MOD == "E1":
    incs = D["incidents"]
    tr_inc = np.array([k for k, i in enumerate(incs) if i["split"] == "train" and not i["is_replay"]])
    te_inc = np.array([k for k, i in enumerate(incs) if i["split"] == "test" and not i["is_replay"]])
    yrs = np.array([i["year"] for i in incs])
    pick_tr = stratified(tr_inc, yrs, 0.05)
    pick_te = stratified(te_inc, yrs, 0.05)
    cal_inc = pick_tr[rng.random(len(pick_tr)) < 0.25]
    fit_inc = np.setdiff1d(pick_tr, cal_inc)
    rows_of = lambda ks: np.where(np.isin(D["inc"], ks))[0]
    fit, cal, te = rows_of(fit_inc), rows_of(cal_inc), rows_of(pick_te)
    strata_note = "incidents sampled per descriptor year (at least one per year)"
elif MOD == "E2":
    strata = D["year"] * 10 + D["y"]                                        # malware year x class (benign: -1)
    sub_tr = stratified(np.where(D["train"])[0], strata, 0.05)
    te = stratified(np.where(D["test"])[0], strata, 0.05)
    grp = np.where(D["y"][sub_tr] == 1, D["sample"][sub_tr], sub_tr.astype(str))
    ug = np.unique(grp)
    cal_g = set(rng.choice(ug, int(0.25 * len(ug)), replace=False))
    is_cal = np.array([g in cal_g for g in grp])
    fit, cal = sub_tr[~is_cal], sub_tr[is_cal]
    strata_note = "records sampled per malware year x class (benign records carry no year)"
else:
    dd = np.array([d_ if d_ else "1900-01-01" for d_ in D["report_date"]], dtype="datetime64[D]").astype(int)
    tr_rows, te_rows = np.where(D["train"])[0], np.where(D["test"])[0]
    dec_tr = np.digitize(dd, np.quantile(dd[tr_rows], np.linspace(0, 1, 11)[1:-1]))
    dec_te = np.digitize(dd, np.quantile(dd[te_rows], np.linspace(0, 1, 6)[1:-1]))
    sub_tr = stratified(tr_rows, dec_tr, 0.05)
    te = stratified(te_rows, dec_te, 0.05)
    is_cal = rng.random(len(sub_tr)) < 0.25
    fit, cal = sub_tr[~is_cal], sub_tr[is_cal]
    strata_note = "files sampled per report-date decile (training) and quintile (test)"
log["subset"] = {"fit_rows": int(len(fit)), "calibration_rows": int(len(cal)), "test_rows": int(len(te)), "strata": strata_note}
print(f"[{MOD}] subset fit {len(fit)} cal {len(cal)} test {len(te)} rows | d = {X.shape[1]}", flush=True)
Zfit = zf(X[fit])
nat = D["native"]

# ------------------------------------------------------------------ fixed downstream detector (complete training evidence)
t = time.time()
if MOD == "E1":
    tac = D["tactics"]
    det = ds.E1Detector(tac, seed=SEED).fit(X[fit], D["Y_inc"][D["inc"][fit]])
    def downstream(Xraw, rows):
        u, Sinc = ds.E1Detector.incident_scores(det.proba(Xraw), D["inc"][rows])
        return ds.E1Detector.metrics(D["Y_inc"][u], Sinc)["macro_roc_auc"], Sinc
    METRIC = "macro ROC-AUC (tactics, incident level)"
elif MOD == "E2":
    det = ds.E2Detector(seed=SEED).fit(X[fit], D["y"][fit])
    def downstream(Xraw, rows):
        s = det.proba(Xraw)
        return ds.E2Detector.metrics(D["y"][rows], s)["roc_auc"], s
    METRIC = "ROC-AUC (benign versus malicious)"
else:
    closed_fit = fit[D["closed"][fit]] if D["closed"][fit].sum() >= 10 else fit
    det = ds.E3Detector(seed=SEED).fit(zf(X[closed_fit]), D["family"][closed_fit])
    def downstream(Xraw, rows):
        P = det.proba(zf(Xraw))
        return float((det.m.classes_[P.argmax(1)] == D["family"][rows]).mean()), P
    METRIC = "top-1 family accuracy (closed set)"
log["downstream"] = {"metric": METRIC, "fit_seconds": round(time.time() - t, 2)}

# ------------------------------------------------------------------ training masks and the model ladder
FAMS = {"E1": masks.GENERIC + ["mcar_window"] + masks.E1_TECHNIQUES,
        "E2": masks.GENERIC + [(t_, v) for t_ in masks.E2_TECHNIQUES for v in ("tamper", "missing")],
        "E3": ["mcar_cell", "mcar_group", "mnar_group", "mar_group"] + [(t_, v) for t_ in masks.E3_TECHNIQUES for v in ("tamper", "missing")]}[MOD]


def apply(fam, rows, rate):
    name, kw = (fam, {}) if isinstance(fam, str) else (fam[0], {"variant": fam[1]})
    xt, obs, tam, ty = masks.make(MOD, name, X[rows], rate, rng, data.spec_of(D, rows), **kw)
    return xt, obs, tam, ty


def epoch_masks(rows):
    """Training masks for one epoch: a random family and rate (0.1-0.9) per incident (E1) or per 256 records."""
    xt, obs = X[rows].copy(), np.ones((len(rows), X.shape[1]), dtype=bool)
    typ = np.zeros(len(rows), dtype=np.int64)
    units = [np.where(D["inc"][rows] == k)[0] for k in np.unique(D["inc"][rows])] if MOD == "E1" else \
        np.array_split(rng.permutation(len(rows)), max(1, len(rows) // 256))
    for u in units:
        x_, o_, _, ty = apply(FAMS[rng.integers(len(FAMS))], rows[u], rng.uniform(0.1, 0.9))
        xt[u], obs[u], typ[u] = x_, o_, ty
    return zf(xt), obs, typ


d = X.shape[1]
h = {"E1": 512, "E2": 256, "E3": 512}[MOD]
nb_fit = models.neighbours(D["inc"][fit]) if MOD == "E1" else None
P = models.EvidenceDiff(d, n_ctx=4 if MOD == "E1" else 0, h=h, seed=SEED, lo=lo_z, hi=hi_z)
deep = {"DAE": models.DAE(d, h=h, seed=SEED), "GAIN": models.GAIN(d, h=min(h, 256), seed=SEED),
        "MIWAE": models.MIWAE(d, h=min(h, 256), seed=SEED), "not-MIWAE": models.MIWAE(d, h=min(h, 256), seed=SEED, self_masking=True)}
log["parameters"] = {"EvidenceDiff-Mal": P.n_params()}
ep_t = {"EvidenceDiff-Mal": [], **{k: [] for k in deep}}
native_nan = None
Xd_fit_all = []
for ep in range(EPOCHS):
    xin, obs, typ = epoch_masks(fit)
    nf = nat[fit]
    t = time.time()
    P.train_epoch(Zfit, xin, obs, nf, typ, nb=nb_fit)
    ep_t["EvidenceDiff-Mal"].append(time.time() - t)
    for k_, m_ in deep.items():
        t = time.time()
        m_.train_epoch(Zfit, xin, obs, nf)
        ep_t[k_].append(time.time() - t)
    Xd_fit_all.append(np.where(obs, xin * sd + mu, np.nan))
log["epoch_seconds"] = {k: round(float(np.mean(v)), 3) for k, v in ep_t.items()}
log["epoch_seconds_per_1000_records"] = {k: round(float(np.mean(v)) / len(fit) * 1000, 4) for k, v in ep_t.items()}
print(f"[{MOD}] trained {EPOCHS} epochs; s/epoch: {log['epoch_seconds']}", flush=True)
if MOD != "E1":                                                              # R0 native NaN trees (detection tasks)
    if MOD == "E2":
        native_nan = ds.NativeNaN(seed=SEED).fit(np.concatenate(Xd_fit_all), np.tile(D["y"][fit], EPOCHS))
t = time.time()
classical = {k: models.Classical(k, seed=SEED).fit(Zfit) for k in ("mean", "median", "knn", "mice", "missforest")}
if MOD == "E1":
    classical["locf"] = models.Sequential("locf", D["inc"]).fit(Zfit)
    classical["interp"] = models.Sequential("interp", D["inc"]).fit(Zfit)
log["classical_fit_seconds"] = round(time.time() - t, 2)

# ------------------------------------------------------------------ evaluation on the test subset
EVAL = {"E1": ["mcar_cell", "mar_group", "mnar_group", "T1685.005", "T1685", "T1070.006"],
        "E2": ["mcar_cell", "mnar_cell", ("T1014", "tamper"), ("T1055.012", "missing")],
        "E3": ["mcar_group", ("T1027.002", "tamper"), ("T1027-header", "missing")]}[MOD]
m_full, _ = downstream(X[te], te)
log["complete_evidence_metric"] = m_full
log["families"] = {}
nb_te = models.neighbours(D["inc"][te]) if MOD == "E1" else None
nb_cal = models.neighbours(D["inc"][cal]) if MOD == "E1" else None
cell_group = np.unique(D["groups"], return_inverse=True)[1]


def run_all(xin_z, obs, ty, rows, nb, seed):
    outs, secs = {}, {}
    t = time.time()
    outs["EvidenceDiff-Mal"] = P.sample(xin_z, obs, ty, K=K, S=S, nb=nb, seed=seed)
    secs["EvidenceDiff-Mal"] = time.time() - t
    for k_, m_ in deep.items():
        t = time.time()
        outs[k_] = m_.sample(xin_z, obs, K=K, seed=seed)
        secs[k_] = time.time() - t
    for k_, m_ in classical.items():
        t = time.time()
        outs[m_.name] = m_.sample(xin_z, obs, K=K, rows=rows)
        secs[m_.name] = time.time() - t
    return outs, secs


for fam in EVAL:
    fname = fam if isinstance(fam, str) else f"{fam[0]}/{fam[1]}"
    xt, obs, tam, ty = apply(fam, te, 0.5)
    typ = np.full(len(te), ty)
    scored = ~obs & nat[te]
    xin_z = zf(xt)
    Zte = zf(X[te])
    outs, secs = run_all(xin_z, obs, typ, te, nb_te, seed=SEED + 1)
    m_deg = downstream(np.where(obs, xt, mu), te)[0]                     # floor: missing cells at the training mean
    row = {"imposed_cell_share": float(scored.sum() / max(1, nat[te].sum())), "tampered_cells": int(tam.sum()),
           "metric_complete": m_full, "metric_floor": m_deg, "models": {}}
    if native_nan is not None:
        row["metric_native_nan"] = ds.E2Detector.metrics(D["y"][te], native_nan.proba(np.where(obs, xt, np.nan)))["roc_auc"]
    for name, smp in outs.items():
        med, _ = ev.summary(smp)
        mets = []
        for k_ in range(K):                                                # downstream on every sample
            mets.append(downstream(smp[k_] * sd + mu, te)[1])
        mean_score = np.mean(mets, 0)
        if MOD == "E1":
            u_, _ = ds.E1Detector.incident_scores(det.proba(X[te]), D["inc"][te])
            m_rec = ds.E1Detector.metrics(D["Y_inc"][u_], mean_score)["macro_roc_auc"]
        elif MOD == "E2":
            m_rec = ds.E2Detector.metrics(D["y"][te], mean_score)["roc_auc"]
        else:
            m_rec = float((det.m.classes_[mean_score.argmax(1)] == D["family"][te]).mean())
        row["models"][name] = {**ev.point_errors(med, Zte, scored), "crps": ev.crps(smp, Zte, scored),
                               "metric": m_rec, "recovery_ratio": ev.recovery_ratio(m_rec, m_deg, m_full),
                               "sampling_seconds": round(secs[name], 2)}
    # conformal calibration, abstention and stability for EvidenceDiff-Mal (same family on the calibration rows)
    xc, oc, _, tyc = apply(fam, cal, 0.5)
    sc_cal = ~oc & nat[cal]
    smp_cal = P.sample(zf(xc), oc, np.full(len(cal), tyc), K=K, S=S, nb=nb_cal, seed=SEED + 2)
    cg = np.broadcast_to(cell_group[None], (len(cal), d))
    qhat = ev.conformal_fit(smp_cal, zf(X[cal]), sc_cal, cell_group, alpha=ALPHA, gamma=GAMMA)
    cov, half = ev.conformal_apply(outs["EvidenceDiff-Mal"], Zte, scored, cell_group, qhat, gamma=GAMMA)
    row["conformal"] = {**cov, "nominal": 1 - ALPHA, "groups": len(qhat) - 1}
    if MOD == "E2":
        _, half_c = ev.conformal_apply(smp_cal, zf(X[cal]), sc_cal, cell_group, qhat, gamma=GAMMA)
        thr = 0.5
        dec_full_c = det.proba(X[cal]) > thr
        dec_rec_c = np.mean([det.proba(smp_cal[k_] * sd + mu) for k_ in range(K)], 0) > thr
        loss_c = (dec_rec_c & ~dec_full_c & (D["y"][cal] == 0)).astype(int)    # a false insertion on this record
        tau, acc_c = ev.risk_control(ev.record_width(half_c, sc_cal), loss_c, phi=PHI, delta=DELTA)
        w_te = ev.record_width(half, scored)
        acc = w_te <= tau
        dec_k = np.stack([det.proba(outs["EvidenceDiff-Mal"][k_] * sd + mu) > thr for k_ in range(K)]).astype(int)
        mode, stab = ev.stability(dec_k)
        dec_full = det.proba(X[te]) > thr
        ins = (mode == 1) & ~dec_full & (D["y"][te] == 0)
        row["abstention"] = {"tau": tau, "accepted_share_cal": acc_c, "accepted_share_test": float(acc.mean()),
                             "false_insertion_rate_accepted": float(ins[acc].sum() / max(1, (mode[acc] == 1).sum())),
                             "false_insertion_rate_all": float(ins.sum() / max(1, (mode == 1).sum())),
                             "mean_stability": float(stab.mean()), "share_stable_ge_0.8": float((stab >= 0.8).mean())}
    # provenance: the reconstruction set is hashed and ledgered, labelled inferred
    e = ledger.append("reconstruct", evidence=f"{MOD}/dry-run/{fname}", records=int(len(te)), label="inferred",
                      samples_sha256=sha(outs["EvidenceDiff-Mal"]), model_sha256=P.state_digest(), seed=SEED + 1,
                      mask_sha256=sha(obs), K=K, S=S)
    row["ledger_entry"] = e if isinstance(e, (str, int)) else None
    log["families"][fname] = row
    best = min(row["models"].items(), key=lambda kv: kv[1]["nrmse"])
    print(f"[{MOD}] {fname}: imposed share {row['imposed_cell_share']:.2f}; EvidenceDiff-Mal NRMSE "
          f"{row['models']['EvidenceDiff-Mal']['nrmse']:.3f} CRPS {row['models']['EvidenceDiff-Mal']['crps']:.3f}; "
          f"lowest NRMSE {best[0]} {best[1]['nrmse']:.3f}; coverage {row['conformal']['coverage']:.3f} "
          f"({time.time() - T0:.0f} s)", flush=True)

# ------------------------------------------------------------------ E1 replays of real incidents (evaluation only)
if MOD == "E1":
    log["replays"] = []
    for r in D["replays"]:
        rows = r["inc_rows"]
        obs = nat[rows].copy()
        chan_cols = D["channel"] == r["channel"]
        if r.get("cells"):
            chan_cols &= np.isin(np.array([c[2] for c in D["cols"]]), r["cells"])
        local = np.searchsorted(rows, r["rows_global"])
        obs[np.ix_(local, np.where(chan_cols)[0])] = False
        scored = ~obs & nat[rows]
        xin_z = zf(np.where(obs, X[rows], np.nan))
        outs, secs = run_all(xin_z, obs, np.full(len(rows), masks.TYPE_ID[r["technique"]]), rows, models.neighbours(D["inc"][rows]), SEED + 3)
        Z = zf(X[rows])
        log["replays"].append({"incident": r["descriptor"].split("datasets/")[-1], "technique": r["technique"],
                               "channel": r["channel"], "status": r["status"], "windows": int(len(rows)),
                               "windows_destroyed": int(len(local)), "scored_cells": int(scored.sum()),
                               "models": {k_: {**ev.point_errors(ev.summary(v)[0], Z, scored), "crps": ev.crps(v, Z, scored)}
                                          for k_, v in outs.items()}})
        ledger.append("reconstruct", evidence=f"E1/replay/{r['iid']}", records=int(len(rows)), label="inferred",
                      samples_sha256=sha(outs["EvidenceDiff-Mal"]), model_sha256=P.state_digest(), seed=SEED + 3,
                      mask_sha256=sha(obs), K=K, S=S)
        print(f"[E1] replay {r['technique']}/{r['channel']} ({r['status']}): {len(local)} windows destroyed; "
              f"EvidenceDiff-Mal NRMSE {log['replays'][-1]['models']['EvidenceDiff-Mal']['nrmse']:.3f}", flush=True)

# ------------------------------------------------------------------ cost versus the S0 benchmark
n_s = len(te)
log["sampling_ms_per_record_all_K"] = round(1000 * np.mean([f["models"]["EvidenceDiff-Mal"]["sampling_seconds"] for f in log["families"].values()]) / n_s, 3)
log["peak_rss_GB"] = round(peak_gb(), 3)
log["wall_seconds"] = round(time.time() - T0, 1)
ledger.close_batch()
(out / f"dry_run_{MOD}.json").write_text(json.dumps(log, indent=1, default=float))
print(f"[{MOD}] done in {log['wall_seconds']} s; peak RSS {log['peak_rss_GB']} GB; sampling {log['sampling_ms_per_record_all_K']} ms/record (K={K}, S={S})")
