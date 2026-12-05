# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S4: missingness-leakage check (prediction P6, preliminary). A classifier that sees only the mask (which
# cells are missing or flagged as tampered, never the values) is trained on the training period and scored on the
# test period. Under the matched protocol every mask family hits benign and malicious records alike, so its
# ROC-AUC should be close to 0.5; the naive protocol (anti-forensic masks on malicious records only) shows what the
# matching prevents. Value-driven mechanisms (MAR, MNAR) can carry label information by construction; their AUC is
# reported as a property of the mechanism, not of the protocol. Bootstrap 95% CIs (1,000 resamples; for E2 the
# resampling unit is the sample hash for malicious records and the record for benign ones).
# Usage: python3 -I s4_leakage_check.py <src_dir> <proc_dir> <out_json>
import json
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import data, masks  # noqa: E402

proc, out = sys.argv[2], sys.argv[3]
rng = np.random.default_rng(20261128)
B = 1000


def boot_auc(y, s, groups, rng):
    """Cluster bootstrap 95% CI of ROC-AUC (resampling groups)."""
    ug, inv = np.unique(groups, return_inverse=True)
    idx_by = [np.where(inv == g)[0] for g in range(len(ug))]
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(ug), len(ug))
        ii = np.concatenate([idx_by[g] for g in pick])
        if len(np.unique(y[ii])) == 2:
            vals.append(roc_auc_score(y[ii], s[ii]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mask_features(obs, tam):
    return np.concatenate([~obs, tam], 1).astype(np.float32)


res = {"E2": {}, "E1": {}, "E3": {}}
t0 = time.time()
# ---------------- E2: benign versus malicious from the mask alone ----------------
D = data.load_e2(proc)
tr, te = np.where(D["train"])[0], np.where(D["test"])[0]
grp = np.where(D["y"] == 1, D["sample"], np.arange(len(D["y"])).astype(str))
y = D["y"]
families = masks.GENERIC + [(t, v) for t in masks.E2_TECHNIQUES for v in ("tamper", "missing")]
for fam in families:
    for rate in (0.1, 0.5, 0.9):
        name, kw = (fam, {}) if isinstance(fam, str) else (fam[0], {"variant": fam[1]})
        key = f"{name}{'/' + kw['variant'] if kw else ''}@{rate}"
        feats = {}
        for part, rows in (("tr", tr), ("te", te)):
            _, obs, tam, _ = masks.make("E2", name, D["X"][rows], rate, rng, data.spec_of(D, rows), **kw)
            feats[part] = mask_features(obs, tam)
        clf = LogisticRegression(max_iter=500, C=1.0).fit(feats["tr"], y[tr])
        s = clf.predict_proba(feats["te"])[:, 1]
        auc = roc_auc_score(y[te], s)
        lo, hi = boot_auc(y[te], s, grp[te], rng)
        res["E2"][key] = {"protocol": "matched", "auc": auc, "ci95": [lo, hi],
                          "imposed_share": float(feats["te"][:, :55].mean() + feats["te"][:, 55:].mean())}
# naive protocol: technique masks on malicious records only (what the matching prevents)
for t in masks.E2_TECHNIQUES:
    feats = {}
    for part, rows in (("tr", tr), ("te", te)):
        mal = rows[y[rows] == 1]
        obs = np.ones((len(rows), D["X"].shape[1]), dtype=bool)
        tam = np.zeros_like(obs)
        _, o, tm, _ = masks.make("E2", t, D["X"][mal], 0.5, rng, data.spec_of(D, mal), variant="missing")
        pos = np.searchsorted(rows, mal)
        obs[pos], tam[pos] = o, tm
        feats[part] = mask_features(obs, tam)
    s = LogisticRegression(max_iter=500).fit(feats["tr"], y[tr]).predict_proba(feats["te"])[:, 1]
    res["E2"][f"{t}/missing@0.5 (naive: malicious only)"] = {"protocol": "naive", "auc": roc_auc_score(y[te], s),
                                                            "ci95": list(boot_auc(y[te], s, grp[te], rng))}
print(f"E2 done ({time.time() - t0:.0f} s)", flush=True)

# ---------------- E1: incident tactics from the mask alone ----------------
D = data.load_e1(proc)
tr, te = np.where(D["train"])[0], np.where(D["test"])[0]
inc = D["inc"]
for fam in masks.GENERIC + ["mcar_window"] + masks.E1_TECHNIQUES:
    rate = 0.5
    feats = {}
    for part, rows in (("tr", tr), ("te", te)):
        _, obs, tam, _ = masks.make("E1", fam, D["X"][rows], rate, rng, data.spec_of(D, rows))
        # imposed mask only: cells that were never acquired are excluded (they are native, not imposed)
        imposed_missing = (~obs & D["native"][rows]).astype(np.float32)
        f = np.concatenate([imposed_missing, tam.astype(np.float32)], 1)
        ids = inc[rows]
        u = np.unique(ids)
        feats[part] = (u, np.stack([f[ids == k].mean(0) for k in u]))     # incident-level mask profile
    aucs = {}
    for j, t in enumerate(D["tactics"]):
        ytr = D["Y_inc"][feats["tr"][0], j]
        yte = D["Y_inc"][feats["te"][0], j]
        if ytr.sum() < 3 or yte.sum() < 1 or yte.sum() == len(yte):
            continue
        s = LogisticRegression(max_iter=500).fit(feats["tr"][1], ytr).predict_proba(feats["te"][1])[:, 1]
        aucs[t] = roc_auc_score(yte, s)
    res["E1"][f"{fam}@{rate}"] = {"protocol": "matched", "macro_auc": float(np.mean(list(aucs.values()))), "per_tactic": aucs}
# native acquisition pattern (which channels were collected) — a dataset property, reported separately
feats = {}
for part, rows in (("tr", tr), ("te", te)):
    ids = inc[rows]
    u = np.unique(ids)
    feats[part] = (u, np.stack([D["native"][rows][ids == k].mean(0) for k in u]))
aucs = {}
for j, t in enumerate(D["tactics"]):
    ytr, yte = D["Y_inc"][feats["tr"][0], j], D["Y_inc"][feats["te"][0], j]
    if ytr.sum() >= 3 and 0 < yte.sum() < len(yte):
        aucs[t] = roc_auc_score(yte, LogisticRegression(max_iter=500).fit(feats["tr"][1], ytr).predict_proba(feats["te"][1])[:, 1])
res["E1"]["native acquisition pattern"] = {"protocol": "dataset property", "macro_auc": float(np.mean(list(aucs.values()))), "per_tactic": aucs}
print(f"E1 done ({time.time() - t0:.0f} s)", flush=True)

# ---------------- E3: family from the mask alone (closed-set families) ----------------
D = data.load_e3(proc)
rows_tr = np.where(D["train"] & D["closed"])[0]
rows_te = np.where(D["test"] & D["closed"])[0]
for fam in ["mcar_cell", "mcar_group", "mnar_group"] + [(t, v) for t in masks.E3_TECHNIQUES for v in ("tamper", "missing")]:
    name, kw = (fam, {}) if isinstance(fam, str) else (fam[0], {"variant": fam[1]})
    feats = {}
    for part, rows in (("tr", rows_tr), ("te", rows_te)):
        _, obs, tam, _ = masks.make("E3", name, D["X"][rows], 0.5, rng, data.spec_of(D, rows), **kw)
        g = D["groups"]
        feats[part] = np.stack([np.concatenate([(~obs[:, g == k]).mean(1), tam[:, g == k].mean(1)]) for k in np.unique(g)], 1).reshape(len(rows), -1)
    clf = LogisticRegression(max_iter=300).fit(feats["tr"], D["family"][rows_tr])
    acc = float((clf.predict(feats["te"]) == D["family"][rows_te]).mean())
    maj = float((D["family"][rows_te] == np.bincount(D["family"][rows_tr].astype(int)).argmax().astype(str)).mean())
    res["E3"][f"{name}{'/' + kw['variant'] if kw else ''}@0.5"] = {"protocol": "matched", "top1_accuracy": acc, "majority_baseline": maj,
                                                                   "n_test": int(len(rows_te)), "n_classes": int(len(np.unique(D["family"][rows_tr])))}
print(f"E3 done ({time.time() - t0:.0f} s)", flush=True)
json.dump(res, open(out, "w"), indent=1)
for m in res:
    for k, v in res[m].items():
        print(m, k, {kk: (round(vv, 3) if isinstance(vv, float) else ([round(x, 3) for x in vv] if isinstance(vv, list) else vv))
                     for kk, vv in v.items() if kk != "per_tactic"})
