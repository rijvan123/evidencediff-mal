# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S6, step 4: comparison of EvidenceDiff-Mal, the S5 baselines and the published imputers run from their original
# code, on the seeds that every method shares (0-2; CSDI: seed 0 and the 50% settings). Statistics follow S5: per-unit
# sums give the pooled NRMSE and CRPS, bootstrap resamples of test units (incidents for E1, records for E2 and E3;
# B = 10,000 for NRMSE and CRPS, computed as resample-count matrices, and 300 for downstream metrics) give 95% CIs and paired two-sided P values, Holm-corrected across the S6
# comparisons. The recovery ratio over the 50% settings is a ratio of means, as in Table 3.
# Usage: python3 -I s6_aggregate.py <src_dir> <proc_dir> <runs_dir>
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import data  # noqa: E402

proc, runs = Path(sys.argv[2]), Path(sys.argv[3])
AG = runs / "aggregate"
B, BD = 10000, 300
RNG = np.random.default_rng(20261130)
P = "EvidenceDiff-Mal"
REPRO = {"gain": "GAIN (original code)", "miwae": "MIWAE (original code)", "csdi": "CSDI (original code)"}
SEEDS = (0, 1, 2)
S5_KEEP = {"E1": [P, "MICE", "kNN", "DAE", "MissForest", "Linear interpolation", "LOCF", "GAIN", "MIWAE", "not-MIWAE", "Mean"],
           "E2": [P, "kNN", "DAE", "MissForest", "MICE", "GAIN", "MIWAE", "not-MIWAE", "Mean"],
           "E3": [P, "DAE", "kNN", "MICE", "GAIN", "MIWAE", "not-MIWAE", "Mean"]}
DOWN_ONLY = ["Native-NaN LightGBM"]


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[k]))
        adj[k] = run
    return adj


def boot_p(d):
    lo = (np.sum(d <= 0) + 1) / (len(d) + 1)
    hi = (np.sum(d >= 0) + 1) / (len(d) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def auc_cols(Y, S):
    R = stats.rankdata(S, axis=0)
    npos = Y.sum(0).astype(float)
    nneg = len(Y) - npos
    ok = (npos > 0) & (nneg > 0)
    out = np.full(Y.shape[1], np.nan)
    out[ok] = ((R * Y).sum(0)[ok] - npos[ok] * (npos[ok] + 1) / 2) / (npos[ok] * nneg[ok])
    return out


def metric_units(MOD, D, test, o, idx, closed, classes):
    if MOD == "E1":
        u = np.unique(D["inc"][test])[idx]
        lab = D["has_label"][u]
        a = auc_cols(D["Y_inc"][u][lab].astype(float), o[idx][lab])
        return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan
    if MOD == "E2":
        y = D["y"][test][idx].astype(float)
        return float(auc_cols(y[:, None], np.asarray(o)[idx][:, None])[0])
    rows = test[idx]
    ok = closed[rows]
    pred = classes[o[idx].argmax(1)]
    return float((pred[ok] == D["family"][rows][ok]).mean()) if ok.any() else np.nan


def load(MOD):
    """{setting: {seed: (json, npz)}} merging S5 main results and the S6 reproductions (method keys kept apart)."""
    out = defaultdict(dict)
    for s in SEEDS:
        for f in sorted((runs / MOD / "main" / f"seed{s}" / "results").glob("[0-9][0-9]_*.json")):
            out[f.stem][s] = [json.loads(f.read_text()), dict(np.load(f.with_suffix(".npz"), allow_pickle=True))]
        rd = runs / MOD / "repro" / f"seed{s}" / "results"
        for f in sorted(rd.glob("[0-9][0-9]_*__*.json")) if rd.exists() else []:
            key = f.stem.split("__")[0]
            if key in out and s in out[key]:
                j = json.loads(f.read_text())
                nm = [k for k in j if k.endswith("(original code)")][0]
                out[key][s][0][nm] = j[nm]
                out[key][s][0].setdefault("_method_info", {})[nm] = j.get("method_info", {})
                out[key][s][1].update(dict(np.load(f.with_suffix(".npz"), allow_pickle=True)))
    return out


result = {}
for MOD in ("E1", "E2", "E3"):
    R = load(MOD)
    D = {"E1": data.load_e1, "E2": data.load_e2, "E3": data.load_e3}[MOD](proc)
    SP = {k: v for k, v in np.load(runs / MOD / "split.npz").items()}
    test = SP["test"]
    closed = np.zeros(len(D["X"]), dtype=bool)
    if MOD == "E3":
        closed[SP["closed"]] = True
    classes = pickle.load(open(runs / MOD / "main" / "seed0" / "models" / "downstream.pkl", "rb"))["det"].m.classes_ if MOD == "E3" else None
    orc = {s: np.load(runs / MOD / "main" / f"seed{s}" / "oracle_units.npz")["out"] for s in SEEDS}
    n_units = len(np.unique(D["inc"][test])) if MOD == "E1" else len(test)
    boots = RNG.integers(0, n_units, (B, n_units)).astype(np.int32)
    W = np.stack([np.bincount(b, minlength=n_units) for b in boots]).astype(np.float64)   # B x units resample counts
    allix = np.arange(n_units)
    methods = S5_KEEP[MOD] + list(REPRO.values())
    per_setting, acc = {}, defaultdict(lambda: defaultdict(list))
    keys50 = [k for k in sorted(R) if R[k][SEEDS[0]][0]["rate"] == 0.5]
    for key in sorted(R):
        js = R[key]
        j0 = js[SEEDS[0]][0]
        rec = {"family": j0["family"], "rate": j0["rate"], "methods": {}}
        fl = {s: js[s][1]["Floor (zero fill)|down"] for s in js}
        cache = {}
        for m in methods + DOWN_ONLY:
            ss = [s for s in SEEDS if s in js and (f"{m}|sse" in js[s][1] or f"{m}|down" in js[s][1])]
            if not ss:
                continue
            st = {"seeds": ss}
            z = js[ss[0]][1]
            if f"{m}|sse" in z:
                sse = np.stack([js[s][1][f"{m}|sse"] for s in ss])
                crp = np.stack([js[s][1][f"{m}|crps"] for s in ss])
                nn = np.stack([js[s][1][f"{m}|n"] for s in ss])
                f_n = lambda ix: np.mean(np.sqrt(sse[:, ix].sum(1) / np.maximum(nn[:, ix].sum(1), 1)))
                f_c = lambda ix: np.mean(crp[:, ix].sum(1) / np.maximum(nn[:, ix].sum(1), 1))
                st["nrmse"], st["crps"] = float(f_n(allix)), float(f_c(allix))
                if j0["rate"] == 0.5:                         # vectorised: identical to f_n/f_c on each resample
                    den = np.maximum(W @ nn.T, 1)
                    st["_nb"] = np.sqrt((W @ sse.T) / den).mean(1)
                    st["_cb"] = ((W @ crp.T) / den).mean(1)
                cov = [js[s][0][m].get("raw90_coverage") for s in ss if js[s][0].get(m, {}).get("raw90_coverage") is not None]
                if cov:
                    st["raw90_coverage"] = float(np.mean(cov))
                fir = [js[s][0][m].get("fir") for s in ss if js[s][0].get(m, {}).get("fir") is not None]
                if fir:
                    st["fir"] = float(np.mean(fir))
            if f"{m}|down" in z:
                o = {s: js[s][1][f"{m}|down"] for s in ss}
                mm = lambda oo, ix: np.nanmean([metric_units(MOD, D, test, oo[s], ix, closed, classes) for s in ss])
                st["down"] = float(mm(o, allix))
                ck = tuple(ss)
                if ck not in cache:
                    cache[ck] = (float(mm({s: orc[s] for s in ss}, allix)), float(mm({s: fl[s] for s in ss}, allix)))
                st["down_full"], st["down_floor"] = cache[ck]
                if j0["rate"] == 0.5:
                    st["_db"] = np.array([mm(o, b) for b in boots[:BD]])
                    bk = ("b",) + ck
                    if bk not in cache:
                        cache[bk] = (np.array([mm({s: orc[s] for s in ss}, b) for b in boots[:BD]]),
                                     np.array([mm({s: fl[s] for s in ss}, b) for b in boots[:BD]]))
                    st["_fb"], st["_lb"] = cache[bk]
            rec["methods"][m] = st
        per_setting[key] = rec
    # overall over the 50% settings (all families; technique families only), per method; CSDI has seed 0 only, so the
    # comparison with CSDI uses EvidenceDiff-Mal's seed-0 values (computed separately below)
    def overall(keys, mset, seeds_req=None):
        out = {}
        for m in mset:
            ks = [k for k in keys if m in per_setting[k]["methods"]]
            if not ks:
                continue
            e = {"settings": len(ks)}
            st = [per_setting[k]["methods"][m] for k in ks]
            for met, bk in (("nrmse", "_nb"), ("crps", "_cb")):
                if all(met in x for x in st):
                    e[met] = float(np.mean([x[met] for x in st]))
                    e["_" + met] = np.mean([x[bk] for x in st], 0)
                    e[met + "_ci"] = np.percentile(e["_" + met], [2.5, 97.5]).tolist()
            for k_ in ("raw90_coverage", "fir"):
                v = [x[k_] for x in st if k_ in x]
                if len(v) == len(st):
                    e[k_] = float(np.mean(v))
            if all("down" in x for x in st):
                e["down"] = float(np.mean([x["down"] for x in st]))
                num = np.mean([x["down"] - x["down_floor"] for x in st])
                den = np.mean([x["down_full"] - x["down_floor"] for x in st])
                e["recovery"] = float(num / den) if abs(den) > 1e-9 else float("nan")
                if all("_db" in x for x in st):
                    db = np.mean([x["_db"] for x in st], 0)
                    nb = np.mean([x["_db"] - x["_lb"] for x in st], 0)
                    dn = np.mean([x["_fb"] - x["_lb"] for x in st], 0)
                    rb = np.where(np.abs(dn) > 1e-9, nb / np.where(np.abs(dn) > 1e-9, dn, 1), np.nan)
                    e["_down"], e["_rec"] = db, rb
                    e["down_ci"] = np.percentile(db, [2.5, 97.5]).tolist()
                    e["recovery_ci"] = np.nanpercentile(rb, [2.5, 97.5]).tolist()
            out[m] = e
        return out

    tech50 = [k for k in keys50 if per_setting[k]["family"].startswith("T")]
    ov = {"all": overall(keys50, methods + DOWN_ONLY), "technique": overall(tech50, methods + DOWN_ONLY)}
    # CSDI subset: seed 0, the 50% settings CSDI was run on; EvidenceDiff-Mal and the S5 baselines recomputed on seed 0
    csdi_keys = [k for k in keys50 if REPRO["csdi"] in per_setting[k]["methods"]]
    sub = {}
    if csdi_keys:
        saved = {k: per_setting[k] for k in csdi_keys}
        for k in csdi_keys:                                   # seed-0 view of the same settings
            js = R[k]
            for m in (P, REPRO["csdi"], "kNN", "DAE", "MICE"):
                if f"{m}|sse" not in js[0][1]:
                    continue
                sse, crp, nn = js[0][1][f"{m}|sse"], js[0][1][f"{m}|crps"], js[0][1][f"{m}|n"]
                f_n = lambda ix: np.sqrt(sse[ix].sum() / max(nn[ix].sum(), 1))
                f_c = lambda ix: crp[ix].sum() / max(nn[ix].sum(), 1)
                den = np.maximum(W @ nn, 1)
                sub.setdefault(m, []).append((f_n(allix), np.sqrt((W @ sse) / den), f_c(allix), (W @ crp) / den))
        sub = {m: {"settings": len(v), "nrmse": float(np.mean([x[0] for x in v])), "_nrmse": np.mean([x[1] for x in v], 0),
                   "crps": float(np.mean([x[2] for x in v])), "_crps": np.mean([x[3] for x in v], 0)} for m, v in sub.items()}
        for m in sub:
            for met in ("nrmse", "crps"):
                sub[m][met + "_ci"] = np.percentile(sub[m]["_" + met], [2.5, 97.5]).tolist()
    # paired comparisons: EvidenceDiff-Mal against each reproduced method (and against the best S5 baseline)
    comps = []
    for scope in ("all", "technique"):
        o = ov[scope]
        if P not in o:
            continue
        for m in [REPRO["gain"], REPRO["miwae"]]:
            if m not in o:
                continue
            for met in ("nrmse", "crps", "down"):
                a, b = o[P].get("_" + met), o[m].get("_" + met)
                if a is None or b is None or o[P]["settings"] != o[m]["settings"]:
                    continue
                d = a - b
                comps.append({"modality": MOD, "scope": scope, "other": m, "metric": met, "seeds": "0-2",
                              "p_value": o[P][met], "other_value": o[m][met], "diff": o[P][met] - o[m][met],
                              "relative_pct": 100 * (o[P][met] - o[m][met]) / o[m][met] if o[m][met] else None,
                              "diff_ci": np.percentile(d, [2.5, 97.5]).tolist(), "p": boot_p(d), "settings": o[P]["settings"]})
    if sub and P in sub and REPRO["csdi"] in sub:
        for met in ("nrmse", "crps"):
            d = sub[P]["_" + met] - sub[REPRO["csdi"]]["_" + met]
            comps.append({"modality": MOD, "scope": "csdi_subset_seed0", "other": REPRO["csdi"], "metric": met, "seeds": "0",
                          "p_value": sub[P][met], "other_value": sub[REPRO["csdi"]][met], "diff": sub[P][met] - sub[REPRO["csdi"]][met],
                          "relative_pct": 100 * (sub[P][met] - sub[REPRO["csdi"]][met]) / sub[REPRO["csdi"]][met],
                          "diff_ci": np.percentile(d, [2.5, 97.5]).tolist(), "p": boot_p(d), "settings": sub[P]["settings"]})
    strip = lambda dct: {m: {k: v for k, v in e.items() if not k.startswith("_")} for m, e in dct.items()}
    method_info = {}
    for key in R:
        for s in R[key]:
            for nm, inf in R[key][s][0].get("_method_info", {}).items():
                method_info.setdefault(nm, {})[f"seed{s}"] = inf
    result[MOD] = {"overall50": {sc: strip(v) for sc, v in ov.items()}, "csdi_subset_seed0": strip(sub),
                   "comparisons": comps, "n_units": n_units, "settings50": keys50, "method_info": method_info,
                   "per_setting": {k: {"family": v["family"], "rate": v["rate"], "methods": strip(v["methods"])} for k, v in per_setting.items()}}
    print(MOD, "done:", {m: round(e.get("crps", float("nan")), 3) for m, e in ov["all"].items() if "crps" in e}, flush=True)
allc = [c for MOD in result for c in result[MOD]["comparisons"]]
if allc:
    adj = holm([c["p"] for c in allc])
    for c, a in zip(allc, adj):
        c["p_holm"] = float(a)
(AG / "s6_comparison.json").write_text(json.dumps(result, indent=1, default=float))
print("comparisons:", len(allc))
