# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S5 aggregation: seed-averaged metrics with paired bootstrap 95% CIs over units (E1 incidents, E2 and E3
# records; 1,000 resamples shared by all methods), paired bootstrap tests of EvidenceDiff-Mal against the best
# baseline per setting with Holm correction, Wilcoxon signed-rank tests over seeds x settings with rank-biserial
# effect sizes, DeLong tests (E1 tactic AUCs) and exact McNemar tests (E3 families) on seed-averaged scores,
# recovery ratios, conformal coverage, abstention, temporal decay with Area Under Time, and the verdicts on P1-P6.
# Every value written here is measured from the run files.
# Usage: python3 -I s5_aggregate.py <src_dir> <proc_dir> <runs_dir> <s4_out_dir>
import csv
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import data, downstream as ds  # noqa: E402

proc, runs, s4out = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
AG = runs / "aggregate"
AG.mkdir(exist_ok=True)
B = 1000
MIN_PERIOD = 20          # temporal decay: periods with fewer test records are left out (E2: one 2017 and one 2018 record);
#                          E1 periods need 5 incidents (2026 has 7)
RNG = np.random.default_rng(20261129)
P_NAME = "EvidenceDiff-Mal"
NOT_BASELINE = {P_NAME, "EvidenceDiff-Mal (no technique hypothesis)", "Floor (zero fill)", "Native-NaN LightGBM", "Native-NaN XGBoost",
                "Native-NaN indicator LR"}
PRIMARY = {"E1": "macro_roc_auc", "E2": "roc_auc", "E3": "accuracy"}


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[k]))
        adj[k] = run
    return adj


def boot_p(diff_samples):
    """Two-sided bootstrap P value for H0: difference = 0."""
    lo = (np.sum(diff_samples <= 0) + 1) / (len(diff_samples) + 1)
    hi = (np.sum(diff_samples >= 0) + 1) / (len(diff_samples) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def delong(y, s1, s2):
    """DeLong test for two correlated ROC AUCs (fast midrank version); returns auc1, auc2, z, p."""
    y = np.asarray(y).astype(int)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return None

    def comps(s):
        sp, sn = s[pos], s[neg]
        v10 = np.array([((sp_ > sn).sum() + 0.5 * (sp_ == sn).sum()) / n for sp_ in sp])
        v01 = np.array([((sn_ < sp).sum() + 0.5 * (sn_ == sp).sum()) / m for sn_ in sn])
        return v10.mean(), v10, v01
    a1, v10a, v01a = comps(s1)
    a2, v10b, v01b = comps(s2)
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    if var <= 1e-12:
        return a1, a2, 0.0, 1.0
    z = (a1 - a2) / np.sqrt(var)
    return float(a1), float(a2), float(z), float(2 * stats.norm.sf(abs(z)))


def load_modality(MOD):
    """All main-grid runs of one modality: {setting: {seed: (json, npz)}}."""
    out = defaultdict(dict)
    for sd in sorted((runs / MOD / "main").glob("seed*")):
        s = int(sd.name[4:])
        for f in sorted((sd / "results").glob("[0-9][0-9]_*.json")):
            j = json.loads(f.read_text())
            out[f.stem][s] = (j, dict(np.load(f.with_suffix(".npz"), allow_pickle=True)))
    return out


def oracle_units(MOD, D, seed, test):
    """Per-unit downstream outputs on complete test evidence (computed from the saved detector)."""
    f = runs / MOD / "main" / f"seed{seed}" / "oracle_units.npz"
    if f.exists():
        return np.load(f)["out"]
    DSm = pickle.load(open(runs / MOD / "main" / f"seed{seed}" / "models" / "downstream.pkl", "rb"))
    X = D["X"][test]
    if MOD == "E1":
        _, o = ds.E1Detector.incident_scores(DSm["det"].proba(X), D["inc"][test])
    elif MOD == "E2":
        o = DSm["det"].proba(X)
    else:
        o = DSm["det"].proba(np.clip((X - D["mu"]) / D["sd"], -10, 10))
    np.savez_compressed(f, out=o)
    return o


def auc_cols(Y, S):
    """Per-column ROC-AUC from the Mann-Whitney statistic with average ranks for ties (identical to the area under
    the empirical ROC curve); NaN where a column holds one class only. Vectorised for the bootstrap."""
    R = stats.rankdata(S, axis=0)
    npos = Y.sum(0).astype(float)
    nneg = len(Y) - npos
    ok = (npos > 0) & (nneg > 0)
    out = np.full(Y.shape[1], np.nan)
    out[ok] = ((R * Y).sum(0)[ok] - npos[ok] * (npos[ok] + 1) / 2) / (npos[ok] * nneg[ok])
    return out


def metric_from_units(MOD, D, test, out_units, idx, closed=None, classes=None):
    """Downstream primary metric on a (re)sample of units; idx indexes units (incidents for E1, records otherwise)."""
    if MOD == "E1":
        u = np.unique(D["inc"][test])[idx]
        lab = D["has_label"][u]
        a = auc_cols(D["Y_inc"][u][lab].astype(float), out_units[idx][lab])
        return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan
    if MOD == "E2":
        y = D["y"][test][idx].astype(float)
        return float(auc_cols(y[:, None], np.asarray(out_units)[idx][:, None])[0])
    rows = test[idx]
    ok = closed[rows]
    pred = classes[out_units[idx].argmax(1)]
    return float((pred[ok] == D["family"][rows][ok]).mean()) if ok.any() else np.nan


summary_rows, tests_all, verdict = [], {}, {}
for MOD in ("E1", "E2", "E3"):
    R = load_modality(MOD)
    if not R:
        continue
    D = {"E1": data.load_e1, "E2": data.load_e2, "E3": data.load_e3}[MOD](proc)
    SP = {k: v for k, v in np.load(runs / MOD / "split.npz").items()}
    test = SP["test"]
    closed = np.zeros(len(D["X"]), dtype=bool)
    if MOD == "E3":
        closed[SP["closed"]] = True
    seeds_all = sorted({s for v in R.values() for s in v})
    classes = None
    if MOD == "E3":
        classes = pickle.load(open(runs / MOD / "main" / f"seed{seeds_all[0]}" / "models" / "downstream.pkl", "rb"))["det"].m.classes_
    orc = {s: oracle_units(MOD, D, s, test) for s in seeds_all}
    n_units = len(np.unique(D["inc"][test])) if MOD == "E1" else len(test)
    boots = RNG.integers(0, n_units, (B, n_units))
    tests_mod = {"settings": {}}
    acc50 = defaultdict(lambda: defaultdict(list))
    for key in sorted(R):
        per_seed = R[key]
        seeds = sorted(per_seed)
        j0 = per_seed[seeds[0]][0]
        methods = [m for m in j0 if isinstance(j0[m], dict) and ("nrmse" in j0[m] or "down" in j0[m])]
        rec = {"setting": key, "family": j0["family"], "rate": j0["rate"], "seeds": len(seeds)}
        stat, cache = {}, {}
        for m in methods:
            ss = [s for s in seeds if f"{m}|sse" in per_seed[s][1] or f"{m}|down" in per_seed[s][1]]
            if not ss:
                continue
            st = {"seeds": len(ss)}
            if f"{m}|sse" in per_seed[ss[0]][1]:
                sse = np.stack([per_seed[s][1][f"{m}|sse"] for s in ss])
                sae = np.stack([per_seed[s][1][f"{m}|sae"] for s in ss])
                crp = np.stack([per_seed[s][1][f"{m}|crps"] for s in ss])
                nn = np.stack([per_seed[s][1][f"{m}|n"] for s in ss])
                f_nrmse = lambda ix: np.mean(np.sqrt(sse[:, ix].sum(1) / np.maximum(nn[:, ix].sum(1), 1)))
                f_crps = lambda ix: np.mean(crp[:, ix].sum(1) / np.maximum(nn[:, ix].sum(1), 1))
                allix = np.arange(n_units)
                st["nrmse"], st["crps"] = float(f_nrmse(allix)), float(f_crps(allix))
                st["mae"] = float(np.mean(sae.sum(1) / np.maximum(nn.sum(1), 1)))
                st["nrmse_boot"] = np.array([f_nrmse(b) for b in boots])
                st["crps_boot"] = np.array([f_crps(b) for b in boots])
                st["nrmse_ci"] = np.percentile(st["nrmse_boot"], [2.5, 97.5]).tolist()
                st["crps_ci"] = np.percentile(st["crps_boot"], [2.5, 97.5]).tolist()
                st["per_seed_nrmse"] = [per_seed[s][0][m]["nrmse"] for s in ss]
                st["per_seed_crps"] = [per_seed[s][0][m]["crps"] for s in ss]
            if f"{m}|down" in per_seed[ss[0]][1]:
                outs = {s: per_seed[s][1][f"{m}|down"] for s in ss}
                full = {s: orc[s] for s in ss}
                fl = {s: per_seed[s][1]["Floor (zero fill)|down"] for s in ss}
                mm = lambda o, ix: np.nanmean([metric_from_units(MOD, D, test, o[s], ix, closed, classes) for s in ss])
                allix = np.arange(n_units)
                st["down"] = float(mm(outs, allix))
                st["down_full"], st["down_floor"] = float(mm(full, allix)), float(mm(fl, allix))
                den = st["down_full"] - st["down_floor"]
                st["recovery"] = float((st["down"] - st["down_floor"]) / den) if abs(den) > 1e-9 else float("nan")
                if MOD != "E2":
                    bb = boots[:300]
                    ck = ("full_floor", tuple(ss))
                    if ck not in cache:                                   # method-independent: computed once per setting
                        cache[ck] = (np.array([mm(full, b) for b in bb]), np.array([mm(fl, b) for b in bb]))
                    f_b, l_b = cache[ck]
                    a_b = np.array([mm(outs, b) for b in bb])
                    den_b = f_b - l_b
                    rb = np.where(np.abs(den_b) > 1e-9, (a_b - l_b) / np.where(np.abs(den_b) > 1e-9, den_b, 1.0), np.nan)
                    st["down_boot"] = a_b
                    st["recovery_ci"] = np.nanpercentile(rb, [2.5, 97.5]).tolist()
                    st["down_ci"] = np.percentile(st["down_boot"], [2.5, 97.5]).tolist()
                for k_ in ("fir", "stability_mean", "share_stable", "raw90_coverage"):
                    vals = [per_seed[s][0][m].get(k_) for s in ss if per_seed[s][0][m].get(k_) is not None]
                    if vals:
                        st[k_] = float(np.mean(vals))
            stat[m] = st
        if j0["rate"] == 0.5:
            tech_ = j0["family"].startswith("T")
            for m, st in stat.items():
                for met in ("nrmse", "crps"):
                    if f"{met}_boot" in st:
                        acc50[m][met].append((st[met], st[f"{met}_boot"], tech_))
                if st.get("recovery") is not None and np.isfinite(st["recovery"]):
                    acc50[m]["recovery"].append((st["recovery"], None, tech_))
                if st.get("down") is not None:
                    acc50[m]["down"].append((st["down"], st.get("down_boot"), tech_))
        # P versus the best baseline (lowest NRMSE; lowest CRPS) — paired bootstrap, Holm later
        base = [m for m in stat if m not in NOT_BASELINE and "nrmse" in stat[m]]
        cmp = {}
        if P_NAME in stat and base:
            for met in ("nrmse", "crps"):
                bb = min(base, key=lambda m: stat[m][met])
                diff = stat[P_NAME][f"{met}_boot"] - stat[bb][f"{met}_boot"]
                cmp[met] = {"best_baseline": bb, "p_value": stat[P_NAME][met], "baseline_value": stat[bb][met],
                            "diff": stat[P_NAME][met] - stat[bb][met], "diff_ci": np.percentile(diff, [2.5, 97.5]).tolist(),
                            "relative_pct": 100 * (stat[P_NAME][met] - stat[bb][met]) / stat[bb][met], "p": boot_p(diff)}
            dbase = [m for m in stat if m not in {P_NAME, "EvidenceDiff-Mal (no technique hypothesis)", "Floor (zero fill)"} and "down" in stat[m]]
            if MOD != "E2" and dbase and "down_boot" in stat.get(P_NAME, {}):
                bb = max(dbase, key=lambda m: stat[m]["down"])
                if "down_boot" in stat[bb]:
                    diff = stat[P_NAME]["down_boot"] - stat[bb]["down_boot"]
                    cmp["down"] = {"best_other": bb, "p_value": stat[P_NAME]["down"], "other_value": stat[bb]["down"],
                                   "diff": stat[P_NAME]["down"] - stat[bb]["down"], "diff_ci": np.percentile(diff, [2.5, 97.5]).tolist(),
                                   "p": boot_p(diff)}
        # conformal and abstention (seeds 0-2)
        cf = [per_seed[s][0].get("conformal") for s in seeds if per_seed[s][0].get("conformal")]
        if cf:
            rec["conformal"] = {a: {k: float(np.mean([c[a][k] for c in cf if k in c[a]])) for k in cf[0][a]} for a in cf[0]}
        ab = [per_seed[s][0].get("abstention") for s in seeds if per_seed[s][0].get("abstention")]
        if ab:
            rec["abstention"] = {k: float(np.nanmean([a_[k] for a_ in ab])) for k in ("accepted_cal", "accepted_test", "unit_fir_accepted", "unit_fir_all", "stability_mean")}
            rec["abstention"]["risk_coverage"] = np.nanmean([a_["risk_coverage"] for a_ in ab], 0).tolist()
        nh = [per_seed[s][0].get("EvidenceDiff-Mal (no technique hypothesis)") for s in seeds if per_seed[s][0].get("EvidenceDiff-Mal (no technique hypothesis)")]
        if nh:
            rec["no_hypothesis"] = {"nrmse": float(np.mean([x["nrmse"] for x in nh])), "crps": float(np.mean([x["crps"] for x in nh])),
                                    "with_hypothesis_nrmse_same_seeds": float(np.mean([per_seed[s][0][P_NAME]["nrmse"] for s in seeds[:len(nh)]]))}
        rec["methods"] = {m: {k: v for k, v in st.items() if not k.endswith("_boot")} for m, st in stat.items()}
        rec["comparison"] = cmp
        tests_mod["settings"][key] = rec
        for m, st in stat.items():
            summary_rows.append({"modality": MOD, "setting": key, "family": j0["family"], "rate": j0["rate"], "method": m,
                                 "seeds": st["seeds"], "nrmse": st.get("nrmse"), "nrmse_lo": (st.get("nrmse_ci") or [None])[0],
                                 "nrmse_hi": (st.get("nrmse_ci") or [None, None])[1], "crps": st.get("crps"),
                                 "crps_lo": (st.get("crps_ci") or [None])[0], "crps_hi": (st.get("crps_ci") or [None, None])[1],
                                 "mae": st.get("mae"), "down": st.get("down"), "down_full": st.get("down_full"),
                                 "down_floor": st.get("down_floor"), "recovery": st.get("recovery"),
                                 "recovery_lo": (st.get("recovery_ci") or [None])[0], "recovery_hi": (st.get("recovery_ci") or [None, None])[1],
                                 "fir": st.get("fir"), "stability": st.get("stability_mean"), "raw90_coverage": st.get("raw90_coverage")})
    # overall summary over the 50% settings: all families, and technique (anti-forensic) families only
    ov = {}
    for scope in ("all", "technique"):
        ov[scope] = {}
        for m, d_ in acc50.items():
            e = {}
            for met in ("nrmse", "crps"):
                v = [x for x in d_.get(met, []) if scope == "all" or x[2]]
                if v:
                    bs = np.mean([x[1] for x in v], 0)
                    e[met], e[f"{met}_ci"], e[f"{met}_settings"] = float(np.mean([x[0] for x in v])), np.percentile(bs, [2.5, 97.5]).tolist(), len(v)
                    e[f"_{met}_boot"] = bs
            for met in ("recovery", "down"):
                v = [x for x in d_.get(met, []) if scope == "all" or x[2]]
                if v:
                    e[met], e[f"{met}_settings"] = float(np.mean([x[0] for x in v])), len(v)
                    if met == "down" and all(x[1] is not None for x in v):
                        bs = np.mean([x[1] for x in v], 0)
                        e["down_ci"], e["_down_boot"] = np.percentile(bs, [2.5, 97.5]).tolist(), bs
            ov[scope][m] = e
        if P_NAME in ov[scope]:
            for met in ("nrmse", "crps"):
                cands = [m for m in ov[scope] if m not in NOT_BASELINE and f"_{met}_boot" in ov[scope][m]
                         and ov[scope][m][f"{met}_settings"] == ov[scope][P_NAME].get(f"{met}_settings")]
                if cands:
                    bb = min(cands, key=lambda m: ov[scope][m][met])
                    dlt = ov[scope][P_NAME][f"_{met}_boot"] - ov[scope][bb][f"_{met}_boot"]
                    ov[scope][f"comparison_{met}"] = {"best_baseline": bb, "diff": ov[scope][P_NAME][met] - ov[scope][bb][met],
                                                      "relative_pct": 100 * (ov[scope][P_NAME][met] - ov[scope][bb][met]) / ov[scope][bb][met],
                                                      "diff_ci": np.percentile(dlt, [2.5, 97.5]).tolist(), "p": boot_p(dlt)}
        if P_NAME in ov[scope] and "_down_boot" in ov[scope][P_NAME]:       # downstream: P against the best other method
            cands = [m for m in ov[scope] if m not in (P_NAME, "EvidenceDiff-Mal (no technique hypothesis)", "Floor (zero fill)")
                     and isinstance(ov[scope][m], dict) and "_down_boot" in ov[scope][m]
                     and ov[scope][m].get("down_settings") == ov[scope][P_NAME].get("down_settings")]
            if cands:
                bb = max(cands, key=lambda m: ov[scope][m]["down"])
                dlt = ov[scope][P_NAME]["_down_boot"] - ov[scope][bb]["_down_boot"]
                ov[scope]["comparison_down"] = {"best_other": bb, "diff": ov[scope][P_NAME]["down"] - ov[scope][bb]["down"],
                                                "diff_ci": np.percentile(dlt, [2.5, 97.5]).tolist(), "p": boot_p(dlt)}
        for m in list(ov[scope]):
            if isinstance(ov[scope][m], dict):
                for k_ in [k_ for k_ in ov[scope][m] if k_.startswith("_")]:
                    del ov[scope][m][k_]
    tests_mod["overall50"] = ov
    # Holm across settings for each comparison family
    for met in ("nrmse", "crps", "down"):
        keys = [k for k in tests_mod["settings"] if met in tests_mod["settings"][k]["comparison"]]
        if keys:
            adj = holm([tests_mod["settings"][k]["comparison"][met]["p"] for k in keys])
            for k, a in zip(keys, adj):
                tests_mod["settings"][k]["comparison"][met]["p_holm"] = float(a)
    # Wilcoxon over seeds x settings: P against each baseline (NRMSE and CRPS)
    wil = {}
    allm = sorted({m for k in tests_mod["settings"] for m in tests_mod["settings"][k]["methods"]} - NOT_BASELINE)
    for met in ("nrmse", "crps"):
        for m in allm:
            a, b = [], []
            for k in tests_mod["settings"]:
                ms = tests_mod["settings"][k]["methods"]
                if m in ms and P_NAME in ms and f"per_seed_{met}" in ms[m]:
                    n_ = min(len(ms[m][f"per_seed_{met}"]), len(ms[P_NAME][f"per_seed_{met}"]))
                    a += ms[P_NAME][f"per_seed_{met}"][:n_]
                    b += ms[m][f"per_seed_{met}"][:n_]
            if len(a) >= 6:
                dlt = np.array(a) - np.array(b)
                w = stats.wilcoxon(a, b)
                rk = stats.rankdata(np.abs(dlt))
                rb = (rk[dlt > 0].sum() - rk[dlt < 0].sum()) / rk.sum()
                wil[f"{met}|{m}"] = {"n_pairs": len(a), "p": float(w.pvalue), "rank_biserial": float(rb),
                                     "P_better_share": float((dlt < 0).mean()), "median_diff": float(np.median(dlt))}
    if wil:
        ks = list(wil)
        for k, a in zip(ks, holm([wil[k]["p"] for k in ks])):
            wil[k]["p_holm"] = float(a)
    tests_mod["wilcoxon"] = wil
    # DeLong (E1) and McNemar (E3) on seed-averaged scores, technique settings at 50%
    dl = {}
    for key, rec in tests_mod["settings"].items():
        if rec["rate"] != 0.5 or MOD == "E2":
            continue
        per_seed = R[key]
        ss = sorted(per_seed)
        avg = lambda m: np.mean([per_seed[s][1][f"{m}|down"] for s in ss if f"{m}|down" in per_seed[s][1]], 0)
        cands = [m for m in rec["methods"] if "down" in rec["methods"][m] and m not in (P_NAME, "EvidenceDiff-Mal (no technique hypothesis)")]
        if not cands or P_NAME not in rec["methods"]:
            continue
        other = max(cands, key=lambda m: rec["methods"][m]["down"])
        sp_, so_ = avg(P_NAME), avg(other)
        if MOD == "E1":
            u = np.unique(D["inc"][test])
            lab = D["has_label"][u]
            res_t = []
            for j, t in enumerate(D["tactics"]):
                y = D["Y_inc"][u][lab][:, j]
                r_ = delong(y, sp_[lab][:, j], so_[lab][:, j])
                if r_:
                    res_t.append({"tactic": t, "auc_P": r_[0], "auc_other": r_[1], "z": r_[2], "p": r_[3]})
            if res_t:
                adj = holm([x["p"] for x in res_t])
                for x, a in zip(res_t, adj):
                    x["p_holm"] = float(a)
            dl[key] = {"other": other, "tactics": res_t}
        else:
            ok = closed[test]
            yt = D["family"][test][ok]
            cp = classes[sp_[ok].argmax(1)] == yt
            co = classes[so_[ok].argmax(1)] == yt
            b_, c_ = int((cp & ~co).sum()), int((~cp & co).sum())
            p_ = float(stats.binomtest(b_, b_ + c_, 0.5).pvalue) if b_ + c_ > 0 else 1.0
            dl[key] = {"other": other, "P_only_correct": b_, "other_only_correct": c_, "p_exact": p_,
                       "acc_P": float(cp.mean()), "acc_other": float(co.mean())}
    if MOD == "E3" and dl:
        ks = list(dl)
        for k, a in zip(ks, holm([dl[k]["p_exact"] for k in ks])):
            dl[k]["p_holm"] = float(a)
    tests_mod["delong" if MOD == "E1" else "mcnemar"] = dl
    # temporal decay and Area Under Time (reconstruction NRMSE by period, mcar_cell@0.5)
    key = [k for k in tests_mod["settings"] if tests_mod["settings"][k]["family"] == "mcar_cell" and tests_mod["settings"][k]["rate"] == 0.5]
    if key:
        key = key[0]
        per_seed = R[key]
        ss = sorted(per_seed)
        if MOD == "E1":
            u = np.unique(D["inc"][test])
            period = np.array([D["incidents"][k]["year"] for k in u])
        elif MOD == "E2":                    # malicious records by malware year; benign records carry no year
            period = np.where(D["y"][test] == 1, D["year"][test], -1)
        else:
            dts = np.array([d_ or "2099-01-01" for d_ in D["report_date"][test]], dtype="datetime64[D]")
            q = np.quantile(dts.astype(int), [1 / 3, 2 / 3])
            period = np.digitize(dts.astype(int), q)
        decay = {}
        wp = per_seed[0][0].get("within_point") if 0 in per_seed else None
        for m in [P_NAME] + [x for x in ("kNN", "MICE", "DAE", "MIWAE", "Mean") if f"{x}|sse" in per_seed[ss[0]][1]]:
            vals = []
            for pval in np.unique(period):
                ix = np.where(period == pval)[0]
                if (MOD == "E2" and pval == -1) or len(ix) < (5 if MOD == "E1" else MIN_PERIOD):   # no year, or too few units
                    continue
                v = np.mean([np.sqrt(per_seed[s][1][f"{m}|sse"][ix].sum() / max(1, per_seed[s][1][f"{m}|n"][ix].sum()))
                             for s in ss if f"{m}|sse" in per_seed[s][1]])
                vals.append([str(pval), float(v), int(len(ix))])
            decay[m] = vals
        tests_mod["temporal"] = {"setting": key, "periods": decay, "within_period_P_nrmse": wp["nrmse"] if wp else None,
                                 "aut_P": float(np.mean([(a[1] + b[1]) / 2 for a, b in zip(decay[P_NAME][:-1], decay[P_NAME][1:])])) if len(decay[P_NAME]) > 1 else None}
    tests_all[MOD] = tests_mod
    (AG / f"tests_{MOD}.json").write_text(json.dumps(tests_mod, indent=1, default=float))

with open(AG / "summary_main.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary_rows[0]))
    w.writeheader()
    w.writerows(summary_rows)


# ------------------------------------------------------------------------------------------------ ablations
abl = {}
DKEY = {"E1": "macro_roc_auc", "E2": "roc_auc", "E3": "accuracy"}
for MOD in ("E1", "E2", "E3"):
    for var in ("notype", "noctx", "heldout", "eps", "nosupport"):     # nosupport: E3 seed 0 run before the support layer
        vd = runs / MOD / var
        if not vd.exists():
            continue
        rows = defaultdict(list)
        for sd in sorted(vd.glob("seed*")):
            s = int(sd.name[4:])
            for f in sorted((sd / "results").glob("[0-9][0-9]_*.json")):
                j = json.loads(f.read_text())
                tag = f"{j['family']}@{j['rate']}"
                mainf = list((runs / MOD / "main" / f"seed{s}" / "results").glob(f"*_{j['family'].replace('/', '-')}@{j['rate']}.json"))
                if not mainf:
                    continue
                jm = json.loads(mainf[0].read_text())
                rows[tag].append({"seed": s, "variant_nrmse": j[P_NAME]["nrmse"], "main_nrmse": jm[P_NAME]["nrmse"],
                                  "variant_crps": j[P_NAME]["crps"], "main_crps": jm[P_NAME]["crps"],
                                  "variant_cov": (j.get("conformal") or {}).get("0.1", {}).get("test_coverage"),
                                  "main_cov": (jm.get("conformal") or {}).get("0.1", {}).get("test_coverage"),
                                  "variant_down": (j[P_NAME].get("down") or {}).get(DKEY[MOD]),
                                  "main_down": (jm[P_NAME].get("down") or {}).get(DKEY[MOD])})
        if rows:
            allv = [r for v in rows.values() for r in v]
            dn = np.array([r["variant_nrmse"] - r["main_nrmse"] for r in allv])
            dc = np.array([r["variant_crps"] - r["main_crps"] for r in allv])
            ent = {"settings": {k: {kk: float(np.mean([r[kk] for r in v if r[kk] is not None])) if any(r[kk] is not None for r in v) else None
                                    for kk in ("variant_nrmse", "main_nrmse", "variant_crps", "main_crps", "variant_cov", "main_cov",
                                               "variant_down", "main_down")}
                                | {"seeds": len(v)} for k, v in rows.items()},
                   "pairs": len(allv), "mean_nrmse_change": float(dn.mean()), "mean_crps_change": float(dc.mean()),
                   "relative_nrmse_change_pct": float(100 * dn.mean() / np.mean([r["main_nrmse"] for r in allv]))}
            dd = [r["variant_down"] - r["main_down"] for r in allv if r["variant_down"] is not None and r["main_down"] is not None]
            if dd:
                ent["mean_down_change"], ent["down_pairs"] = float(np.mean(dd)), len(dd)
            if len(allv) >= 6 and np.any(dn != 0):
                ent["wilcoxon_nrmse_p"] = float(stats.wilcoxon(dn).pvalue)
                ent["wilcoxon_crps_p"] = float(stats.wilcoxon(dc).pvalue)
            abl[f"{MOD}|{var}"] = ent
(AG / "ablations.json").write_text(json.dumps(abl, indent=1, default=float))

# ------------------------------------------------------------------------------------------------ extras
ex = defaultdict(dict)
for f in sorted((runs / "extras").glob("*.json")):
    j = json.loads(f.read_text())
    ex[j["experiment"]][f"{j['modality']}|seed{j['seed']}"] = j
(AG / "extras.json").write_text(json.dumps(ex, indent=1, default=float))
print("aggregated:", {m: len(t["settings"]) for m, t in tests_all.items()}, "| ablations", list(abl), "| extras", {k: len(v) for k, v in ex.items()})
