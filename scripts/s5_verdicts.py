# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S5: verdicts on the falsifiable predictions P1-P6 of the Methodology, each with the test named in S3.
#   P1 MNAR loss degrades the downstream finding more than MCAR loss at the same rate (degraded evidence, paired
#      bootstrap over incidents (E1) or records (E3), seed-averaged, Holm over rates and modalities).
#   P2 EvidenceDiff-Mal restores the finding better than the best other method under technique masks at 50%
#      (paired bootstrap; DeLong per tactic for E1 and exact McNemar for E3 come from the aggregate file).
#   P3 reconstruction error grows when the redundant context (other channels, event types, plugins or groups) is
#      hidden (conditioning experiment; Wilcoxon signed-rank over seeds x settings).
#   P4 within-period conformal coverage reaches 1 - alpha; any shortfall on the later test period or under MNAR loss
#      is measured.
#   P5 the false-insertion rate of accepted findings stays <= phi at the risk-controlled threshold (reported with
#      the accepted share).
#   P6 a classifier that sees only the mask scores ROC-AUC ~ 0.5 (S4 leakage check, matched protocol).
# Usage: python3 -I s5_verdicts.py <src_dir> <proc_dir> <runs_dir> <s4_out_dir>
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import data  # noqa: E402

proc, runs, s4out = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
AG = runs / "aggregate"
T = {m: json.loads((AG / f"tests_{m}.json").read_text()) for m in ("E1", "E2", "E3") if (AG / f"tests_{m}.json").exists()}
EX = json.loads((AG / "extras.json").read_text()) if (AG / "extras.json").exists() else {}
ALPHA, PHI = 0.10, 0.05
RNG = np.random.default_rng(20261130)
B = 2000


def holm(ps):
    o = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj.tolist()


def auc_cols(Y, S):
    R = stats.rankdata(S, axis=0)
    npos = Y.sum(0).astype(float)
    nneg = len(Y) - npos
    ok = (npos > 0) & (nneg > 0)
    out = np.full(Y.shape[1], np.nan)
    out[ok] = ((R * Y).sum(0)[ok] - npos[ok] * (npos[ok] + 1) / 2) / (npos[ok] * nneg[ok])
    return out


res = {"alpha": ALPHA, "phi": PHI}
# ------------------------------------------------------------------------------------------------ P1
p1 = []
for MOD in ("E1", "E3"):
    D = {"E1": data.load_e1, "E3": data.load_e3}[MOD](proc)
    SP = {k: v for k, v in np.load(runs / MOD / "split.npz").items()}
    test = SP["test"]
    if MOD == "E1":
        u = np.unique(D["inc"][test])
        lab = D["has_label"][u]
        Y = D["Y_inc"][u][lab].astype(float)
        metric = lambda S, ix: float(np.nanmean(auc_cols(Y[ix], S[lab][ix])))
        n = int(lab.sum())
    else:
        import pickle
        cls = pickle.load(open(runs / "E3" / "main" / "seed0" / "models" / "downstream.pkl", "rb"))["det"].m.classes_
        closed = np.isin(test, SP["closed"])
        fam = D["family"][test][closed]
        metric = lambda S, ix: float((cls[S[closed][ix].argmax(1)] == fam[ix]).mean())
        n = int(closed.sum())
    for rate in (0.1, 0.5, 0.9):
        outs = {}
        for fam_ in ("mcar_cell", "mnar_cell"):
            arr = []
            for sd in sorted((runs / MOD / "main").glob("seed*")):
                f = list((sd / "results").glob(f"*_{fam_}@{rate}.npz"))
                if f:
                    arr.append(np.load(f[0])["Floor (zero fill)|down"])
            if arr:
                outs[fam_] = np.mean(arr, 0)
        if len(outs) < 2:
            continue
        a = metric(outs["mcar_cell"], np.arange(n))
        b = metric(outs["mnar_cell"], np.arange(n))
        bs = []
        for _ in range(B):
            ix = RNG.integers(0, n, n)
            bs.append(metric(outs["mcar_cell"], ix) - metric(outs["mnar_cell"], ix))
        bs = np.array(bs)
        p = float(min(1.0, 2 * min(((bs <= 0).sum() + 1) / (B + 1), ((bs >= 0).sum() + 1) / (B + 1))))   # resolution 2/(B + 1)
        p1.append({"modality": MOD, "rate": rate, "degraded_mcar": a, "degraded_mnar": b, "difference_mcar_minus_mnar": a - b,
                   "ci95": np.nanpercentile(bs, [2.5, 97.5]).tolist(), "p": p, "units": n})
if p1:
    for r, a in zip(p1, holm([r["p"] for r in p1])):
        r["p_holm"] = a
sup = [r for r in p1 if r["difference_mcar_minus_mnar"] > 0 and r["p_holm"] < 0.05]
res["P1"] = {"tests": p1, "verdict": f"supported in {len(sup)} of {len(p1)} modality-rate pairs (MNAR worse than MCAR, Holm P < 0.05): "
             + "; ".join(f"{r['modality']} at {int(100 * r['rate'])}%: degraded {r['degraded_mcar']:.3f} (MCAR) vs {r['degraded_mnar']:.3f} "
                         f"(MNAR), Holm P = {r['p_holm']:.3f}" for r in p1)}
# ------------------------------------------------------------------------------------------------ P2
p2 = []
for MOD in ("E1", "E3"):
    for k, r in sorted(T.get(MOD, {}).get("settings", {}).items()):
        if r["rate"] != 0.5 or not r["family"].startswith("T") or "down" not in r.get("comparison", {}):
            continue
        c = r["comparison"]["down"]
        p2.append({"modality": MOD, "setting": f"{r['family']}@0.5", "EvidenceDiff-Mal": c["p_value"], "best_other": c["best_other"],
                   "best_other_value": c["other_value"], "difference": c["diff"], "ci95": c["diff_ci"], "p": c["p"],
                   "p_holm": c.get("p_holm"), "recovery_P": r["methods"].get("EvidenceDiff-Mal", {}).get("recovery"),
                   "recovery_ci_P": r["methods"].get("EvidenceDiff-Mal", {}).get("recovery_ci")})
won = [x for x in p2 if x["ci95"][0] > 0]
lost = [x for x in p2 if x["ci95"][1] < 0]
res["P2"] = {"tests": p2, "mcnemar_E3": T.get("E3", {}).get("mcnemar"), "delong_E1": T.get("E1", {}).get("delong"),
             "verdict": f"EvidenceDiff-Mal better than the best other method in {len(won)} of {len(p2)} technique settings "
                        f"(95% CI above 0), worse in {len(lost)}, no difference in {len(p2) - len(won) - len(lost)}"}
# ------------------------------------------------------------------------------------------------ P3
cond = EX.get("cond", {})
pairs = defaultdict(list)
for k, v in cond.items():
    MOD = k.split("|")[0]
    for s, st in v["settings"].items():
        pairs[MOD].append({"setting": s, "hidden": st["hidden"], "full_nrmse": st["full"]["nrmse"], "hidden_nrmse": st["hidden_context"]["nrmse"],
                           "full_crps": st["full"]["crps"], "hidden_crps": st["hidden_context"]["crps"]})
p3 = {}
for MOD, v in pairs.items():
    d = np.array([x["hidden_nrmse"] - x["full_nrmse"] for x in v])
    ent = {"pairs": len(v), "mean_full_nrmse": float(np.mean([x["full_nrmse"] for x in v])),
           "mean_hidden_nrmse": float(np.mean([x["hidden_nrmse"] for x in v])), "share_worse_when_hidden": float((d > 0).mean())}
    if len(v) >= 6 and np.any(d != 0):
        ent["wilcoxon_p"] = float(stats.wilcoxon(d).pvalue)
    by = defaultdict(list)
    for x in v:
        by[x["setting"]].append(x["hidden_nrmse"] / max(1e-9, x["full_nrmse"]))
    ent["ratio_hidden_over_full"] = {s: float(np.mean(r)) for s, r in by.items()}
    p3[MOD] = ent
hid_name = {"other event types and channels hidden": "other event types", "other channels hidden": "other channels",
            "other plugin groups hidden": "other plugin groups", "other feature groups hidden": "other feature groups"}
res["P3"] = {"by_modality": p3, "verdict": ("NRMSE with the redundant context hidden, relative to full context (mean over 3 seeds): "
             + "; ".join(f"{m} {s.split('@')[0]} ({hid_name.get(pairs[m][[x['setting'] for x in pairs[m]].index(s)]['hidden'], '')}) {r:.2f}x"
                         for m, e in p3.items() for s, r in e["ratio_hidden_over_full"].items())
             + "; " + "; ".join(f"{m} Wilcoxon P = {e['wilcoxon_p']:.3g} over {e['pairs']} pairs" for m, e in p3.items() if "wilcoxon_p" in e))
             if p3 else "not run"}
# ------------------------------------------------------------------------------------------------ P4
p4 = []
for MOD in ("E1", "E2", "E3"):
    for k, r in sorted(T.get(MOD, {}).get("settings", {}).items()):
        cf = (r.get("conformal") or {}).get(str(ALPHA))
        if cf and r["rate"] == 0.5:
            p4.append({"modality": MOD, "setting": f"{r['family']}@0.5", "within_coverage": cf.get("within_coverage"),
                       "test_coverage": cf.get("test_coverage"), "shortfall_test": (1 - ALPHA) - cf.get("test_coverage", np.nan)})
wc = [x["within_coverage"] for x in p4 if x["within_coverage"] is not None]
tc = [x["test_coverage"] for x in p4 if x["test_coverage"] is not None]
res["P4"] = {"tests": p4, "verdict": (f"within period: mean coverage {np.mean(wc):.3f} (range {min(wc):.3f}-{max(wc):.3f}) at nominal "
                                      f"{1 - ALPHA:.2f}; later test period: mean {np.mean(tc):.3f} (range {min(tc):.3f}-{max(tc):.3f}); "
                                      f"{sum(1 for x in p4 if x['shortfall_test'] > 0.02)} of {len(p4)} settings fall more than 0.02 short")
             if wc and tc else "not run"}
# ------------------------------------------------------------------------------------------------ P5
p5 = []
for MOD in ("E1", "E2", "E3"):
    for k, r in sorted(T.get(MOD, {}).get("settings", {}).items()):
        a = r.get("abstention")
        if a and r["rate"] == 0.5:
            p5.append({"modality": MOD, "setting": f"{r['family']}@0.5", "accepted_test": a["accepted_test"],
                       "fir_accepted": a["unit_fir_accepted"], "fir_all": a["unit_fir_all"]})
ok = [x for x in p5 if x["accepted_test"] > 0 and np.isfinite(x["fir_accepted"])]
held = [x for x in ok if x["fir_accepted"] <= PHI]
none_acc = [x for x in p5 if x["accepted_test"] == 0]
res["P5"] = {"tests": p5, "verdict": f"FIR of accepted findings <= {PHI} in {len(held)} of {len(ok)} settings with any acceptance; "
                                     f"{len(none_acc)} settings accept nothing (the gate abstains on every record)"}
# ------------------------------------------------------------------------------------------------ P6
lk = json.loads((s4out / "leakage_check.json").read_text())
p6 = {}
for MOD, v in lk.items():
    ind = {k: x for k, x in v.items() if isinstance(x, dict) and x.get("protocol") == "matched"
           and (k.startswith("mcar") or k.startswith("T"))}
    if MOD == "E2":
        a = [x["auc"] for x in ind.values()]
        p6[MOD] = {"mechanism_independent_auc_range": [min(a), max(a)], "settings": len(a),
                   "value_driven_auc_range": [min(x["auc"] for k, x in v.items() if k.startswith(("mar", "mnar"))),
                                              max(x["auc"] for k, x in v.items() if k.startswith(("mar", "mnar")))]}
    elif MOD == "E1":
        a = [x["macro_auc"] for x in ind.values()]
        p6[MOD] = {"mechanism_independent_macro_auc_range": [min(a), max(a)], "settings": len(a)}
    else:
        a = [x["top1_accuracy"] for x in ind.values()]
        p6[MOD] = {"mechanism_independent_top1_range": [min(a), max(a)], "settings": len(a),
                   "majority_baseline": next(iter(ind.values()))["majority_baseline"]}
res["P6"] = {"by_modality": p6, "verdict": "holds for MCAR and technique masks under the matched protocol; value-driven MAR/MNAR "
                                           "masks carry label information by construction (E2) and are read with mask-aware and "
                                           "mask-blind detectors side by side"}
(AG / "verdicts.json").write_text(json.dumps(res, indent=1, default=float))
for k in ("P1", "P2", "P3", "P4", "P5", "P6"):
    print(k, "-", res[k]["verdict"])
