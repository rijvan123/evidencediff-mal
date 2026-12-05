# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S5: captions and description paragraphs for Figs. 7-10 and the description of Table 3, written from the
# aggregated run files so that every number is traceable. Each number used is also written to numbers_provenance.csv
# (item, value, source file, key). Abbreviations are defined in every caption that uses them. Word counts are checked
# against R10 (caption <= 350 words, target 70-150; description 60-120 words).
# Usage: python3 -I s5_captions.py <runs_dir> <out_dir>
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

runs, outd = Path(sys.argv[1]), Path(sys.argv[2])
outd.mkdir(parents=True, exist_ok=True)
AG = runs / "aggregate"
P = "EvidenceDiff-Mal"
# NaN written by the Python side as a JSON value (never inside names such as "Native-NaN") becomes null
rd = lambda f: json.loads(re.sub(r"(?<=[:\[,])(\s*)-?(NaN|Infinity)(?=\s*[,\]\}])", r"\1null", Path(f).read_text())) if Path(f).exists() else {}
T = {m: rd(AG / f"tests_{m}.json") for m in ("E1", "E2", "E3")}
EX, F9B, F9C, NOTES = rd(AG / "extras.json"), rd(AG / "fig9b_summary.json"), rd(AG / "fig9c_summary.json"), rd(AG / "fig_notes.json")
PROV = []
AF = {"E1": "T1685.005", "E2": "T1014/missing", "E3": "T1027.002/missing"}
ABBR = {  # defined in every caption that uses them, in this order
    "E1": "E1, host telemetry (D1, Splunk attack_data)", "E2": "E2, volatile memory (D2, MemMal-D2024)",
    "E3": "E3, static portable-executable (PE) features (D4, MOTIF)", "D3": "D3, OTRF Security-Datasets",
    "MCAR": "MCAR, missing completely at random", "MAR": "MAR, missing at random", "MNAR": "MNAR, missing not at random",
    "NRMSE": "NRMSE, normalised root-mean-square error in training standard-deviation units",
    "CRPS": "CRPS, continuous ranked probability score", "ROC-AUC": "ROC-AUC, area under the receiver operating characteristic curve",
    "CI": "CI, confidence interval", "AUT": "AUT, area under time", "FIR": "FIR, false-insertion rate",
    "ATT&CK": "ATT&CK, MITRE Adversarial Tactics, Techniques and Common Knowledge (Enterprise v20.1)",
    "kNN": "kNN, k-nearest neighbours", "MICE": "MICE, multivariate imputation by chained equations",
    "DAE": "DAE, denoising autoencoder", "GAIN": "GAIN, generative adversarial imputation network",
    "MIWAE": "MIWAE, missing-data importance-weighted autoencoder (not-MIWAE, its self-masking variant)",
    "LOCF": "LOCF, last observation carried forward", "NaN": "NaN, not a number", "IQR": "IQR, interquartile range",
    "SHAP": "SHAP, Shapley additive explanations", "TA0": "tactics: TA0001 Initial Access, TA0002 Execution, TA0003 "
    "Persistence, TA0004 Privilege Escalation, TA0005 Stealth, TA0006 Credential Access, TA0007 Discovery, TA0008 Lateral "
    "Movement, TA0040 Impact, TA0112 Defense Impairment"}


def with_abbr(text):
    used = [v for k, v in ABBR.items() if re.search(r"(?<![\w-])" + re.escape(k) + (r"\d" if k == "TA0" else r"(?![\w])"), text)]
    return text + " " + "; ".join(used) + "."


def rec(item, value, src, key, fmt="{:.3f}"):
    s = fmt.format(value) if isinstance(value, (float, int, np.floating)) and not isinstance(value, bool) else str(value)
    PROV.append({"item": item, "value": s, "source": src, "key": key, "kind": "measured"})
    return s


def S(MOD, fam, rate=0.5):
    for k, r in T[MOD]["settings"].items():
        if r["family"] == fam and abs(r["rate"] - rate) < 1e-9:
            return k, r
    return None, None


n_seeds = {m: max(r["seeds"] for r in T[m]["settings"].values()) for m in T}
cap, desc = {}, {}
# ------------------------------------------------------------------------------------------------ Figure 7
k3, r3 = S("E3", "mcar_cell")
kt3, rt3 = S("E3", AF["E3"])
k1, r1 = S("E1", "mcar_cell")
s3, st3 = f"aggregate/tests_E3.json:settings/{k3}", f"aggregate/tests_E3.json:settings/{kt3}"
full3 = rec("Fig7 E3 complete accuracy", r3["methods"][P]["down_full"], s3, "methods/EvidenceDiff-Mal/down_full", "{:.2f}")
deg3 = rec("Fig7 E3 degraded accuracy MCAR50", r3["methods"]["Floor (zero fill)"]["down"], s3, "methods/Floor (zero fill)/down", "{:.2f}")
p3 = rec("Fig7 E3 P accuracy MCAR50", r3["methods"][P]["down"], s3, "methods/EvidenceDiff-Mal/down", "{:.2f}")
knn3 = rec("Fig7 E3 kNN accuracy MCAR50", r3["methods"]["kNN"]["down"], s3, "methods/kNN/down", "{:.2f}")
dae3 = rec("Fig7 E3 DAE accuracy MCAR50", r3["methods"]["DAE"]["down"], s3, "methods/DAE/down", "{:.2f}")
nat3 = rec("Fig7 E3 native accuracy MCAR50", r3["methods"]["Native-NaN indicator LR"]["down"], s3, "methods/Native-NaN indicator LR/down", "{:.2f}")
R3 = rec("Fig7 E3 P recovery MCAR50", r3["methods"][P]["recovery"], s3, "methods/EvidenceDiff-Mal/recovery", "{:.2f}")
R3c = [rec("Fig7 E3 P recovery MCAR50 CI", r3["methods"][P]["recovery_ci"][i], s3, f"methods/EvidenceDiff-Mal/recovery_ci[{i}]", "{:.2f}") for i in (0, 1)]
Rt = rec("Fig7 E3 P recovery T1027.002 50", rt3["methods"][P]["recovery"], st3, "methods/EvidenceDiff-Mal/recovery", "{:.2f}")
Rtc = [rec("Fig7 E3 P recovery T1027.002 CI", rt3["methods"][P]["recovery_ci"][i], st3, f"methods/EvidenceDiff-Mal/recovery_ci[{i}]", "{:.2f}") for i in (0, 1)]
RtD = rec("Fig7 E3 DAE recovery T1027.002 50", rt3["methods"]["DAE"]["recovery"], st3, "methods/DAE/recovery", "{:.2f}")
full1 = rec("Fig7 E1 complete tactic AUC", r1["methods"][P]["down_full"], f"aggregate/tests_E1.json:settings/{k1}", "methods/EvidenceDiff-Mal/down_full", "{:.2f}")
tw = {m: [0, 0, 0] for m in ("E1", "E2", "E3")}                           # technique masks at 50%: CRPS wins, NRMSE wins, total
for MOD in tw:
    for k, r in T[MOD]["settings"].items():
        if r["rate"] == 0.5 and r["family"].startswith("T") and "crps" in r["comparison"]:
            tw[MOD][0] += int(r["comparison"]["crps"]["diff_ci"][1] < 0)
            tw[MOD][1] += int(r["comparison"]["nrmse"]["diff_ci"][1] < 0)
            tw[MOD][2] += 1
nc, nn, nt = (sum(v[i] for v in tw.values()) for i in range(3))
PROV.append({"item": "Fig7d technique masks with lower CRPS (CI<0), per modality", "value": "; ".join(f"{m} {v[0]}/{v[2]}" for m, v in tw.items()),
             "source": "aggregate/tests_E*.json", "key": "settings/T*@0.5/comparison/crps/diff_ci", "kind": "measured"})
PROV.append({"item": "Fig7d technique masks with lower NRMSE (CI<0), per modality", "value": "; ".join(f"{m} {v[1]}/{v[2]}" for m, v in tw.items()),
             "source": "aggregate/tests_E*.json", "key": "settings/T*@0.5/comparison/nrmse/diff_ci", "kind": "measured"})
off = {f"{met.upper()} {m}": v for met in ("nrmse", "crps") for m, v in NOTES.get(f"fig7b_off_scale_{met}", {}).items()}
off_txt = (" Grey triangles in b mark curves above the axis (" + "; ".join(f"{m}: {', '.join(v)}" for m, v in off.items()) + ").") if off else ""
cap["Figure 7"] = with_abbr(
    "Figure 7. Degradation, reconstruction and comparison. "
    "(a) Downstream findings against the amount of loss: E3 closed-set family accuracy under MCAR loss and under T1027.002 "
    "(Software Packing) loss of feature groups, and E1 tactic macro ROC-AUC under MCAR loss and T1685.005 (Clear Windows "
    "Event Logs); complete evidence, degraded evidence (lost cells set to zero), the native missing-value model (E3 "
    "logistic regression with missing indicators; E1 LightGBM on NaN), kNN imputation and EvidenceDiff-Mal (findings from "
    "K = 10 inferred samples). (b) NRMSE (top) and CRPS (bottom) of every reconstruction method against the MCAR rate. "
    "(c) Recovery ratio R of E3 family accuracy at 50% loss (0, degraded; 1, complete evidence). (d) Change in NRMSE "
    "(circles) and CRPS (diamonds) of EvidenceDiff-Mal against the best baseline of each ATT&CK technique mask at 50%; "
    "filled, 95% CI below zero. Lines and points are means over "
    f"{n_seeds['E1']} seeds (MICE 3); bands and bars are bootstrap 95% CIs over test incidents (E1, n = 55; 44 with tactic "
    "labels) or records (E2, n = 2,002; E3, n = 297; 167 closed-set)." + off_txt)
desc["Figure 7"] = (
    f"Figure 7 shows what loss does to the findings and how much each method gives back. In panel a, at 50% MCAR loss E3 "
    f"family accuracy falls from {full3} to "
    f"{deg3}, and findings from EvidenceDiff-Mal's inferred samples reach {p3} (kNN {knn3}, DAE {dae3}, native model "
    f"{nat3}), a recovery ratio of {R3} (95% CI {R3c[0]}–{R3c[1]}); under packing loss it is {Rt} ({Rtc[0]}–{Rtc[1]}; DAE "
    f"{RtD}). E1 tactic attribution is near chance even on complete evidence (ROC-AUC {full1}). Panel d shows the trade-off: "
    f"EvidenceDiff-Mal had the lowest CRPS in {nc} of {nt} technique masks (E2 {tw['E2'][0]} of {tw['E2'][2]}, E3 "
    f"{tw['E3'][0]} of {tw['E3'][2]}, E1 {tw['E1'][0]} of {tw['E1'][2]}) but the lowest NRMSE in "
    f"{'none' if nn == 0 else nn} (objective O2).")
# ------------------------------------------------------------------------------------------------ Figure 8
aut = {m: T[m].get("temporal", {}).get("aut_P") for m in T}
autx = {m: rec(f"Fig8 AUT {m}", aut[m], f"aggregate/tests_{m}.json", "temporal/aut_P", "{:.2f}") for m in aut if aut[m] is not None}
d3f = [rd(p) for p in sorted((runs / "E1" / "main").glob("seed*/results/d3.json"))]
fa = "mcar_cell@0.5"
vals = {m: np.mean([f["settings"][fa][m]["nrmse"] for f in d3f if m in f["settings"][fa]]) for m in d3f[0]["settings"][fa] if "nrmse" in d3f[0]["settings"][fa][m]}
vals = {m: v for m, v in vals.items() if v is not None and np.isfinite(v)}
bn = min(vals, key=vals.get)
d3P = rec("Fig8 D3 P NRMSE MCAR50", vals[P], "E1/main/seed*/results/d3.json", f"settings/{fa}/EvidenceDiff-Mal/nrmse", "{:.1f}")
d3b = rec("Fig8 D3 best NRMSE MCAR50", vals[bn], "E1/main/seed*/results/d3.json", f"settings/{fa}/{bn}/nrmse", "{:.1f}")
d3auc = rec("Fig8 D3 complete AUC", float(np.mean([f["complete_macro_roc_auc"] for f in d3f])), "E1/main/seed*/results/d3.json", "complete_macro_roc_auc", "{:.2f}")
cov = [(r["conformal"]["0.1"]["test_coverage"], r["conformal"]["0.1"].get("within_coverage"), MOD, r["family"])
       for MOD in T for r in T[MOD]["settings"].values() if r["rate"] == 0.5 and r.get("conformal")]
ct = [rec("Fig8 test coverage min", min(c[0] for c in cov), "aggregate/tests_E*.json", "settings/*@0.5/conformal/0.1/test_coverage"),
      rec("Fig8 test coverage max", max(c[0] for c in cov), "aggregate/tests_E*.json", "settings/*@0.5/conformal/0.1/test_coverage")]
cw = [rec("Fig8 within coverage min", min(c[1] for c in cov if c[1] is not None), "aggregate/tests_E*.json", "settings/*@0.5/conformal/0.1/within_coverage"),
      rec("Fig8 within coverage max", max(c[1] for c in cov if c[1] is not None), "aggregate/tests_E*.json", "settings/*@0.5/conformal/0.1/within_coverage")]
low = min(cov)
lowx = rec("Fig8 lowest test coverage", low[0], f"aggregate/tests_{low[2]}.json", f"{low[3]}@0.5/conformal/0.1/test_coverage")
rcx = {}
for MOD in ("E1", "E2", "E3"):
    for fam in ("mcar_cell", "mnar_cell"):
        k_, r_ = S(MOD, fam)
        rc = np.array(r_["abstention"]["risk_coverage"], dtype=float)
        rc = rc[np.isfinite(rc[:, 1])]
        half = rc[np.argmin(np.abs(rc[:, 0] - 0.5)), 1]
        rcx[(MOD, fam)] = (rec(f"Fig8 risk at 0.5 {MOD} {fam}", half, f"aggregate/tests_{MOD}.json:settings/{k_}", "abstention/risk_coverage[~0.5]", "{:.2f}"),
                           rec(f"Fig8 risk at 1.0 {MOD} {fam}", rc[-1, 1], f"aggregate/tests_{MOD}.json:settings/{k_}", "abstention/risk_coverage[1.0]", "{:.2f}"))
cap["Figure 8"] = with_abbr(
    "Figure 8. Robustness, reliability and uncertainty of EvidenceDiff-Mal. "
    "(a) NRMSE at 50% MCAR loss by test period — E1 by year, E2 by malware year, E3 by report-date tercile (T1–T3), with "
    "the number of test units under each label — for EvidenceDiff-Mal, kNN, DAE and mean imputation; dotted line, "
    "EvidenceDiff-Mal on held-out training-period data; AUT, the mean error over the period curve. (b) Cross-source test: "
    "models trained on D1 reconstruct D3 under four masks at 50% (logarithmic axis). (c) Empirical against nominal "
    "coverage of split-conformal intervals (α = 0.05, 0.10, 0.20) under MCAR, MNAR and the primary anti-forensic mask at "
    "50% (E1 T1685.005; E2 T1014 Rootkit loss; E3 T1027.002 loss); filled, later test period; open, held-out "
    "training-period data (seed 0). (d) Risk–coverage: NRMSE of the reconstructions accepted when records are admitted in "
    f"order of interval width, at 50% MCAR and MNAR loss. Means over {n_seeds['E1']} seeds (a, b) or 3 seeds (c, d).")
desc["Figure 8"] = (
    f"Figure 8 asks whether reconstructions and their stated uncertainty hold beyond the training data. Panel a shows "
    f"error drifting with time (AUT {', '.join(f'{m} {v}' for m, v in autx.items())}). Panel b shows that nothing transfers "
    f"from D1 to D3: errors reach several standard deviations (EvidenceDiff-Mal {d3P}; best, {'interpolation' if bn == 'Linear interpolation' else bn}, "
    f"{d3b}) and complete evidence gives a tactic ROC-AUC of {d3auc}. In panel c, points on the diagonal mean honest "
    f"intervals: at α = 0.10 coverage was {cw[0]}–{cw[1]} within period and {ct[0]}–{ct[1]} later, lowest for {low[2]} "
    f"{low[3].split('/')[0]} ({lowx}). In panel d, admitting half the E2 records cut MCAR error from "
    f"{rcx[('E2', 'mcar_cell')][1]} to {rcx[('E2', 'mcar_cell')][0]}; for E3 the curve stays flat (objective O3).")
# ------------------------------------------------------------------------------------------------ Figure 9
gap = EX.get("gap", {})
grp = {"E1 log loss": ("E1", ("T1685.005", "T1685.001", "T1685")), "E1 artefacts": ("E1", ("T1690", "T1070.004", "T1070.006", "T1564.004")),
       "E2": ("E2", None), "E3": ("E3", None)}
g = {}
for name, (MOD, ts) in grp.items():
    rr = [v for k, v in gap.items() if k.startswith(MOD)]
    a = [np.mean([r["per_technique"][t]["roc_auc"] for r in rr]) for t in rr[0]["per_technique"] if ts is None or t in ts]
    g[name] = (rec(f"Fig9 gap {name} min", min(a), "aggregate/extras.json", f"gap/{MOD}|seed*/per_technique", "{:.2f}"),
               rec(f"Fig9 gap {name} max", max(a), "aggregate/extras.json", f"gap/{MOD}|seed*/per_technique", "{:.2f}"))
rep = [x["roc_auc"] for k, v in gap.items() if k.startswith("E1") for x in v.get("replays", []) if x["roc_auc"] is not None]
repx = rec("Fig9 replay gap AUC min", min(rep), "aggregate/extras.json", "gap/E1|seed*/replays/*/roc_auc", "{:.2f}")
dd = rec("Fig9b deviation degraded", F9B["mean_deviation_degraded"], "aggregate/fig9b_summary.json", "mean_deviation_degraded")
dr = rec("Fig9b deviation reconstructed", F9B["mean_deviation_reconstructed"], "aggregate/fig9b_summary.json", "mean_deviation_reconstructed")
cc = rec("Fig9c cell coverage", F9C["cell_conformal_coverage_alpha0.1"], "aggregate/fig9c_summary.json", "cell_conformal_coverage_alpha0.1", "{:.2f}")
cs_ = rec("Fig9c window conformal coverage", F9C["window_sum_conformal_coverage"], "aggregate/fig9c_summary.json", "window_sum_conformal_coverage", "{:.2f}")
cr_ = rec("Fig9c window raw coverage", F9C["window_sum_raw_5_95_coverage"], "aggregate/fig9c_summary.json", "window_sum_raw_5_95_coverage", "{:.2f}")
ab = {}
for MOD in ("E1", "E2", "E3"):
    k_, r_ = S(MOD, AF[MOD])
    ab[MOD] = rec(f"Fig9d accepted share {MOD}", r_["abstention"]["accepted_test"], f"aggregate/tests_{MOD}.json:settings/{k_}", "abstention/accepted_test", "{:.2f}")
k_, r_ = S("E3", AF["E3"])
fe3 = rec("Fig9d FIR accepted E3", r_["abstention"]["unit_fir_accepted"], f"aggregate/tests_E3.json:settings/{k_}", "abstention/unit_fir_accepted", "{:.3f}")
cap["Figure 9"] = with_abbr(
    "Figure 9. Anti-forensic evidence: gap and tamper detection, effect on findings and a replayed incident. "
    "(a) ROC-AUC of a detector that flags windows (E1) or records (E2, E3) whose evidence was removed or altered, for each "
    "ATT&CK technique mask at 50% (filled bars; mean, and range over 3 seeds) and for the destroyed windows of the three "
    "real D1 replays (hatched); T1070.006 (Timestomp), T1070.004 (File Deletion) and T1564.004 (NTFS File Attributes) "
    "are simulated. (b) Absolute deviation of incident tactic scores from their complete-evidence values under T1685.005 "
    f"at 50%, degraded against reconstructed (mean over {F9B['seeds']} seeds; rows ordered by the increase). (c) Replay "
    f"of the confirmed log clearing ({F9C['windows']} 30-s windows, {F9C['destroyed_windows']} with the Security channel "
    "destroyed): forwarded copy, observed evidence (blue, solid) and inferred evidence (orange, dashed median of K = 10 "
    "samples; hatched split-conformal band, α = 0.10, cell intervals summed to window totals). (d) Left, share of units "
    "with at least one inserted finding against the share of reconstructions accepted in order of interval width "
    "(primary anti-forensic mask at 50%); right, FIR per finding with K = 1, 2, 5 and 10 samples (all accepted); dotted, "
    "φ = 0.05; heat-map columns are ATT&CK tactics (TA identifiers).")
desc["Figure 9"] = (
    f"Figure 9 follows anti-forensic loss from detection to the report. In panel a, cleared or disabled logs are flagged "
    f"in E1 (ROC-AUC {g['E1 log loss'][0]}–{g['E1 log loss'][1]}; real replays ≥ {repx}), as is tampering in E2 and E3 "
    f"({g['E2'][0]}–{g['E3'][1]}), but hidden or deleted file artefacts barely are ({g['E1 artefacts'][0]}–"
    f"{g['E1 artefacts'][1]}). Panel b is a warning: with a weak tactic detector, inferred "
    f"evidence moved incident scores further from the complete-evidence values ({dr}) than empty cells did ({dd}). In "
    f"panel c the inferred volume runs below the forwarded copy; the conformal band covered {cs_} of destroyed windows "
    f"(raw samples {cr_}) and {cc} of cells, against 0.90. In panel d the gate accepted {ab['E3']} of E3 files with "
    f"insertion {fe3}, but no E1 window (objectives O1, O3).")
# ------------------------------------------------------------------------------------------------ Figure 10
led = list(EX.get("ledger", {}).values())
la = rec("Fig10 ledger append ms/1000", float(np.mean([x["append_ms_per_1000"] for x in led])), "aggregate/extras.json", "ledger/*/append_ms_per_1000", "{:,.0f}")
lb = rec("Fig10 ledger bytes/entry", float(np.mean([x["bytes_per_entry"] for x in led])), "aggregate/extras.json", "ledger/*/bytes_per_entry", "{:.0f}")
lt = rec("Fig10 ledger tamper detection min", float(min(min(x["tamper_detection_rate"].values()) for x in led)), "aggregate/extras.json", "ledger/*/tamper_detection_rate", "{:.2f}")
mia = EX.get("mia", {})
mx = {m: (rec(f"Fig10 MIA {m} min", min(r["methods"][m]["mia_auc"] for r in mia.values()), "aggregate/extras.json", f"mia/*/methods/{m}/mia_auc", "{:.2f}"),
          rec(f"Fig10 MIA {m} max", max(r["methods"][m]["mia_auc"] for r in mia.values()), "aggregate/extras.json", f"mia/*/methods/{m}/mia_auc", "{:.2f}"))
      for m in (P, "kNN")}
dep = EX.get("depend", {})
dv = {(k.split("|")[0], t): s["dependence_mean"] for k, v in dep.items() for t, s in v["per_technique"].items() if s.get("dependence_mean") is not None}
d_e1 = rec("Fig10 dependence E1 T1685.005", dv[("E1", "T1685.005")], "aggregate/extras.json", "depend/E1|seed0/per_technique/T1685.005/dependence_mean", "{:.2f}")
d_e3 = rec("Fig10 dependence E3 T1027.002", dv[("E3", "T1027.002/missing")], "aggregate/extras.json", "depend/E3|seed0/per_technique/T1027.002/missing/dependence_mean", "{:.2f}")
cost = EX.get("cost", {})
cx = {}
for k, v in cost.items():
    gg = [x for x in v["grid"] if x["S"] == 50 and x["K"] == 10]
    if gg:
        cx[k.split("|")[0]] = rec(f"Fig10 cost {k} S50 K10", gg[0]["ms_per_record"], "aggregate/extras.json", f"cost/{k}/grid/S=50,K=10/ms_per_record", "{:.0f}")
cap["Figure 10"] = with_abbr(
    "Figure 10. Provenance, privacy, explanation and cost. "
    "(a) Hash-chained ledger: time to append and to verify 1,000 entries, storage per entry, and the share of 200 "
    "tampering trials of each kind that verification detected (altered digest, deleted entry, swapped entries, an inferred "
    "entry relabelled as observed, truncated tail); timestamps are signed with a local key, not by an external "
    "time-stamping service. (b) Membership-inference ROC-AUC per method and modality (members, training records; "
    "non-members, held-out training-period records; score, reconstruction error under 50% MCAR loss); dot, mean over 3 "
    "seeds; line, range; dotted, no leakage. (c) Share of each finding's TreeSHAP attribution that falls on inferred cells "
    "(IQR bar, median tick, mean dot) for each technique mask at 50% (seed 0). (d) Sampling time per record against the "
    "number of denoising steps S for K = 1 and K = 10 samples on two virtual CPUs (seed-0 models, idle machine).")
desc["Figure 10"] = (
    f"Figure 10 measures what the forensic layer costs and protects. Panel a shows that ledgering every reconstruction "
    f"costs {la} ms per 1,000 entries and {lb} bytes each, and that verification caught every tampering trial, including "
    f"relabelling inferred evidence as observed (lowest rate {lt}). In panel b, membership-inference ROC-AUC was "
    f"{mx[P][0]}–{mx[P][1]} for EvidenceDiff-Mal against {mx['kNN'][0]}–{mx['kNN'][1]} for kNN, which copies training "
    f"records. Panel c shows how much a finding leans on inferred cells — {d_e1} for E1 log clearing, {d_e3} for E3 "
    f"packing — the figure a report must disclose. "
    + (f"Panel d gives {', '.join(f'{m} {v}' for m, v in sorted(cx.items()))} ms per record at S = 50, K = 10 (objective O3)." if cx else "(Objective O3.)"))
# ------------------------------------------------------------------------------------------------ Table 3
o = {m: T[m]["overall50"]["all"] for m in T}
parts = []
nm = lambda b: {"Linear interpolation": "interpolation"}.get(b, b)
for m in ("E1", "E2", "E3"):
    cn, cc_ = o[m]["comparison_nrmse"], o[m]["comparison_crps"]
    parts.append(f"{m} NRMSE {rec(f'T3 {m} NRMSE rel', cn['relative_pct'], f'aggregate/tests_{m}.json', 'overall50/all/comparison_nrmse/relative_pct', '{:+.1f}')}% "
                 f"against {nm(cn['best_baseline'])} (P = {cn['p']:.3f}), CRPS {rec(f'T3 {m} CRPS rel', cc_['relative_pct'], f'aggregate/tests_{m}.json', 'overall50/all/comparison_crps/relative_pct', '{:+.1f}')}% "
                 f"against {nm(cc_['best_baseline'])} (P = {cc_['p']:.3f})")
cd_ = T["E3"]["overall50"]["technique"].get("comparison_down")
desc["Table 3"] = (
    "Table 3 compares every method on the same masks, seeds and test units and shows what each part of EvidenceDiff-Mal "
    "contributes. Read a column down to rank the methods for one modality and metric; the comparison row gives "
    "EvidenceDiff-Mal's change against the strongest baseline: " + "; ".join(parts) + ". "
    + (f"Under E3 anti-forensic loss its family accuracy was {rec('T3 E3 accuracy diff', cd_['diff'], 'aggregate/tests_E3.json', 'overall50/technique/comparison_down/diff', '{:+.3f}')} "
       f"against {cd_['best_other']}. " if cd_ else "")
    + "Only EvidenceDiff-Mal pairs its reconstructions with calibrated coverage (objectives O2, O3).")
# ------------------------------------------------------------------------------------------------ checks and output
out = {k: {"caption": cap[k], "caption_words": len(cap[k].split()), "description": desc[k], "description_words": len(desc[k].split())} for k in cap}
out["Table 3"] = {"description": desc["Table 3"], "description_words": len(desc["Table 3"].split())}
(outd / "captions.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
(AG / "table3_description.txt").write_text(desc["Table 3"])
with open(outd / "numbers_provenance.csv", "w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=["item", "value", "source", "key", "kind"])
    wr.writeheader()
    wr.writerows(PROV)
for k, v in out.items():
    flag = (" CAPTION>350" if v.get("caption_words", 0) > 350 else "") + ("" if 60 <= v["description_words"] <= 120 else " DESC-OUT-OF-RANGE")
    print(k, v.get("caption_words"), v["description_words"], flag)
