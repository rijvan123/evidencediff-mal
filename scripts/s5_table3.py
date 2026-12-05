# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S5: Table 3 (main results and ablations) from the aggregated run files. Per method and modality: NRMSE and
# CRPS averaged over the 50% setting of every mask family; E3 closed-set family accuracy, recovery ratio and
# false-insertion rate averaged over the technique (anti-forensic) settings at 50%; interval coverage at nominal 90%
# (conformal for EvidenceDiff-Mal, raw sample interval for the other stochastic methods). 95% bootstrap CIs for
# EvidenceDiff-Mal, the paired comparison with the best baseline, and the ablation changes with Wilcoxon P values.
# Editable, colour-free Word table with title above, notes below and the description paragraph; CSV and JSON copies.
# Usage: python3 -I s5_table3.py <runs_dir> <out_dir>
import csv
import json
import sys
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

runs, outd = Path(sys.argv[1]), Path(sys.argv[2])
outd.mkdir(parents=True, exist_ok=True)
AG = runs / "aggregate"
T = {m: json.loads((AG / f"tests_{m}.json").read_text()) for m in ("E1", "E2", "E3") if (AG / f"tests_{m}.json").exists()}
AB = json.loads((AG / "ablations.json").read_text()) if (AG / "ablations.json").exists() else {}
P = "EvidenceDiff-Mal"
TIERS = [("R0", ["Complete evidence", "Floor (zero fill)", "Native-NaN LightGBM", "Native-NaN XGBoost", "Native-NaN indicator LR"]),
         ("R1", ["Mean", "Median", "kNN", "MICE", "MissForest", "LOCF", "Linear interpolation"]),
         ("R2", ["DAE", "GAIN", "MIWAE", "not-MIWAE"]), ("P", [P])]
SHORT = {"Floor (zero fill)": "Degraded (zero fill)", "Native-NaN LightGBM": "Native NaN, LightGBM",
         "Native-NaN XGBoost": "Native NaN, XGBoost", "Native-NaN indicator LR": "Native NaN, indicator LR",
         "Linear interpolation": "Interpolation"}
DASH = "–"


def ov(MOD, scope="all"):
    return T.get(MOD, {}).get("overall50", {}).get(scope, {})


def num(v, d=3):
    return DASH if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def with_ci(v, ci, d=3):
    return num(v, d) if not ci else f"{num(v, d)}\n({num(ci[0], d)}–{num(ci[1], d)})"


def tech50(MOD):
    return [r for r in T.get(MOD, {}).get("settings", {}).values() if r["rate"] == 0.5 and r["family"].startswith("T")]


def all50(MOD):
    return [r for r in T.get(MOD, {}).get("settings", {}).values() if r["rate"] == 0.5]


def mean_of(rs, f):
    v = [f(r) for r in rs]
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


def coverage(m):
    out = []
    for MOD in ("E1", "E2", "E3"):
        if m == P:
            v = mean_of(all50(MOD), lambda r: (r.get("conformal") or {}).get("0.1", {}).get("test_coverage"))
        else:
            v = mean_of(all50(MOD), lambda r: r["methods"].get(m, {}).get("raw90_coverage"))
        out.append(num(v, 2))
    return DASH if all(x == DASH for x in out) else "/".join(out)


cols = ["Tier", "Method", "E1 NRMSE", "E1 CRPS", "E2 NRMSE", "E2 CRPS", "E3 NRMSE", "E3 CRPS",
        "E3 accuracy (AF)", "E3 R (AF)", "E3 FIR (AF)", "Coverage E1/E2/E3"]
rows = []
for tier, ms in TIERS:
    for m in ms:
        r = {"Tier": tier, "Method": SHORT.get(m, m)}
        for MOD in ("E1", "E2", "E3"):
            for met in ("nrmse", "crps"):
                e = ov(MOD).get(m, {})
                r[f"{MOD} {met.upper()}"] = with_ci(e.get(met), e.get(f"{met}_ci") if m == P else None) if met in e else DASH
        et = ov("E3", "technique")
        if m == "Complete evidence":
            r["E3 accuracy (AF)"] = num(mean_of(tech50("E3"), lambda x: x["methods"].get(P, {}).get("down_full")))
            r["E3 R (AF)"] = "1 (def.)"
        elif m == "Floor (zero fill)":
            r["E3 accuracy (AF)"] = num(mean_of(tech50("E3"), lambda x: x["methods"].get(P, {}).get("down_floor")))
            r["E3 R (AF)"] = "0 (def.)"
        else:
            e = et.get(m, {})
            r["E3 accuracy (AF)"] = with_ci(e.get("down"), e.get("down_ci") if m == P else None) if "down" in e else DASH
            rs_ = [x for x in tech50("E3") if x["methods"].get(m, {}).get("down") is not None]
            if rs_:                                   # ratio of means over the settings (stable where loss barely hurts)
                a_ = np.mean([x["methods"][m]["down"] for x in rs_])
                f_ = np.mean([x["methods"][P]["down_full"] for x in rs_])
                l_ = np.mean([x["methods"][P]["down_floor"] for x in rs_])
                r["E3 R (AF)"] = num((a_ - l_) / (f_ - l_), 2) if abs(f_ - l_) > 1e-9 else DASH
            else:
                r["E3 R (AF)"] = DASH
        r["E3 FIR (AF)"] = num(mean_of(tech50("E3"), lambda x: x["methods"].get(m, {}).get("fir")))
        r["Coverage E1/E2/E3"] = coverage(m)
        if any(r[c] != DASH for c in cols[2:]):
            rows.append(r)
cmp_row = {"Tier": "", "Method": "EvidenceDiff-Mal vs best baseline: change, %\n(best baseline; P)"}
for MOD in ("E1", "E2", "E3"):
    for met in ("nrmse", "crps"):
        c = ov(MOD).get(f"comparison_{met}")
        cmp_row[f"{MOD} {met.upper()}"] = f"{c['relative_pct']:+.1f}\n({SHORT.get(c['best_baseline'], c['best_baseline'])}; {c['p']:.3f})" if c else DASH
c = ov("E3", "technique").get("comparison_down")
cmp_row["E3 accuracy (AF)"] = (f"{c['diff']:+.3f}\n({SHORT.get(c['best_other'], c['best_other'])}; {c['p']:.3f})") if c else DASH
for k in ("E3 R (AF)", "E3 FIR (AF)", "Coverage E1/E2/E3"):
    cmp_row[k] = ""
rows.append(cmp_row)
names = {"notype": "No mask-type embedding", "noctx": "No neighbouring windows", "heldout": "Technique held out of training",
         "eps": "ε- instead of v-prediction", "nosupport": "No discrete-support layer (seed 0)"}
for key, v in sorted(AB.items(), key=lambda kv: (list(names).index(kv[0].split("|")[1]) if kv[0].split("|")[1] in names else 9, kv[0])):
    MOD, var = key.split("|")
    r = {"Tier": "Ablation", "Method": f"{names.get(var, var)} [{MOD}]"}
    for c_ in cols[2:]:
        r[c_] = ""
    main_c = np.mean([s["main_crps"] for s in v["settings"].values()])
    r[f"{MOD} NRMSE"] = f"{v['relative_nrmse_change_pct']:+.1f}%" + (f"\n(P = {v['wilcoxon_nrmse_p']:.3g})" if "wilcoxon_nrmse_p" in v else "")
    r[f"{MOD} CRPS"] = f"{100 * v['mean_crps_change'] / max(1e-9, main_c):+.1f}%" + (f"\n(P = {v['wilcoxon_crps_p']:.3g})" if "wilcoxon_crps_p" in v else "")
    if MOD == "E3" and v.get("mean_down_change") is not None:
        r["E3 accuracy (AF)"] = f"{v['mean_down_change']:+.3f} (all)"
    rows.append(r)
n_set = {MOD: len(all50(MOD)) for MOD in T}
n_tech = len(tech50("E3"))
seeds = {MOD: max((r["seeds"] for r in T[MOD]["settings"].values()), default=0) for MOD in T}
title = "Table 3. Main results and ablations."
notes = (f"NRMSE, normalised root-mean-square error of the posterior median, and CRPS, continuous ranked probability score, both "
         f"in training standard-deviation units on cells that were acquired and then lost or tampered, averaged over the 50% "
         f"setting of every mask family (E1 {n_set.get('E1', 0)}, E2 {n_set.get('E2', 0)}, E3 {n_set.get('E3', 0)} settings); lower is better. "
         f"E3 accuracy, closed-set family accuracy; R, recovery ratio (equation (16)) of the mean accuracy over the settings, 1 for "
         f"complete and 0 for degraded evidence; "
         f"FIR, false-insertion rate of family findings (equation (15)); all three averaged over the {n_tech} E3 technique "
         f"(anti-forensic, AF) settings at 50%. E1 and E2 have no R: on the 2025–2026 E1 test incidents the tactic detector "
         f"reaches a macro ROC-AUC of only about 0.57 on complete evidence, so complete and degraded evidence cannot be told "
         f"apart, and benign-versus-malicious detection on D2 is a capture artefact. Coverage: share of scored cells inside the "
         f"90% interval — split-conformal for EvidenceDiff-Mal, raw 5–95% sample interval for the other stochastic methods. "
         f"Values are means over seeds ({', '.join(f'{m} {s}' for m, s in seeds.items())}; MICE seeds 0–2); parentheses under "
         f"EvidenceDiff-Mal give bootstrap 95% CIs over incidents (E1) or records (E2, E3), with 1,000 resamples (300 for "
         f"accuracy) shared by all methods. The comparison row gives the relative change against the baseline with the lowest "
         f"mean (highest for accuracy) and the two-sided paired-bootstrap P value (resolution 0.002, accuracy 0.007). Ablation "
         f"rows give the mean change of EvidenceDiff-Mal against the main model on the same seeds and settings, with the "
         f"Wilcoxon signed-rank P over seeds × settings. R0, no reconstruction; R1, classical imputation; R2, deep generative "
         f"imputation; P, proposed; kNN, k-nearest neighbours; MICE, multivariate imputation by chained equations; LOCF, last "
         f"observation carried forward; DAE, denoising autoencoder; GAIN, generative adversarial imputation network; MIWAE, "
         f"missing-data importance-weighted autoencoder; NaN, not a number; LR, logistic regression. All values measured.")
(outd / "table3.json").write_text(json.dumps({"title": title, "columns": cols, "rows": rows, "notes": notes}, indent=1, ensure_ascii=False))
with open(outd / "table3.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows([{k: v.replace("\n", " ") for k, v in r.items()} for r in rows])
doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Times New Roman", Pt(11)
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Cm(2.5))
doc.core_properties.author = "Rijvan Beg"
doc.core_properties.title = "Table 3"
p = doc.add_paragraph()
p.add_run(title).bold = True
t = doc.add_table(rows=1 + len(rows), cols=len(cols))
t.style = "Table Grid"
widths = [1.0, 2.6] + [1.25] * 6 + [1.35, 1.0, 1.0, 1.35]
for j, c in enumerate(cols):
    cl = t.rows[0].cells[j]
    cl.text = ""
    rr = cl.paragraphs[0].add_run(c)
    rr.bold, rr.font.size = True, Pt(7)
for i, r in enumerate(rows, 1):
    for j, c in enumerate(cols):
        cl = t.rows[i].cells[j]
        cl.text = ""
        cl.paragraphs[0].add_run(str(r[c])).font.size = Pt(7)
for row in t.rows:
    for j, cl in enumerate(row.cells):
        cl.width = Cm(widths[j])
trPr = t.rows[0]._tr.get_or_add_trPr()
h = OxmlElement("w:tblHeader")
h.set(qn("w:val"), "true")
trPr.append(h)
doc.add_paragraph().add_run(notes).font.size = Pt(9)
desc_f = AG / "table3_description.txt"
if desc_f.exists():
    doc.add_paragraph(desc_f.read_text().strip())
doc.save(outd / "Table3_main_results_ablations.docx")
print(f"Table 3: {len(rows)} rows x {len(cols)} columns")
for r in rows:
    print(" | ".join(str(r[c]).replace("\n", " ") for c in cols))
