# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S6: Table 4 (comparison with published reconstruction and imputation methods; at most 10 rows) and
# Supplementary Table S2 (a: comparison literature; b: measured comparison with 95% CIs and paired tests; c: how each
# published method was reproduced). Measured values come from s6_comparison.json; reported values only from sources
# verified in the S6 Reference Verification Log. Editable Word tables, no colour, title above and notes below.
# Usage: python3 -I s6_tables.py <runs_dir> <out_dir>
import csv
import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

runs, outd = Path(sys.argv[1]), Path(sys.argv[2])
outd.mkdir(parents=True, exist_ok=True)
S = json.loads((runs / "aggregate" / "s6_comparison.json").read_text())
P = "EvidenceDiff-Mal"
G, M, C = "GAIN (original code)", "MIWAE (original code)", "CSDI (original code)"
MODS = ("E1", "E2", "E3")
PRIM = {"E1": "tactic macro ROC-AUC", "E2": "ROC-AUC", "E3": "family accuracy"}


def f3(v, d=3):
    return "—" if v is None or v != v else f"{v:.{d}f}"


def ci(e, k, d=3):
    if not e or e.get(k) is None:
        return "—"
    c = e.get(k + "_ci")
    return f"{e[k]:.{d}f} [{c[0]:.{d}f}, {c[1]:.{d}f}]" if c else f"{e[k]:.{d}f}"


def ov(MOD, m, scope="all"):
    return S[MOD]["overall50"][scope].get(m)


def trip(m, k):
    return " / ".join("n.s.‡" if (k == "recovery" and MOD == "E1") else f3((ov(MOD, m) or {}).get(k)) for MOD in MODS)


def e1_gap():
    v = [S["E1"]["per_setting"][k]["methods"][P] for k in S["E1"]["settings50"] if P in S["E1"]["per_setting"][k]["methods"]]
    return sum(x["down_full"] - x["down_floor"] for x in v) / len(v)


def best_baseline(MOD):
    cands = [k for k, e in S[MOD]["overall50"]["all"].items() if k not in (P, G, M, C) and "nrmse" in e and not k.startswith("Native")]
    return min(cands, key=lambda k: S[MOD]["overall50"]["all"][k]["nrmse"])


def full_down(MOD):
    for k in S[MOD]["settings50"]:
        e = S[MOD]["per_setting"][k]["methods"].get(P)
        if e and "down_full" in e:
            return e["down_full"]


def gain_iters():
    used, div = [], []
    for MOD in MODS:
        for sd, inf in S[MOD]["method_info"].get(G, {}).items():
            used.append(inf.get("iterations_used"))
            if inf.get("diverged_at"):
                div.append(inf["diverged_at"])
    return [u for u in used if u], div


bb = {MOD: best_baseline(MOD) for MOD in MODS}
gu, gd = gain_iters()
csdi_e2 = S["E2"]["csdi_subset_seed0"]
cs_txt = " / ".join(["—", f3(csdi_e2.get(C, {}).get("nrmse")) if csdi_e2 else "—", "—"])
cs_crps = " / ".join(["—", f3(csdi_e2.get(C, {}).get("crps")) if csdi_e2 else "—", "—"])
cs_rec = " / ".join(["—", f3((ov("E2", C) or {}).get("recovery")), "—"])
comp = {(c["modality"], c["scope"], c["other"], c["metric"]): c for MOD in MODS for c in S[MOD]["comparisons"]}


def rel(MOD, other, met, scope="all"):
    c = comp.get((MOD, scope, other, met))
    if not c:
        return None
    return c


cols = ["Method (venue, year)", "Family", "Basis of values", "NRMSE at 50% loss (E1 / E2 / E3)",
        "CRPS at 50% loss (E1 / E2 / E3)", "Recovery ratio R (E1 / E2 / E3)", "Uncertainty, provenance, remarks"]
rows = [
    {"m": "EvidenceDiff-Mal (this work)", "f": "Mask-conditioned denoising diffusion", "b": "Measured here; seeds 0–2",
     "n": trip(P, "nrmse"), "c": trip(P, "crps"), "r": trip(P, "recovery"),
     "u": "Conformal intervals and prediction sets; abstention; hash-chained ledger; outputs labelled inferred"},
    {"m": "Strongest S5 baseline (E1 " + bb["E1"] + "; E2 " + bb["E2"] + "; E3 " + bb["E3"] + ")", "f": "Classical or deep imputation",
     "b": "Measured here; seeds 0–2",
     "n": " / ".join(f3(ov(MOD, bb[MOD])["nrmse"]) for MOD in MODS), "c": " / ".join(f3(ov(MOD, bb[MOD])["crps"]) for MOD in MODS),
     "r": " / ".join("n.s.‡" if MOD == "E1" else f3(ov(MOD, bb[MOD]).get("recovery")) for MOD in MODS), "u": "No calibration or provenance"},
    {"m": "GAIN, original code (ICML, 2018) [GAIN]", "f": "Generative adversarial imputation", "b": "Measured here; original code; seeds 0–2",
     "n": trip(G, "nrmse"), "c": trip(G, "crps"), "r": trip(G, "recovery"),
     "u": (f"No uncertainty; diverged in every run (non-finite after {min(gd):,}–{max(gd):,} iterations); lowest-training-loss "
           f"state used ({min(gu):,}–{max(gu):,})") if gd else "No uncertainty model"},
    {"m": "MIWAE, original code (ICML, 2019) [MIWAE]", "f": "Importance-weighted variational autoencoder", "b": "Measured here; authors' code; seeds 0–2",
     "n": trip(M, "nrmse"), "c": trip(M, "crps"), "r": trip(M, "recovery"),
     "u": "Multiple imputation (importance resampling); no calibration"},
    {"m": "CSDI, original code (NeurIPS, 2021) [CSDI]", "f": "Conditional score-based diffusion", "b": "Measured here; original code; E2, seed 0†",
     "n": cs_txt, "c": cs_crps, "r": cs_rec, "u": "Probabilistic samples; no calibration"},
    {"m": "MTabGen (ACM TKDD, 2025) [MTabGen]", "f": "Transformer-conditioned diffusion", "b": "Reported",
     "merged": "Tabular benchmarks; one diffusion model for imputation and synthesis via dynamic masking (reported). Not run here.",
     "u": "No forensic provenance"},
    {"m": "DMDI, Tahir et al. (Cyber Secur. Appl., 2025) [DMDI]", "f": "Stacked denoising autoencoder with gradient boosting", "b": "Reported",
     "merged": "Intrusion-detection data (NSL-KDD, UNSW-NB15) with randomly simulated missing values; classifier performance improved after imputation (reported).",
     "u": "Random (MCAR-type) loss only"},
    {"m": "Janecek et al. (IEEE/ACM ICSE, 2025) [Janecek]", "f": "Diffusion (DiffWave, SSSD-S4, CSDI-S4)", "b": "Reported",
     "merged": "Kernel traces from nine Phoronix suites, events lost to buffer overflow; SSSD-S4 best by accuracy, perfect rate and ROUGE-L (reported).",
     "u": "Benign loss; no intervals"},
    {"m": "HunterAgent (arXiv preprint, 2026) [HunterAgent]", "f": "Neuro-symbolic agent with graph search", "b": "Reported (not peer reviewed)",
     "merged": "Attack-trace reconstruction under anti-forensics: mean F1 86.1%; precision ≥ 84% under 70% targeted log wiping; 95.7% of investigations halt safely (reported).",
     "u": "Verified and inferred layers, halting; no calibration"},
    {"m": "Complete evidence (upper bound) [MOTIF, MeMalDet]", "f": "—", "b": "Measured here and reported",
     "merged": (f"Our detectors on complete test evidence: E1 {PRIM['E1']} {f3(full_down('E1'))}, E2 {PRIM['E2']} {f3(full_down('E2'), 4)}, "
                f"E3 {PRIM['E3']} {f3(full_down('E3'))} (measured; R = 1 by definition). MOTIF LightGBM baseline: family accuracy 0.724 "
                f"(s.d. 0.021), five-fold stratified cross-validation over 2,964 files from 323 families (reported). MeMalDet: complete "
                f"memory evidence under temporal evaluation on the D2 data (reported; figures not restated)."),
     "u": "Reference, not a competitor"},
]
assert len(rows) <= 10
title = "Table 4. Comparison of EvidenceDiff-Mal with published reconstruction and imputation methods."
notes = ("Measured rows use the S5 protocol unchanged: the same training evidence (25 or 15 mask sets of training-period "
         "records), the same masked test evidence (test masks bit-identical to S5, checked against the S5 evidence-ledger hashes), "
         "K = 10 reconstructions per record and the fixed S5 downstream detectors. Values are means over the 50% settings of all "
         "mask families (E1 13, E2 11, E3 11) and over seeds 0–2; 95% confidence intervals (CIs) and paired bootstrap tests are given in "
         "Supplementary Table S2b; the CSDI values cover its seven settings (MCAR and the six memory technique masks), on which EvidenceDiff-Mal reaches the values given in Supplementary Table S2c. NRMSE, normalised root-mean-square error of the posterior median (z-scale); CRPS, continuous "
         "ranked probability score; R, recovery ratio of the downstream metric (ratio of means over settings; E1 tactic macro "
         "ROC-AUC, E2 malicious-versus-benign ROC-AUC, E3 family accuracy); ROC-AUC, area under the receiver operating "
         f"characteristic curve. ‡n.s., not shown: complete and degraded E1 evidence differ by only {e1_gap():.3f} in tactic macro "
         "ROC-AUC on average, which makes the E1 recovery ratio unstable (Table 3). †CSDI was run with 32 channels and 2 residual layers (original 64 and 4) and on the memory modality and seed 0 only, "
         "because sampling cost about 3–6 CPU-minutes per test setting on two virtual CPUs; feature attention over the 2,381 static "
         "features was not feasible. Reported rows come from other data and protocols and are not ranked against measured rows. "
         "GAIN, generative adversarial imputation nets; MIWAE, missing-data importance-weighted autoencoder; CSDI, conditional "
         "score-based diffusion models for imputation; DMDI, deep-learning-based missing-data imputation; MOTIF, malware reference "
         "dataset with ground-truth family labels; S5, Stage-5 baselines of Table 3. Bracketed names stand for the reference numbers "
         "assigned in the manuscript.")


def setup_doc(landscape=False, ttl="Table"):
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Times New Roman", Pt(11)
    sec = doc.sections[0]
    if landscape:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
    else:
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.5))
    doc.core_properties.author = "Rijvan Beg"
    doc.core_properties.title = ttl
    return doc


def header_repeat(t):
    trPr = t.rows[0]._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    trPr.append(h)


def table(doc, cols, rows_text, widths, size=7):
    t = doc.add_table(rows=1 + len(rows_text), cols=len(cols))
    t.style = "Table Grid"
    for j, c in enumerate(cols):
        cl = t.rows[0].cells[j]
        cl.text = ""
        r = cl.paragraphs[0].add_run(c)
        r.bold, r.font.size = True, Pt(size)
    for i, r in enumerate(rows_text, 1):
        for j, v in enumerate(r):
            cl = t.rows[i].cells[j]
            cl.text = ""
            cl.paragraphs[0].add_run(str(v)).font.size = Pt(size)
    for row in t.rows:
        for j, cl in enumerate(row.cells):
            cl.width = Cm(widths[j])
    header_repeat(t)
    return t


# ------------------------------------------------------------------ Table 4
t4_rows = []
for r in rows:
    if "merged" in r:
        t4_rows.append([r["m"], r["f"], r["b"], r["merged"], "", "", r["u"]])
    else:
        t4_rows.append([r["m"], r["f"], r["b"], r["n"], r["c"], r["r"], r["u"]])
g_rel = rel("E1", G, "crps"), rel("E2", G, "crps"), rel("E3", G, "crps")
m_rel = rel("E1", M, "crps"), rel("E2", M, "crps"), rel("E3", M, "crps")
desc_f = runs / "aggregate" / "table4_description.txt"
doc = setup_doc(False, "Table 4")
p = doc.add_paragraph()
p.add_run(title).bold = True
t = table(doc, cols, t4_rows, [2.5, 2.0, 1.6, 2.0, 2.0, 1.9, 4.0])
for i, r in enumerate(rows, 1):
    if "merged" in r:
        a = t.cell(i, 3).merge(t.cell(i, 5))
        a.text = ""
        a.paragraphs[0].add_run(r["merged"]).font.size = Pt(7)
doc.add_paragraph().add_run(notes).font.size = Pt(9)
if desc_f.exists():
    doc.add_paragraph(desc_f.read_text().strip())
doc.save(outd / "Table4_comparison_state_of_the_art.docx")
(outd / "table4.json").write_text(json.dumps({"title": title, "columns": cols, "rows": t4_rows, "notes": notes}, indent=1, ensure_ascii=False))
with open(outd / "table4.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(cols)
    w.writerows(t4_rows)

# ------------------------------------------------------------------ Supplementary Table S2
log = list(csv.DictReader(open(outd.parent / "logs" / "reference_verification_log_S6.csv", encoding="utf-8")))
use = {"GAIN": "Reproduced (original code), all modalities", "MIWAE": "Reproduced (authors' code), all modalities",
       "CSDI": "Reproduced (original code), E2 seed 0", "MTabGen": "Reported in Table 4", "DMDI": "Reported in Table 4",
       "Janecek2025": "Reported in Table 4", "HunterAgent": "Reported in Table 4", "MeMalDet": "Complete-evidence reference",
       "MOTIF": "Complete-evidence reference", "TabCSDI": "Not cited (workshop/preprint)"}
fam = {"GAIN": "GAN", "MIWAE": "Deep latent-variable model", "CSDI": "Conditional score-based diffusion", "DiffPuter": "Diffusion with EM",
       "SimpDM": "Diffusion with self-supervision", "ReMasker": "Masked autoencoder", "HyperImpute": "Iterative imputation with model search",
       "notMIWAE": "Deep latent-variable model (MNAR)", "MTabGen": "Transformer-conditioned diffusion", "DDPM-Perlin": "Diffusion (Perlin noise)",
       "tBN-CSDI": "Diffusion (CSDI variant)", "NewImp": "Diffusion / gradient flow", "DMDI": "Stacked DAE with gradient boosting",
       "Mangussi2025": "Robustness benchmark of imputers", "Janecek2025": "Diffusion trace reconstruction", "DDTR": "Guided diffusion trace recovery",
       "HunterAgent": "Neuro-symbolic agent", "Zaffran2023": "Conformal prediction with missing values", "Sun2023": "Review and benchmark",
       "Jager2021": "Benchmark", "MeMalDet": "Autoencoder features with stacked ensemble", "MOTIF": "Dataset with LightGBM baseline",
       "SSSD": "State-space diffusion", "HIVAE": "Variational autoencoder", "TDM": "Distribution matching", "Muzellec2020": "Optimal transport",
       "TabCSDI": "Diffusion (tabular CSDI)"}
code = {"GAIN": "github.com/jsyoon0823/GAIN (Apache-2.0)", "MIWAE": "github.com/pamattei/miwae (BSD-3-Clause)",
        "CSDI": "github.com/ermongroup/CSDI (MIT)", "DiffPuter": "github.com/hengruizhang98/DiffPuter (MIT)"}
s2a_cols = ["No.", "Method and reference", "Venue and index", "Family", "Verified at", "Code (licence)", "Use in this study"]
s2a = [[r["Ref #"], r["Full reference"], r["Index and quartile"], fam.get(r["Key"], ""), r["Verified at"], code.get(r["Key"], "not checked"),
        use.get(r["Key"], "Context (Supplementary only)")] for r in log]
s2b_cols = ["Modality", "Scope", "Method", "Seeds", "NRMSE [95% CI]", "CRPS [95% CI]", "Raw 90% coverage", "Downstream metric [95% CI]",
            "R [95% CI]", "False-insertion rate"]
s2b = []
for MOD in MODS:
    for scope in ("all", "technique"):
        for m in [P, bb[MOD], "MICE", "kNN", "DAE", "GAIN", "MIWAE", G, M, C, "Native-NaN LightGBM"]:
            e = S[MOD]["overall50"][scope].get(m)
            if not e or any(x[2] == m and x[0] == MOD and x[1] == scope for x in s2b):
                continue
            sd = "0" if m == C else "0–2"
            s2b.append([MOD, "all 50% settings" if scope == "all" else "technique masks, 50%", m, sd, ci(e, "nrmse"), ci(e, "crps"),
                        f3(e.get("raw90_coverage")), ci(e, "down", 4 if MOD == "E2" else 3), ci(e, "recovery"), f3(e.get("fir"))])
s2c_cols = ["Modality", "Scope", "Comparison", "Metric", "EvidenceDiff-Mal", "Other", "Difference [95% CI]", "Relative (%)", "P", "P (Holm)", "Seeds"]
s2c = []
for MOD in MODS:
    for c in S[MOD]["comparisons"]:
        s2c.append([MOD, c["scope"], f"{P} vs {c['other']}", c["metric"], f3(c["p_value"], 4), f3(c["other_value"], 4),
                    f"{c['diff']:+.4f} [{c['diff_ci'][0]:+.4f}, {c['diff_ci'][1]:+.4f}]",
                    "—" if c.get("relative_pct") is None else f"{c['relative_pct']:+.1f}", f"{c['p']:.3f}", f"{c.get('p_holm', float('nan')):.3f}", c["seeds"]])
info_rows = []
for MOD in MODS:
    for nm in (G, M, C):
        for sd, inf in sorted(S[MOD]["method_info"].get(nm, {}).items()):
            if nm == G:
                det = (f"iterations used {inf.get('iterations_used')} of {inf.get('iterations')}; "
                       f"{'non-finite at ' + str(inf['diverged_at']) if inf.get('diverged_at') else 'no divergence'}; "
                       f"hidden width {inf.get('h_dim')}; alpha {inf.get('alpha')}; hint {inf.get('hint_rate')}; batch {inf.get('batch_size')}")
            elif nm == M:
                det = (f"{inf.get('epochs')} epochs ({inf.get('steps'):,} steps), batch {inf.get('batch_size')}, K = {inf.get('K_train')} "
                       f"importance samples in training, L = {inf.get('L_impute')} for imputation, latent {inf.get('latent_d')}, hidden {inf.get('hidden')}")
            else:
                det = (f"{inf.get('iterations'):,} iterations, batch {inf.get('batch_size')}, {inf.get('channels')} channels, "
                       f"{inf.get('layers')} residual layers, {inf.get('num_steps')} diffusion steps, target strategy {inf.get('target_strategy')}")
            info_rows.append([MOD, nm, sd, det, f"{inf.get('n_params', 0):,}", f3(inf.get("train_s"), 1)])
s2d_cols = ["Modality", "Method", "Seed", "Training details", "Parameters", "Training time (s)"]
doc = setup_doc(True, "Supplementary Table S2")
p = doc.add_paragraph()
p.add_run("Supplementary Table S2. Comparison literature, measured comparison and reproduction details.").bold = True
doc.add_paragraph().add_run("a. Comparison literature (metadata verified at the publisher, proceedings or preprint page, or at Crossref/OpenAlex, on 29 November 2026).").italic = True
table(doc, s2a_cols, s2a, [1.0, 8.0, 4.2, 2.6, 3.6, 2.6, 2.6], size=6)
doc.add_paragraph().add_run("b. Measured comparison over the 50% settings (seeds 0–2; CSDI seed 0).").italic = True
table(doc, s2b_cols, s2b, [1.2, 2.2, 3.2, 1.0, 3.0, 3.0, 1.6, 3.2, 2.8, 1.6], size=6)
doc.add_paragraph().add_run("c. Paired comparisons of EvidenceDiff-Mal with the reproduced methods (two-sided paired bootstrap over test units; B = 10,000, downstream 300; Holm correction over all S6 comparisons).").italic = True
table(doc, s2c_cols, s2c, [1.2, 2.4, 4.6, 1.2, 1.8, 1.8, 4.0, 1.6, 1.2, 1.4, 1.0], size=6)
doc.add_paragraph().add_run("d. Reproduction details per run.").italic = True
table(doc, s2d_cols, info_rows, [1.2, 3.6, 1.2, 13.0, 2.0, 2.2], size=6)
doc.add_paragraph().add_run(
    "Notes: all measured values come from code run in this study; reported values come from the cited sources and are not "
    "comparable with measured values. NRMSE, CRPS, R and false-insertion rate as in Table 3. Raw 90% coverage is the share of "
    "held-out cells inside the 5th–95th percentile of the K = 10 reconstructions, before conformal calibration (only "
    "EvidenceDiff-Mal is conformally calibrated). The CSDI comparison in part c uses EvidenceDiff-Mal's seed-0 values on the same "
    "settings. GAIN's choice of training iteration used training data only. Code licences were read in the cloned "
    "repositories.").font.size = Pt(8)
doc.save(outd / "Supplementary_Table_S2_comparison.docx")
for nm, cc, rr in (("tableS2a_literature.csv", s2a_cols, s2a), ("tableS2b_measured.csv", s2b_cols, s2b),
                   ("tableS2c_paired_tests.csv", s2c_cols, s2c), ("tableS2d_reproduction.csv", s2d_cols, info_rows)):
    with open(outd / nm, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cc)
        w.writerows(rr)
print("Table 4:", len(rows), "rows; S2a", len(s2a), "S2b", len(s2b), "S2c", len(s2c), "S2d", len(info_rows))
for r in t4_rows:
    print(" | ".join(str(x) for x in r)[:230])
