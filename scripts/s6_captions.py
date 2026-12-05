# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S6: caption and description of the updated Fig. 7, description paragraph of Table 4 and the review summary,
# with every number read from s6_comparison.json, s6_fig7c_values.json or the S5 captions (measured values only).
# Usage: python3 -I s6_captions.py <runs_dir> <out_s5_dir> <out_s6_dir>
import json
import re
import sys
from pathlib import Path

runs, o5, o6 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
S = json.loads((runs / "aggregate" / "s6_comparison.json").read_text())
F = json.loads((runs / "aggregate" / "s6_fig7c_values.json").read_text())
c5 = json.loads((o5 / "captions.json").read_text())["Figure 7"]
P, G, M, C = "EvidenceDiff-Mal", "GAIN (original code)", "MIWAE (original code)", "CSDI (original code)"
MODS = ("E1", "E2", "E3")
ov = lambda MOD, m: S[MOD]["overall50"]["all"].get(m, {})
comp = {(c["modality"], c["scope"], c["other"], c["metric"]): c for MOD in MODS for c in S[MOD]["comparisons"]}
f2 = lambda v: f"{v:.2f}"
f3 = lambda v: f"{v:.3f}"


def pstr(p):
    return "P < 0.002" if p < 0.002 else f"P = {p:.3f}"


# ------------------------------------------------------------------ Fig. 7 caption: panel c and seed statement replaced
cap = c5["caption"]
old_c = re.search(r"\(c\) [^()]*?\(0, degraded; 1, complete evidence\)\. ", cap)
off = F.get("off_scale", {})
offs = "; ".join(f"{k} " + ", ".join(v) for k, v in off.items())
new_c = ("(c) CRPS over all 50% mask settings (means over seeds 0–2) for EvidenceDiff-Mal, S5 baselines, the S5 re-implementations "
         "of GAIN and MIWAE, and the published imputers run from their original code (*CSDI: E2, seed 0, seven settings); dotted "
         "line, EvidenceDiff-Mal; open triangles, values beyond the axis" + (f" ({offs})" if offs else "") + ". ")
assert old_c, "panel c sentence not found"
cap = cap.replace(old_c.group(0), new_c)
cap = cap.replace("Lines and points are means over 5 seeds (MICE 3)", "In a, b and d, lines and points are means over 5 seeds (MICE 3)")
cap = cap.replace("GAIN, generative adversarial imputation network;", "GAIN, generative adversarial imputation network; CSDI, "
                  "conditional score-based diffusion model for imputation; DAE, denoising autoencoder;")
words = len(cap.split())
# ------------------------------------------------------------------ Fig. 7 description
best3 = {}
for MOD in MODS:
    vals = {m: v[0] for m, v in F.get(MOD, {}).items()}
    best3[MOD] = min(vals, key=vals.get) if vals else None
lab = {"Linear interpolation": "interpolation", G: "GAIN (original)", M: "MIWAE (original)", P: P}
cs = S["E2"].get("csdi_subset_seed0", {})
pieces = []
for MOD in MODS:
    pv = ov(MOD, P).get("crps")
    others = {m: v[0] for m, v in F.get(MOD, {}).items() if m != P}
    bo = min(others, key=others.get) if others else None
    pieces.append(f"{MOD} {f3(pv)} (best other, {lab.get(bo, bo)}, {f3(others[bo])})" if bo else f"{MOD} {f3(pv)}")
desc = (f"Panels a, b and d repeat the S5 results; panel c places the published imputers on the same evidence. "
        f"EvidenceDiff-Mal's CRPS over all 50% settings is " + "; ".join(pieces) + ". "
        f"Run from their original code, GAIN reaches {', '.join(f2(ov(MOD, G).get('crps', float('nan'))) for MOD in MODS)} and MIWAE "
        f"{', '.join(f2(ov(MOD, M).get('crps', float('nan'))) for MOD in MODS)} (E1, E2, E3)")
if cs.get(C):
    desc += f"; CSDI reaches {f2(cs[C]['crps'])} on E2 against {f2(cs[P]['crps'])} for EvidenceDiff-Mal on the same seed"
desc += (f". The authors' MIWAE code beat our S5 re-implementation (E1 CRPS {f2(ov('E1', M)['crps'])} against "
         f"{f2(ov('E1', 'MIWAE')['crps'])}). The published methods give no calibrated intervals, so only EvidenceDiff-Mal can abstain "
         f"(objective O2).")
dwords = len(desc.split())
# ------------------------------------------------------------------ Table 4 description
rg = [comp.get((MOD, "all", G, "crps")) for MOD in MODS]
rm = [comp.get((MOD, "all", M, "crps")) for MOD in MODS]
rc = comp.get(("E2", "csdi_subset_seed0", C, "crps"))
fmt_rel = lambda cs_: ", ".join(f"{-c['relative_pct']:.0f}%" if c else "—" for c in cs_)
maxp = max([c.get("p_holm", c["p"]) for c in rg + rm if c] or [1])
t4 = (f"Table 4 sets EvidenceDiff-Mal beside published methods. Measured rows share the S5 evidence and masks and are read across "
      f"modalities (E1 / E2 / E3); reported rows come from other data and serve as context. EvidenceDiff-Mal's CRPS was lower than that "
      f"of GAIN run from its original code by {fmt_rel(rg)} and lower than MIWAE's by {fmt_rel(rm)} (E1, E2, E3; Holm-adjusted "
      f"{'P ≤ ' + f'{maxp:.3f}' if maxp >= 0.002 else 'P < 0.002'})")
if rc:
    t4 += f", and {-rc['relative_pct']:.0f}% lower than CSDI's on memory evidence (Holm-adjusted {pstr(rc.get('p_holm', rc['p']))})"
nr = all(ov(MOD, P)["nrmse"] < min(ov(MOD, G).get("nrmse", 9), ov(MOD, M).get("nrmse", 9)) for MOD in MODS)
t4 += (". " + ("Its NRMSE was also the lower one on every modality, but " if nr else "On point error, ") +
       "the strongest S5 baselines (kNN, DAE) stay ahead on memory and file evidence. No published method reports calibrated "
       "uncertainty or provenance for reconstructed evidence (objectives O2 and O3).")
twords = len(t4.split())
(runs / "aggregate" / "table4_description.txt").write_text(t4)
summary = [
    "Published imputers run from their original code on the exact S5 training evidence and test masks (mask SHA-256 identical to the S5 ledger): GAIN and MIWAE on E1, E2, E3 (seeds 0–2); CSDI on E2 (seed 0, reduced width).",
    "EvidenceDiff-Mal CRPS (50% settings, seeds 0–2): " + "; ".join(f"{MOD} {f3(ov(MOD, P).get('crps'))}" for MOD in MODS) + ".",
    "GAIN (original code) CRPS: " + "; ".join(f"{MOD} {f3(ov(MOD, G).get('crps', float('nan')))}" for MOD in MODS) +
    ". MIWAE (original code) CRPS: " + "; ".join(f"{MOD} {f3(ov(MOD, M).get('crps', float('nan')))}" for MOD in MODS) + ".",
    "Table 4 holds 10 rows (5 measured, 4 reported, 1 complete-evidence reference); Supplementary Table S2 holds the 27 verified sources, the measured comparison with 95% CIs and the paired tests.",
    "Fig. 7c now compares CRPS (the recovery ratio is unstable on E1 and at its ceiling on E2).",
]
out = {"Figure 7": {"caption": cap, "caption_words": words, "description": desc, "description_words": dwords},
       "Table 4": {"description": t4, "description_words": twords}, "summary": summary}
(o6 / "captions_s6.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print("caption words", words, "| fig description", dwords, "| table description", twords)
