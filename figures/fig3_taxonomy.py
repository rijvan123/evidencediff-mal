# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Fig. 3 — Technique and modality taxonomy. (a) Six dimensions; the items on the path
# that EvidenceDiff-Mal takes are highlighted and the path is spelled out underneath.
# (b) Capabilities of reconstruction families as typically proposed.
import sys

from figstyle import OI, box, canvas, line, panel_label, save

W, H = 160, 130
fig, ax = canvas(W, H)
panel_label(ax, 2, H - 1, "a", "Taxonomy: mechanism, technique, modality, reconstruction family, use, assurance")

LH = 0.3528 * 7 * 1.18  # mm per text line at 7 pt
cols = [
    ("Missingness\nmechanism", 21, [("MCAR", 0), ("MAR", 0), ("MNAR", 0),
                                   ("Anti-forensic:\ntechnique-\nindexed MNAR", 1)]),
    ("ATT&CK v20.1\ntechnique", 27, [("None (benign loss)", 0),
                                    ("Defense Impairment\nTA0112: T1685.005,\nT1685.001, T1685,\nT1690", 1),
                                    ("Stealth TA0005:\nT1070.004, .006,\nT1014, T1055(.012),\nT1564.004, T1027.002", 1)]),
    ("Modality and\nartefact", 24, [("E1 event logs:\nchannels, event\ntypes, 30-s windows", 1),
                                    ("E2 memory:\n9 plugin groups", 1), ("E3 static PE:\n9 feature groups", 1)]),
    ("Reconstruction\nfamily", 32, [("Complete-case deletion", 0), ("Native handling (GBDT)", 0),
                                     ("Statistical: mean,\nkNN, MICE", 0), ("ML: MissForest", 0),
                                     ("Deep generative: GAIN,\nMIWAE, not-MIWAE", 0),
                                     ("Diffusion: CSDI,\nTabCSDI, TabDDPM,\nDiffPuter (EM)", 0),
                                     ("Proposed: mask- and\ntechnique-conditioned\ndiffusion", 1)]),
    ("Forensic use", 21, [("Detection", 1), ("Technique\nattribution", 1), ("Family\nattribution", 1),
                          ("Timeline", 1), ("Tamper\ndetection", 1)]),
    ("Uncertainty and\nprovenance", 25, [("None", 0), ("Point estimate", 0), ("Sample spread", 0),
                                         ("Calibrated\ncoverage and\nledger", 1)]),
]
gap, x, top, sp = 1.2, 2.0, H - 14.0, 1.2
lowest = top
for title, w, items in cols:
    box(ax, x, H - 12.6, w, 7.6, title=title, role="band", radius=0.8)
    y = top
    for t, on in items:
        h = LH * (t.count("\n") + 1) + 1.2
        y -= h
        box(ax, x, y, w, h, body=t, role="highlight" if on else "muted", radius=0.8, lw=1.4 if on else 1.0)
        y -= sp
    lowest = min(lowest, y)
    x += w + gap

# path strip (two lines)
ys = lowest - 9.8
box(ax, 2, ys, 156, 9.2, role="band", radius=0.8)
ax.text(3.4, ys + 6.5, "Path:", ha="left", va="center", fontsize=7, fontweight="bold", color=OI["blue"])
ax.text(11.0, ys + 6.5, "anti-forensic, technique-indexed MNAR  \u2192  Defense Impairment and Stealth techniques  \u2192  "
        "E1, E2 and E3 evidence  \u2192", ha="left", va="center", fontsize=7, color=OI["blue"])
ax.text(11.0, ys + 2.7, "mask- and technique-conditioned diffusion  \u2192  detection, attribution, timeline, tamper detection  "
        "\u2192  calibrated coverage and ledger", ha="left", va="center", fontsize=7, color=OI["blue"])

# (b) capability matrix
yb = ys - 3.2
panel_label(ax, 2, yb, "b", "Capabilities of reconstruction families, as typically proposed")
props = ["Fills missing\nvalues", "Multiple\nplausible values", "Models MNAR\nor technique",
         "Calibrated\ncoverage", "Provenance,\n\u2018inferred\u2019 labels"]
rows = [("Complete-case deletion", "-----"), ("Native handling (GBDT)", "--o--"),
        ("Statistical (mean, kNN, MICE)", "Yo---"), ("MissForest", "Y----"),
        ("Deep generative (GAIN, MIWAE, not-MIWAE)", "YYo--"),
        ("Diffusion imputers (CSDI, TabCSDI, DiffPuter)", "YY---"),
        ("EvidenceDiff-Mal (proposed)", "YYYYY")]
x0, cw, rh = 64.0, 18.8, 4.15
yh = yb - 8.6
for j, p in enumerate(props):
    ax.text(x0 + cw * (j + 0.5), yh, p, ha="center", va="center", fontsize=7, linespacing=1.05)
yrule = yh - 3.4
line(ax, [(2, yrule), (158, yrule)], color="#777777")
ytop = yrule - 0.6
for i, (name, code) in enumerate(rows):
    yc = ytop - i * rh - rh / 2
    if name.startswith("EvidenceDiff"):
        box(ax, 2, yc - rh / 2 + 0.2, 156, rh - 0.4, role="highlight", radius=0.6, lw=1.0, z=0.8)
    ax.text(3.5, yc, name, ha="left", va="center", fontsize=7,
            fontweight="bold" if name.startswith("EvidenceDiff") else "normal", zorder=3)
    for j, c in enumerate(code):
        xc = x0 + cw * (j + 0.5)
        if c == "Y":
            ax.plot([xc], [yc], marker="o", ms=4.6, color="#1A1A1A", zorder=4)
        elif c == "o":
            ax.plot([xc], [yc], marker="o", ms=4.6, mfc="white", mec="#1A1A1A", mew=1.0, zorder=4)
        else:
            line(ax, [(xc - 1.3, yc), (xc + 1.3, yc)], color="#1A1A1A", lw=1.0, z=4)
ybot = ytop - len(rows) * rh - 0.4
line(ax, [(2, ybot), (158, ybot)], color="#777777")
yk = ybot - 2.6
ax.plot([97], [yk], marker="o", ms=4.6, color="#1A1A1A")
ax.text(99, yk, "yes", ha="left", va="center", fontsize=7)
ax.plot([110], [yk], marker="o", ms=4.6, mfc="white", mec="#1A1A1A", mew=1.0)
ax.text(112, yk, "partly", ha="left", va="center", fontsize=7)
line(ax, [(126.7, yk), (129.3, yk)], color="#1A1A1A")
ax.text(131, yk, "no or not applicable", ha="left", va="center", fontsize=7)
print(f"panel a bottom {lowest:.1f} mm; matrix bottom {ybot:.1f} mm; key at {yk:.1f} mm")

save(fig, sys.argv[1] if len(sys.argv) > 1 else "figs", "Fig3_taxonomy")
