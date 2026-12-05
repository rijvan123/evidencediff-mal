# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Fig. 1 — Conceptual diagram: from incident to a report that separates observed and
# inferred evidence, with the four cross-cutting requirements.
import sys

from figstyle import arrow, box, canvas, legend_item, save

W, H = 160, 90
fig, ax = canvas(W, H)

# legend (top row)
legend_item(ax, 2, 83, "observed", "Observed (acquired)")
legend_item(ax, 41, 83, "inferred", "Inferred (reconstructed)")
legend_item(ax, 87, 83, "process", "Process or finding")
legend_item(ax, 120, 83, "adversary", "Loss or anti-forensics")

bw, bh, gap = 30, 18, 12
xs = [2 + i * (bw + gap) for i in range(4)]  # 2, 44, 86, 128
y1, y2 = 58, 31.5

# row 1 (left to right)
box(ax, xs[0], y1, bw, bh, "Malware incident", "Windows endpoint;\nATT&CK-labelled\nactivity", role="process")
box(ax, xs[1], y1, bw, bh, "Evidence artefacts", "E1 host telemetry\nE2 volatile memory\nE3 static PE file", role="observed")
box(ax, xs[2], y1, bw, bh, "Evidence loss", "Defense Impairment\n(TA0112), Stealth\n(TA0005); MCAR, MAR,\nMNAR loss", role="adversary")
box(ax, xs[3], y1, bw, bh, "Observed evidence", "surviving values $\\mathit{x}_\\mathrm{obs}$\ngap/tamper mask $\\mathit{m}$\ntechnique hypothesis $\\mathit{c}$", role="observed")

# row 2 (right to left)
box(ax, xs[3], y2, bw, bh, "EvidenceDiff-Mal", "mask-conditioned\ndiffusion; $\\mathit{K}$ samples\nper record", role="method")
box(ax, xs[2], y2, bw, bh, "Inferred evidence", "reconstructed values,\nconformal intervals,\nledgered provenance", role="inferred")
box(ax, xs[1], y2, bw, bh, "Findings", "detection, technique,\nfamily, timeline;\nstable, or abstain", role="process")
box(ax, xs[0], y2, bw, bh, "Forensic report", "observed and inferred\nevidence labelled\nand kept apart", role="process")

my1, my2 = y1 + bh / 2, y2 + bh / 2
arrow(ax, (xs[0] + bw, my1), (xs[1], my1), label="leaves", loff=(0, 2.2))
arrow(ax, (xs[1] + bw, my1), (xs[2], my1), label="suffers", loff=(0, 2.2))
arrow(ax, (xs[2] + bw, my1), (xs[3], my1), label="yields", loff=(0, 2.2))
arrow(ax, (xs[3] + bw / 2, y1), (xs[3] + bw / 2, y2 + bh), label="conditions", lpos=0.5, loff=(1.4, 0), ha="left")
arrow(ax, (xs[3], my2), (xs[2] + bw, my2), label="samples", loff=(0, 2.2))
arrow(ax, (xs[2], my2), (xs[1] + bw, my2), label="feeds", loff=(0, 2.2))
arrow(ax, (xs[1], my2), (xs[0] + bw, my2), label="reported", loff=(0, 2.2))

# cross-cutting requirements band
box(ax, 2, 2, 156, 24.5, role="band", radius=1.5, z=0.5)
ax.text(4, 23.6, "Cross-cutting requirements (apply at every step)", ha="left", va="center",
        fontsize=7, fontweight="bold")
segs = [("Integrity", "SHA-256 at acquisition;\nhash-chained ledger"),
        ("Provenance", "observed vs inferred;\nmodel, seed, mask hashes"),
        ("Uncertainty", "coverage $\\geq 1 - \\mathit{\\alpha}$;\nabstention; error rate"),
        ("Privacy", "pseudonymisation;\nmembership-inference tests")]
for i, (t, b) in enumerate(segs):
    box(ax, 4 + i * 38.5, 4.5, 35.5, 15, t, b, role="standard")

save(fig, sys.argv[1] if len(sys.argv) > 1 else "figs", "Fig1_conceptual")
