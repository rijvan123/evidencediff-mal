# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Fig. 5 — Internal working. (a) Diffusion engine with tensor shapes; (b) integrity and
# provenance engine: hash-chained ledger entries, Merkle batch root and two tamper cases.
import json
import sys
from pathlib import Path

from figstyle import OI, arrow, box, canvas, diamond, line, panel_label, save

P = json.loads((Path(__file__).resolve().parent.parent / "out" / "denoiser_params.json").read_text())
mp = {k: P[k]["parameters"] / 1e6 for k in ("E1", "E2", "E3")}

W, H = 160, 128
fig, ax = canvas(W, H)

# ---------------- (a) diffusion engine ----------------
panel_label(ax, 2, H - 1, "a", "Diffusion engine (one reconstructor per modality)")
box(ax, 2, 96, 44, 25, "Inputs",
    "record $\\mathit{x}$: E1 $\\mathit{d}$ = 89 per window\n(+4 neighbours); E2 $\\mathit{d}$ = 55;\n"
    "E3 $\\mathit{d}$ = 2,381\nmask $\\mathit{m}$: 1 = observed, 0 = missing\n"
    "type $\\mathit{c}$: mechanism or ATT&CK\ntechnique (16-d embedding)", role="observed")
box(ax, 54, 96, 46, 25, "Training (training split only)",
    "hide observed cells, add noise:\n$\\mathit{q}(\\mathit{x}_t\\,|\\,\\mathit{x}_0)$, "
    "$\\mathit{t}$ = 1, …, 1,000;\nv-prediction loss (equation (7))\non the hidden cells",
    role="process")
box(ax, 108, 96, 50, 25, "Denoiser $\\epsilon_\\theta(\\mathit{x}_t, \\mathit{t}, \\mathit{x}_\\mathrm{obs}, \\mathit{m}, \\mathit{c})$",
    f"MLP: merged input, two residual\nlayers, width 512 (E2: 256);\nE1 {mp['E1']:.2f} M, E2 {mp['E2']:.2f} M, E3 {mp['E3']:.2f} M\nparameters",
    role="method")
arrow(ax, (46, 108.5), (54, 108.5))
ax.text(50, 111.0, "$\\mathit{B}$ \u00d7 $\\mathit{d}$", ha="center", va="center", fontsize=7, style="italic")
arrow(ax, (100, 108.5), (108, 108.5))
ax.text(104, 111.0, "fit $\\theta$", ha="center", va="center", fontsize=7, style="italic")

# sampling row
y2, h2 = 64, 15
box(ax, 2, y2, 25, h2, "DDIM sampler", "$\\mathit{S}$ ≤ 50 steps from\nGaussian noise on\nmissing cells", role="process")
box(ax, 31, y2, 24, h2, "$\\mathit{K}$ = 10 samples", "$\\mathit{B}$ × $\\mathit{K}$ × $\\mathit{d}$;\nobserved cells\nkept as acquired", role="inferred")
box(ax, 59, y2, 25, h2, "Conformal step", "per-cell intervals,\ncalibrated per\nfeature group", role="process")
diamond(ax, 96, y2 + h2 / 2, 20, 15, "width\n≤ $\\mathit{\\tau}$?")
box(ax, 110, y2 + 8.2, 22, 8.8, "Accept", "labelled inferred", role="inferred")
box(ax, 110, y2 - 2.0, 22, 8.8, "Abstain", "not reconstructable", role="process")
box(ax, 135, y2, 23, h2, "Detectors", "on each sample:\nfinding and\nstability", role="process")
line(ax, [(133, 96), (133, 87.5), (14.5, 87.5)], color="#333333")
arrow(ax, (14.5, 87.5), (14.5, y2 + h2), color="#333333")
ax.text(72, 89.6, "trained $\\epsilon_\\theta$ used at every reverse step", ha="center", va="center", fontsize=7,
        style="italic", color="#333333")
arrow(ax, (27, y2 + h2 / 2), (31, y2 + h2 / 2))
arrow(ax, (55, y2 + h2 / 2), (59, y2 + h2 / 2))
arrow(ax, (84, y2 + h2 / 2), (86, y2 + h2 / 2))
arrow(ax, (106, y2 + h2 / 2 + 1.5), (110, y2 + 12.6), label="yes", loff=(-1.2, 2.2), lpos=0.5)
arrow(ax, (106, y2 + h2 / 2 - 1.5), (110, y2 + 2.4), label="no", loff=(-1.2, -2.4), lpos=0.5)
arrow(ax, (132, y2 + 12.6), (135, y2 + 10))
ax.text(70, 61.0, "per-cell interval: median of the $\\mathit{K}$ samples ± calibrated quantile × their spread",
        ha="center", va="center", fontsize=7, style="italic", color="#333333")

# ---------------- (b) integrity and provenance engine ----------------
panel_label(ax, 2, 57.5, "b", "Integrity and provenance engine")
ax.text(158, 56.4, "$\\mathit{h}_i = \\mathrm{SHA\\text{-}256}(\\mathrm{entry}_i \\,\\|\\, \\mathit{h}_{i-1})$",
        ha="right", va="center", fontsize=8)
entries = [("$\\mathit{i}$−1: acquire", "evidence ID\nSHA-256 of item\nactor (pseudonym)\ntimestamp token\nprevious $\\mathit{h}_{i-2}$", "observed"),
           ("$\\mathit{i}$: mask", "evidence ID\nSHA-256 of mask\ntechnique $\\mathit{c}$\ntimestamp token\nprevious $\\mathit{h}_{i-1}$", "process"),
           ("$\\mathit{i}$+1: reconstruct", "SHA-256 of samples\nmodel hash, seed\nlabel: inferred\ntimestamp token\nprevious $\\mathit{h}_{i}$", "inferred"),
           ("$\\mathit{i}$+2: report", "SHA-256 of report\nerror rate, decision\nobserved/inferred map\ntimestamp token\nprevious $\\mathit{h}_{i+1}$", "process")]
ex = [2, 42, 82, 122]
for (t, b, role), x in zip(entries, ex):
    box(ax, x, 30, 34, 22, t, b, role=role)
for a, b_, lab in zip(ex, ex[1:], ["$\\mathit{h}_{i-1}$", "$\\mathit{h}_{i}$", "$\\mathit{h}_{i+1}$"]):
    arrow(ax, (a + 34, 41), (b_, 41), label=lab, loff=(0, 2.0))
ax.text(80, 27.3, "Verification walk: recompute every $\\mathit{h}$ and batch root; the first mismatch locates the altered entry.",
        ha="center", va="center", fontsize=7, style="italic", color="#333333")

# Merkle tree over one batch
leaves = [(8, "$\\mathit{h}_{i-1}$"), (22, "$\\mathit{h}_{i}$"), (36, "$\\mathit{h}_{i+1}$"), (50, "$\\mathit{h}_{i+2}$")]
for xc, lab in leaves:
    box(ax, xc - 5.5, 3, 11, 5.5, body=lab, role="standard", radius=0.6)
for (xa, _), (xb, _) in [(leaves[0], leaves[1]), (leaves[2], leaves[3])]:
    xm = (xa + xb) / 2
    box(ax, xm - 5.5, 11.5, 11, 5.5, body="SHA-256", role="standard", radius=0.6)
    line(ax, [(xa, 8.5), (xm - 2, 11.5)])
    line(ax, [(xb, 8.5), (xm + 2, 11.5)])
box(ax, 12, 19.5, 34, 5.5, body="Merkle root, signed locally", role="standard", radius=0.6)
line(ax, [(15, 17), (25, 19.5)])
line(ax, [(43, 17), (33, 19.5)])

# tamper cases
box(ax, 62, 13.5, 96, 10.5, "Tamper case 1: an acquired item is edited",
    "its SHA-256 no longer equals the digest stored in entry $\\mathit{i}$−1", role="adversary")
box(ax, 62, 2.0, 96, 10.5, "Tamper case 2: inferred values are relabelled as observed",
    "entry $\\mathit{i}$+1 changes, so $\\mathit{h}_{i+1}$, $\\mathit{h}_{i+2}$ and the Merkle root no longer verify",
    role="adversary")

save(fig, sys.argv[1] if len(sys.argv) > 1 else "figs", "Fig5_internal_working")
