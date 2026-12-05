# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Fig. 4 — Layered architecture L1–L5 with the artefact passed at every interface and two
# side planes (standards; admissibility and privacy law). Side-plane entries sit level with
# the layers they govern. Parameter counts are read from out/denoiser_params.json.
import json
import sys
from pathlib import Path

from figstyle import arrow, box, canvas, legend_item, save

P = json.loads((Path(__file__).resolve().parent.parent / "out" / "denoiser_params.json").read_text())
mp = {k: P[k]["parameters"] / 1e6 for k in ("E1", "E2", "E3")}

W, H = 160, 126
fig, ax = canvas(W, H)
legend_item(ax, 30, 120.5, "observed", "Acquired (observed)")
legend_item(ax, 72, 120.5, "inferred", "Derived (inferred)")
legend_item(ax, 110, 120.5, "process", "Module")

X0, XW = 30, 100
layers = [  # (y, h, title, clause tag, modules[(title, body, width, role)])
    (3, 26, "L1  Acquisition and gap/tamper detection", "27037 §5.4.2–5.4.4 · 800-86 §3.1",
     [("Event-log parser", "XML or classic;\nchannel from\neach event;\n30-s windows", 21, "process"),
      ("Memory ingest", "55 features,\n9 plugin groups", 19, "process"),
      ("PE ingest", "EMBER v2,\n2,381 features,\n9 groups", 19, "process"),
      ("Gap/tamper detectors", "clearing 1102/104;\nchannel silence;\n4719, Sysmon 16;\nclock skew;\ncross-view; packing", 34, "process")]),
    (33, 19, "L2  Preservation", "27037 §5.4.5, §6.1 · BSA s.63(4)",
     [("SHA-256", "digest at\nacquisition", 17, "process"),
      ("Ledger", "hash-chained,\nappend-only", 18, "process"),
      ("Merkle root", "per batch;\nsigned locally", 18, "process"),
      ("Acquired store", "write-once", 20, "observed"),
      ("Derived store", "separate;\naccess-logged", 19, "inferred")]),
    (56, 12, "L3  Privacy", "GDPR Art. 25 · DPDP Act 2023",
     [(None, "HMAC pseudonyms (user, host, IP)", 50, "process"),
      (None, "Minimisation", 21, "process"),
      (None, "Retention timer", 23, "process")]),
    (72, 21, "L4  Reconstruction", "27042 §5.5, §6–7",
     [("Mask builder", "mechanism or\ntechnique\nembedding", 18, "process"),
      ("Denoisers", f"E1 {mp['E1']:.2f} M\nE2 {mp['E2']:.2f} M\nE3 {mp['E3']:.2f} M", 20, "process"),
      ("DDIM sampler", "$\\mathit{S}$ ≤ 50 steps;\n$\\mathit{K}$ = 10 samples", 19, "process"),
      ("Conformal\ncalibrator", "intervals per\nfeature group", 19, "process"),
      ("Abstention", "width ≤ $\\mathit{\\tau}$,\nelse abstain", 17, "process")]),
    (97, 20, "L5  Forensic analytics and reporting", "27042 §8–9 · 800-86 §3.3–3.4",
     [("Detectors", "LightGBM\n(E1, E2), LR\n(E3); fixed", 18, "process"),
      ("Stability", "vote over\n$\\mathit{K}$ samples", 19, "process"),
      ("Dependence", "Shapley share\non inferred", 20, "process"),
      ("ATT&CK v20.1", "technique map;\ntimeline", 19, "process"),
      ("Report", "observed vs\ninferred;\nreferral", 17, "process")]),
]
for y, h, title, tag, mods in layers:
    box(ax, X0, y, XW, h, role="band", radius=1.2, z=0.5)
    ax.text(X0 + 1.5, y + h - 2.5, title, ha="left", va="center", fontsize=7, fontweight="bold")
    ax.text(X0 + XW - 1.5, y + h - 2.5, tag, ha="right", va="center", fontsize=7, color="#555555")
    total = sum(m[2] for m in mods)
    g = (XW - 3 - total) / (len(mods) - 1)
    mx = X0 + 1.5
    for t, b, w, role in mods:
        box(ax, mx, y + 1.3, w, h - 6.2, t, b, role=role, radius=0.8)
        mx += w + g

# interfaces between layers (artefact passed)
ifaces = [(29, 33, "acquired items, SHA-256 digests, gap and tamper flags"),
          (52, 56, "hashed evidence records"),
          (68, 72, "pseudonymised features $\\mathit{x}_\\mathrm{obs}$, mask $\\mathit{m}$, technique hypothesis $\\mathit{c}$"),
          (93, 97, "$\\mathit{K}$ samples, intervals, accept or abstain, ledger IDs")]
for y0, y1, lab in ifaces:
    arrow(ax, (X0 + 3, y0), (X0 + 3, y1), head=5.5)
    ax.text(X0 + 5, (y0 + y1) / 2, lab, ha="left", va="center", fontsize=7, style="italic", color="#333333")


def plane(x, w, title, entries):
    box(ax, x, 3, w, 114, role="standard", radius=1.2, z=0.5)
    ax.text(x + w / 2, 112.4 if "\n" in title else 113.6, title, ha="center", va="center", fontsize=7, fontweight="bold")
    for yc, name, body in entries:
        n = body.count("\n") + 1
        ax.text(x + 1.3, yc + (n + 1) * 1.45, name, ha="left", va="top", fontsize=7, fontweight="bold")
        ax.text(x + 1.3, yc + (n + 1) * 1.45 - 3.1, body, ha="left", va="top", fontsize=7, linespacing=1.1)


plane(2, 26, "Standards", [
    (103, "NIST SP 800-61r3", "CSF 2.0 DE.AE,\nRS.AN, RS.CO"),
    (81, "ISO/IEC 27042:2015", "§5.5 uncertainty;\n§6–7 analysis;\n§8 interpretation;\n§9 reporting"),
    (56, "NIST SP 800-86", "§3.1 collection to\n§3.4 reporting"),
    (22, "ISO/IEC 27037:2012", "§5.3 auditability,\nrepeatability,\nreproducibility,\njustifiability;\n§5.4 handling;\n§6.1 custody")])
plane(132, 26, "Admissibility and\nprivacy law", [
    (99.5, "FRE 702 (2023)", "known or potential\nerror rate; Daubert\n(1993) reliability"),
    (62, "GDPR Art. 25", "by design and\nby default;\nDPDP Act 2023,\nDPDP Rules 2025"),
    (40, "BSA 2023 s.63(4)", "certificate with\nhash value")])

save(fig, sys.argv[1] if len(sys.argv) > 1 else "figs", "Fig4_architecture")
