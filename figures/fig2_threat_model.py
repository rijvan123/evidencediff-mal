# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Fig. 2 — Threat model and trust boundaries: protected assets, adversaries A1–A4, the
# fabrication hazard H1, the controls at each trust boundary, and what each ATT&CK v20.1
# technique does to the evidence (destroy, suppress, hide, alter).
import sys

from figstyle import OI, arrow, box, canvas, legend_item, line, save

W, H = 160, 118
fig, ax = canvas(W, H)

# legend
legend_item(ax, 2, 112, "asset", "Protected asset")
legend_item(ax, 33, 112, "adversary", "Adversary")
legend_item(ax, 57, 112, "hazard", "Hazard")
legend_item(ax, 77, 112, "control", "Control")
legend_item(ax, 98, 112, "inferred", "Inferred evidence")
line(ax, [(131, 113.8), (138, 113.8)], color="#777777", ls=(0, (4, 2.5)))
ax.text(139.2, 113.8, "Trust boundary", ha="left", va="center", fontsize=7)

# zones and trust boundaries
zones = [(2, 30, "Endpoint"), (34, 30, "Collector / forwarder"), (66, 32, "Evidence store"),
         (100, 30, "Reconstruction"), (132, 26, "Report and court")]
for x, w, name in zones:
    box(ax, x, 101, w, 6.5, title=name, role="band", radius=0.8)
for i, xb in enumerate([33, 65, 99, 131], start=1):
    line(ax, [(xb, 23.5), (xb, 107.5)], color="#777777", ls=(0, (4, 2.5)), z=0.6)
    ax.text(xb + 0.7, 98.6, f"TB{i}", ha="left", va="center", fontsize=7, color="#555555")

# adversaries
box(ax, 2, 79, 30, 16, "A1 Malware operator", "evasion;\nliving-off-the-land", role="adversary")
box(ax, 34, 79, 64, 16, "A2 Anti-forensic attacker (on the endpoint)",
    "Defense Impairment (TA0112): T1685.005, T1685.001,\nT1685, T1690.  Stealth (TA0005): T1070.004,\n"
    "T1070.006, T1014, T1055/.012, T1564.004, T1027.002", role="adversary")
box(ax, 100, 79, 30, 16, "A3 Data poisoner", "crafted records in\ntraining corpora", role="adversary")
box(ax, 132, 79, 26, 16, "A4 Curious party", "membership\ninference; record\nextraction", role="adversary")

# assets
box(ax, 4, 58, 26, 15, "Live artefacts", "event logs, memory,\nPE files; personal\ndata (user, host, IP)", role="asset")
box(ax, 36, 58, 26, 15, "Forwarded copy", "where forwarding\nexists; replay\nground truth", role="asset")
box(ax, 68, 64.5, 28, 9, "Acquired evidence", "write-once store", role="observed")
box(ax, 68, 54, 28, 9, "Derived evidence", "separate store", role="inferred")
box(ax, 68, 43.5, 28, 9, "Ledger", "hash chain, Merkle roots", role="asset")
box(ax, 102, 64.5, 26, 9, "Training corpora", "training split only", role="asset")
box(ax, 102, 54, 26, 9, "Reconstruction", "models (denoisers)", role="asset")
box(ax, 134, 54, 22, 19.5, "Forensic report", "observed and\ninferred evidence,\nlabelled; error\nrate stated", role="asset")
box(ax, 102, 41, 54, 11, "H1 Fabricated evidence",
    "a reconstruction inserts artefacts\nthat never existed", role="hazard")

# evidence flow (grey)
g = "#555555"
arrow(ax, (30, 65.5), (36, 65.5), color=g)
arrow(ax, (62, 65.5), (68, 69), color=g)
arrow(ax, (96, 69), (102, 59), color=g)
arrow(ax, (102, 56.5), (96, 58.5), color=g)
arrow(ax, (128, 58.5), (134, 62), color=g)
arrow(ax, (115, 64.5), (115, 63), color=g, head=5)

# adversary arrows (vermillion)
v = OI["verm"]
arrow(ax, (17, 79), (17, 73), color=v)
arrow(ax, (45, 79), (25, 73), color=v)
arrow(ax, (55, 79), (49, 73), color=v)
arrow(ax, (115, 79), (115, 73.5), color=v)
arrow(ax, (145, 79), (145, 73.5), color=v)
arrow(ax, (136, 79), (128, 61), color=v)
arrow(ax, (115, 54), (115, 52), color=v, ls=(0, (1.5, 1.5)), head=5)
arrow(ax, (148, 52), (148, 54), color=v, ls=(0, (1.5, 1.5)), head=5)

# controls at the trust boundaries
box(ax, 17, 25, 32, 15, "Gap/tamper detection", "clearing 1102/104;\nchannel silence; 4719,\nSysmon 16; clock skew", role="control")
box(ax, 51, 25, 28, 15, "Integrity", "SHA-256 at\nacquisition; ledger\nentry per action", role="control")
box(ax, 85, 25, 28, 15, "Privacy", "HMAC pseudonyms;\nminimisation;\naccess log", role="control")
box(ax, 117, 25, 41, 15, "Reporting safeguards", "conformal gate, abstention;\ninferred labels; false-\ninsertion and MIA audits", role="control")

# effect of each technique on the evidence
box(ax, 2, 2, 156, 20, role="band", radius=1.2, z=0.5)
ax.text(4, 19.6, "Effect on evidence (ATT&CK v20.1)", ha="left", va="center", fontsize=7, fontweight="bold")
cols = [("Destroy", "T1685.005 cleared channel (E1)\nT1070.004 file artefacts (E1)"),
        ("Suppress", "T1685.001 log settings (E1)\nT1685 tools, providers (E1)\nT1690 command history (E1)"),
        ("Hide", "T1014 rootkit (E2)\nT1055/.012 injection (E2)\nT1564.004 NTFS attributes (E1)"),
        ("Alter", "T1070.006 timestamps (E1)*\nT1027.002 packing (E3)\n*simulated only")]
for i, (t, b) in enumerate(cols):
    ax.text(5 + i * 39, 16.2, t, ha="left", va="center", fontsize=7, fontweight="bold")
    ax.text(5 + i * 39, 13.9, b, ha="left", va="top", fontsize=7, linespacing=1.1)

save(fig, sys.argv[1] if len(sys.argv) > 1 else "figs", "Fig2_threat_model")
