# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Fig. 6 — Process flow with decision points. Main spine top to bottom; corrective and
# terminal branches on the right; the no-gap bypass and the drift/retraining loop on the
# left. Each process step carries the standard clause it implements.
import sys

from figstyle import OI, arrow, box, canvas, diamond, line, save

W, H = 160, 143
fig, ax = canvas(W, H)
CX, NW, DW = 62.0, 52.0, 46.0
X0 = CX - NW / 2
g = "#333333"


def node(y, h, title, tag, role="process"):
    box(ax, X0, y, NW, h, title, tag, role=role, body_color="#444444")
    return y, y + h


def dec(yc, text, h=11.0):
    diamond(ax, CX, yc, DW, h, text)
    return yc - h / 2, yc + h / 2


GAP = 4.2
spec = [("n", 7.5, "Incident trigger", "alert or report \u00b7 CSF 2.0 DE.AE", "process"),
        ("n", 7.5, "Acquire and preserve evidence", "27037 \u00a75.4.3\u20135.4.5, \u00a76.1 \u00b7 800-86 \u00a73.1", "process"),
        ("d", 10.0, "Digest matches\nreference?", None, None),
        ("d", 10.0, "Gap or tamper\ndetected?", None, None),
        ("n", 7.5, "Build mask and technique hypothesis", "ATT&CK v20.1 \u00b7 27042 \u00a78.3", "process"),
        ("n", 7.5, "Reconstruct: $\\mathit{K}$ = 10 samples, $\\mathit{S}$ \u2264 50", "27042 \u00a75.5, \u00a76 \u00b7 ledger entry", "inferred"),
        ("d", 10.0, "Within uncertainty\nthreshold $\\mathit{\\tau}$?", None, None),
        ("n", 7.5, "Downstream analysis", "observed + inferred \u00b7 800-86 \u00a73.3 \u00b7 RS.AN", "process"),
        ("d", 11.0, "Finding stable,\nconformal gate passed?", None, None),
        ("n", 10.0, "Report: observed vs inferred", "error rate (FRE 702) \u00b7 27042 \u00a79\n800-86 \u00a73.4 \u00b7 RS.CO \u00b7 BSA s.63(4)", "process"),
        ("n", 7.5, "Retention or disposal", "GDPR Art. 25 \u00b7 DPDP Rules 2025", "process")]
pos, y = [], H - 2.0
for kind, h, t, tag, role in spec:
    y0 = y - h
    if kind == "n":
        node(y0, h, t, tag, role)
    else:
        dec(y0 + h / 2, t, h)
    pos.append((y0, y))
    y = y0 - GAP
print(f"bottom of spine at {pos[-1][0]:.1f} mm")
n1, n2, d1, d2, n4, n5, d3, n6, d4, n9, n10 = pos
mid = lambda p: (p[0] + p[1]) / 2

# spine arrows with yes labels
spine = [(n1[0], n2[1], None), (n2[0], d1[1], None), (d1[0], d2[1], "yes"), (d2[0], n4[1], "yes"),
         (n4[0], n5[1], None), (n5[0], d3[1], None), (d3[0], n6[1], "yes"), (n6[0], d4[1], None),
         (d4[0], n9[1], "yes"), (n9[0], n10[1], None)]
for ya, yb, lab in spine:
    arrow(ax, (CX, ya), (CX, yb), color=g)
    if lab:
        ax.text(CX + 1.4, (ya + yb) / 2, lab, ha="left", va="center", fontsize=7, style="italic")

XR = CX + DW / 2  # right vertex of diamonds
# D1 no -> quarantine -> back to acquisition
box(ax, 96, mid(d1) - 4.5, 26, 9, "Quarantine", "re-acquire", role="process")
arrow(ax, (XR, mid(d1)), (96, mid(d1)), color=g, label="no", loff=(0, 1.6))
line(ax, [(109, mid(d1) + 4.5), (109, mid(n2))], color=g)
arrow(ax, (109, mid(n2)), (X0 + NW, mid(n2)), color=g)
# D3 no -> abstain ; D4 no -> analyst review ; both to the report through a bus
box(ax, 96, mid(d3) - 4.5, 34, 9, "Abstain", "report ‘not reconstructable’", role="process")
arrow(ax, (XR, mid(d3)), (96, mid(d3)), color=g, label="no", loff=(0, 1.6))
box(ax, 96, mid(d4) - 4.5, 34, 9, "Analyst review", "before any finding is reported", role="process")
arrow(ax, (XR, mid(d4)), (96, mid(d4)), color=g, label="no", loff=(0, 1.6))
xb = 140
line(ax, [(130, mid(d3)), (xb, mid(d3)), (xb, mid(n9))], color=g)
line(ax, [(130, mid(d4)), (xb, mid(d4))], color=g)
arrow(ax, (xb, mid(n9)), (X0 + NW, mid(n9)), color=g)

XL = CX - DW / 2  # left vertex of diamonds
# D2 no -> bypass reconstruction, analyse observed evidence only
yb_in = n6[0] + 2.0
line(ax, [(XL, mid(d2)), (20, mid(d2)), (20, yb_in)], color=g)
arrow(ax, (20, yb_in), (X0, yb_in), color=g)
ax.text(XL - 1.2, mid(d2) + 1.6, "no", ha="right", va="center", fontsize=7, style="italic")
ax.text(18.2, (mid(d2) + yb_in) / 2, "no gap: analyse observed evidence only", ha="center", va="center", fontsize=7,
        style="italic", rotation=90)
# drift monitor and retraining loop (dashed)
ydr = n6[1] - 2.0
line(ax, [(X0, ydr), (29, ydr), (29, mid(n5))], color=OI["blue"], ls=(0, (3, 2)))
arrow(ax, (29, mid(n5)), (X0, mid(n5)), color=OI["blue"], ls=(0, (3, 2)))
ax.text(27.0, (ydr + mid(n5)) / 2, "drift monitor: retrain", ha="center", va="center", fontsize=7, style="italic",
        color=OI["blue"], rotation=90)

save(fig, sys.argv[1] if len(sys.argv) > 1 else "figs", "Fig6_process_flow")
