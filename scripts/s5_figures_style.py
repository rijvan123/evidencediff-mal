# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S5: shared style and helpers for the results figures (Figs. 7-10 and Supplementary Figs. S2-S3). Every figure is laid out in
# millimetres at its final size (160 mm text width) and saved without cropping, so lettering stays at 7 pt (bold 9-pt
# panel letters, as in Figs. 1-6). Okabe-Ito colours with a distinct marker and line style per method, so the meaning
# survives grey-scale printing; no dual axes; bars start at zero; error bars and bands are bootstrap 95% CIs over test
# units; solid tints instead of transparency (EPS-safe). Observed evidence is drawn blue and solid, inferred evidence
# orange, dashed and hatched, as in Figs. 1-6.
# Imported by s5_figures.py and s5_supp.py; reads <runs_dir> and <fig_dir> from sys.argv[1:3].
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

runs, figd = Path(sys.argv[1]), Path(sys.argv[2])
figd.mkdir(parents=True, exist_ok=True)
AG = runs / "aggregate"
MM = 1 / 25.4
FS = 7
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "legend.fontsize": FS, "legend.title_fontsize": FS, "pdf.fonttype": 42,
                     "ps.fonttype": 42, "lines.linewidth": 1.0, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
                     "ytick.major.width": 1.0, "xtick.minor.width": 0.8, "ytick.minor.width": 0.8, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2.0,
                     "axes.titlepad": 2.0, "savefig.facecolor": "white", "axes.spines.top": False,
                     "axes.spines.right": False, "hatch.linewidth": 1.0, "legend.handlelength": 2.0,
                     "legend.columnspacing": 1.0, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.0,
                     "legend.labelspacing": 0.3, "mathtext.default": "regular"})
P = "EvidenceDiff-Mal"
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "blue": "#0072B2",
      "verm": "#D55E00", "purple": "#CC79A7", "grey": "#555555", "lgrey": "#999999"}
STYLE = {  # method -> colour, marker, line style (fixed order; never cycled)
    P: (OI["verm"], "o", "-"), "kNN": (OI["blue"], "s", "--"), "MICE": (OI["green"], "^", "-."),
    "DAE": (OI["purple"], "v", ":"), "GAIN": (OI["orange"], "D", "--"), "MIWAE": (OI["sky"], "P", "-."),
    "not-MIWAE": (OI["sky"], "X", ":"), "MissForest": (OI["grey"], "*", "--"), "Mean": (OI["lgrey"], "x", "-"),
    "Median": (OI["lgrey"], "+", "--"), "LOCF": (OI["grey"], "<", ":"), "Linear interpolation": (OI["grey"], ">", "-."),
    "Floor (zero fill)": (OI["black"], "o", "--"), "Native-NaN LightGBM": (OI["grey"], "d", ":"),
    "Native-NaN XGBoost": (OI["grey"], "h", ":"), "Native-NaN indicator LR": (OI["grey"], "d", ":")}
SHORT = {"Linear interpolation": "Interpolation", "Floor (zero fill)": "Degraded (zero fill)",
         "Native-NaN LightGBM": "Native NaN (LightGBM)", "Native-NaN XGBoost": "Native NaN (XGBoost)",
         "Native-NaN indicator LR": "Native NaN (indicator LR)"}
OBS_C, INF_C = OI["blue"], OI["orange"]
MOD_C = {"E1": OI["verm"], "E2": OI["blue"], "E3": OI["green"]}
MOD_M = {"E1": "o", "E2": "s", "E3": "^"}
AF = {"E1": "T1685.005", "E2": "T1014/missing", "E3": "T1027.002/missing"}
NATIVE = {"E1": "Native-NaN LightGBM", "E2": "Native-NaN LightGBM", "E3": "Native-NaN indicator LR"}
LABEL = {"E1": "E1 host telemetry", "E2": "E2 volatile memory", "E3": "E3 static file"}
HIT = {"E1": "Share of windows hit", "E2": "Share of records hit", "E3": "Share of files hit"}   # technique-mask rate
DOWN = {"E1": "Tactic macro ROC-AUC", "E2": "Detection ROC-AUC", "E3": "Family accuracy"}
RECON = [P, "kNN", "MICE", "MissForest", "DAE", "GAIN", "MIWAE", "not-MIWAE", "Mean", "Median", "LOCF", "Linear interpolation"]


def tint(hexc, f):
    r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02X%02X%02X" % tuple(round(c + (255 - c) * f) for c in (r, g, b))


def load(name):
    f = AG / name
    return json.loads(f.read_text()) if f.exists() else None


T = {m: load(f"tests_{m}.json") or {} for m in ("E1", "E2", "E3")}
NOTES = {}
EX = load("extras.json") or {}


def fam_rates(MOD):
    out = {}
    for k, r in T[MOD].get("settings", {}).items():
        out.setdefault(r["family"], {})[r["rate"]] = r
    return out


class Canvas:
    """Figure laid out in millimetres from the bottom-left corner."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w * MM, h * MM))

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.w, y / self.h, w / self.w, h / self.h], **kw)

    def letter(self, x, y, s):
        self.fig.text(x / self.w, y / self.h, s, fontsize=9, fontweight="bold", ha="left", va="top")

    def legend(self, handles, labels, x, y, ncol, loc="upper left", **kw):
        self.fig.legend(handles, labels, loc=loc, bbox_to_anchor=(x / self.w, y / self.h), ncol=ncol, frameon=False, **kw)

    def save(self, name):
        for ext in ("pdf", "png", "eps"):
            kw = {"dpi": 300}
            if ext == "pdf":
                kw["metadata"] = {"Author": "Rijvan Beg", "Title": name}
            self.fig.savefig(figd / f"{name}.{ext}", **kw)
        plt.close(self.fig)


def mline(ax, x, y, m, label=None, ls=None, marker=None, lw=None, ms=3.0, color=None, z=None):
    c, mk, l_ = STYLE.get(m, (OI["grey"], "o", "-"))
    c, mk, l_ = color or c, mk if marker is None else marker, ls or l_
    return ax.plot(x, y, color=c, marker=mk or None, ls=l_, lw=lw or (1.5 if m == P else 1.0), ms=ms,
                   mfc=c if m == P else "white", mec=c, mew=1.0, label=SHORT.get(m, m) if label is None else label,
                   zorder=z or (4 if m == P else 3))[0]


def band(ax, x, lo, hi, m):
    ax.fill_between(x, lo, hi, color=tint(STYLE[m][0], 0.75), lw=0, zorder=1)


def rate_axis(ax, rates, label="Missing rate", ticks=(0.1, 0.5, 0.9)):
    ax.set_xticks(list(ticks))
    ax.set_xticklabels([f"{r:.1f}" for r in ticks])
    ax.set_xlim(min(rates) - 0.07, max(rates) + 0.07)
    ax.set_xlabel(label)


def tech_label(MOD, fam):
    return f"{MOD} {fam.replace('/missing', ' (loss)').replace('/tamper', ' (tamper)')}"


