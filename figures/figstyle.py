# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Shared drawing style for the framework diagrams (Figs. 1–6).
#   * canvas in millimetres; full text width 160 mm (A4, 2.5 cm margins)
#   * one sans-serif face (Arial, or the metrically identical Liberation Sans), >= 7 pt
#   * Okabe–Ito colours with line-style redundancy so meaning survives grey-scale:
#       observed / acquired evidence  -> blue, solid border, plain fill
#       reconstructed (inferred)      -> orange, dashed border, hatched fill
#   * lines >= 1 pt; white background; no 3D or decorative effects
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402
from pathlib import Path  # noqa: E402

MM = 1 / 25.4  # inches per millimetre
FS = 7.0       # minimum font size (pt) at final size
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7",
      "grey": "#555555"}


def tint(hexc, f):
    """Mix a colour with white; f = share of white (no transparency, so EPS stays exact)."""
    r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02X%02X%02X" % tuple(round(c + (255 - c) * f) for c in (r, g, b))


# role -> (edge colour, fill colour, line style, hatch)
ROLE = {
    "observed": (OI["blue"], tint(OI["blue"], 0.86), "-", None),
    "inferred": (OI["orange"], tint(OI["orange"], 0.86), (0, (3.5, 2.0)), "//"),
    "process": (OI["grey"], "#F1F1F1", "-", None),
    "method": (OI["black"], "#FFFFFF", "-", None),
    "adversary": (OI["verm"], tint(OI["verm"], 0.86), "-", None),
    "hazard": (OI["verm"], "#FFFFFF", (0, (1.5, 1.5)), None),
    "control": (OI["green"], tint(OI["green"], 0.86), "-", None),
    "asset": (OI["purple"], tint(OI["purple"], 0.85), "-", None),
    "standard": (OI["grey"], "#FFFFFF", "-", None),
    "highlight": (OI["blue"], tint(OI["blue"], 0.80), "-", None),
    "muted": ("#9A9A9A", "#FFFFFF", "-", None),
    "band": ("#BBBBBB", "#FAFAFA", "-", None),
}


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": FS, "pdf.fonttype": 42, "ps.fonttype": 42,
        "hatch.linewidth": 1.0, "lines.linewidth": 1.0, "axes.linewidth": 1.0,
        "mathtext.default": "regular", "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold", "mathtext.sf": "Liberation Sans",
        "mathtext.cal": "Liberation Sans:italic", "mathtext.fallback": "stixsans",
        "savefig.facecolor": "white",
    })


def canvas(w_mm, h_mm):
    setup()
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_mm)
    ax.set_ylim(0, h_mm)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title=None, body=None, role="process", fs=FS, tfs=None, align="center",
        lw=1.0, radius=1.2, title_color=None, body_color="#1A1A1A", z=2):
    """Rounded box with an optional bold title line and a plain body; returns centre point."""
    edge, fill, ls, hatch = ROLE[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                facecolor=fill, edgecolor="none", lw=0, zorder=z))
    if hatch:  # hatch drawn as its own layer in a light tint, under the border and text
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                    facecolor="none", edgecolor=tint(edge, 0.55), hatch=hatch,
                                    lw=0, zorder=z + 0.1))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                facecolor="none", edgecolor=edge, lw=lw, linestyle=ls, zorder=z + 0.2))
    tfs = tfs or fs
    ha = {"center": "center", "left": "left"}[align]
    tx = x + w / 2 if align == "center" else x + 1.4
    lh = fs * 0.3528 * 1.18  # line height in mm
    if title and body:
        n_t, n_b = title.count("\n") + 1, body.count("\n") + 1
        total = n_t * tfs * 0.3528 * 1.18 + n_b * lh + 0.6
        top = y + h / 2 + total / 2
        ax.text(tx, top, title, ha=ha, va="top", fontsize=tfs, fontweight="bold",
                color=title_color or "#000000", zorder=z + 1, linespacing=1.1)
        ax.text(tx, top - n_t * tfs * 0.3528 * 1.18 - 0.6, body, ha=ha, va="top", fontsize=fs,
                color=body_color, zorder=z + 1, linespacing=1.1)
    elif title:
        ax.text(tx, y + h / 2, title, ha=ha, va="center", fontsize=tfs, fontweight="bold",
                color=title_color or "#000000", zorder=z + 1, linespacing=1.1)
    elif body:
        ax.text(tx, y + h / 2, body, ha=ha, va="center", fontsize=fs, color=body_color,
                zorder=z + 1, linespacing=1.1)
    return (x + w / 2, y + h / 2)


def diamond(ax, cx, cy, w, h, text, role="process", fs=FS, lw=1.0, z=2):
    edge, fill, ls, _ = ROLE[role]
    ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)],
                         closed=True, facecolor=fill, edgecolor=edge, lw=lw, linestyle=ls, zorder=z))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, zorder=z + 1, linespacing=1.1)


def arrow(ax, p1, p2, color="#333333", lw=1.0, ls="-", label=None, lpos=0.5, loff=(0, 1.6),
          rad=0.0, head=6.5, fs=FS, lcolor="#333333", italic=True, ha="center", z=4, both=False):
    style = "<|-|>" if both else "-|>"
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=head, lw=lw, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0,
                                 zorder=z))
    if label:
        lx = p1[0] + (p2[0] - p1[0]) * lpos + loff[0]
        ly = p1[1] + (p2[1] - p1[1]) * lpos + loff[1]
        ax.text(lx, ly, label, ha=ha, va="center", fontsize=fs, color=lcolor,
                style="italic" if italic else "normal", zorder=z + 1, linespacing=1.05)


def line(ax, pts, color="#333333", lw=1.0, ls="-", z=1):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, linestyle=ls, zorder=z, solid_capstyle="butt")


def legend_item(ax, x, y, role, label, w=7.0, h=3.6, fs=FS):
    box(ax, x, y, w, h, role=role, radius=0.8)
    ax.text(x + w + 1.2, y + h / 2, label, ha="left", va="center", fontsize=fs)


def panel_label(ax, x, y, letter, title=None):
    ax.text(x, y, letter, ha="left", va="top", fontsize=9, fontweight="bold")
    if title:
        ax.text(x + 4.2, y - 0.15, title, ha="left", va="top", fontsize=8, fontweight="bold")


def save(fig, out_dir, name):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    meta_pdf = {"Author": "Rijvan Beg", "Title": name, "CreationDate": None}
    meta_png = {"Author": "Rijvan Beg", "Title": name}
    for ext, kw in (("pdf", {"metadata": meta_pdf}), ("eps", {}), ("png", {"dpi": 300, "metadata": meta_png})):
        p = out / f"{name}.{ext}"
        fig.savefig(p, **kw)
        paths.append(p)
    plt.close(fig)
    return paths
