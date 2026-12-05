# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S6: Fig. 7 with its comparison panel (c) rebuilt from the S6 comparison (seeds 0-2): CRPS over the 50% settings
# of all mask families, with bootstrap 95% CIs, for EvidenceDiff-Mal, the S5 baselines and the published imputers run
# from their original code (CSDI: seed 0, memory modality). Panels a, b and d are drawn by the S5 code unchanged (the code of
# s5_figures.py up to the end of Fig. 7 is executed with panel c replaced). Measured values only.
# Usage: python3 -I s6_figures.py <runs_dir> <fig_dir>
import json
import re
import sys
from pathlib import Path

here = Path(sys.argv[0]).resolve().parent
sys.path.insert(0, str(here))
from s5_figures_style import *  # noqa: E402,F401,F403
from s5_figures_style import AG, OI, P, STYLE, SHORT, Line2D, np  # noqa: E402

S6 = json.loads((AG / "s6_comparison.json").read_text())
STYLE.update({"GAIN (original code)": (OI["orange"], "D", "-"), "MIWAE (original code)": (OI["sky"], "P", "-"),
              "CSDI (original code)": (OI["black"], "X", "-")})
SHORT.update({"GAIN (original code)": "GAIN, original code", "MIWAE (original code)": "MIWAE, original code",
              "CSDI (original code)": "CSDI, original code*"})
NOTES_S6 = {}


def panel_c(C):
    """CRPS over the 50% settings (all mask families), 95% bootstrap CIs over test units, per modality."""
    C.letter(0, 64, "c")
    rows = [P, "kNN", "DAE", "MICE", "Linear interpolation", "GAIN", "GAIN (original code)", "MIWAE", "MIWAE (original code)",
            "CSDI (original code)"]
    lab = {P: "EvidenceDiff-Mal", "Linear interpolation": "Interpolation (E1)", "GAIN": "GAIN (S5)", "GAIN (original code)": "GAIN (original)",
           "MIWAE": "MIWAE (S5)", "MIWAE (original code)": "MIWAE (original)", "CSDI (original code)": "CSDI (original)*"}
    for i, MOD in enumerate(("E1", "E2", "E3")):
        ax = C.ax(26 + 17 * i, 8, 14.5, 47)
        o = S6[MOD]["overall50"]["all"]
        sub = S6[MOD].get("csdi_subset_seed0", {})
        vals = {}
        for m in rows:
            e = sub.get(m) if m == "CSDI (original code)" else o.get(m)
            if e and e.get("crps") is not None:
                vals[m] = (e["crps"], e.get("crps_ci", [np.nan, np.nan]))
        pv = vals[P][0]
        xmax = min(max(v[1][1] if np.isfinite(v[1][1]) else v[0] for v in vals.values()) * 1.08, 3.2 * pv)
        for j, m in enumerate(rows):
            if m not in vals:
                continue
            v, ci = vals[m]
            c, mk, _ = STYLE.get(m, (OI["grey"], "o", "-"))
            if v > xmax:
                ax.plot(xmax, j, marker=">", color=c, mfc="white", mec=c, ms=3.0, clip_on=False, zorder=3)
                NOTES_S6.setdefault("off_scale", {}).setdefault(MOD, []).append(f"{lab.get(m, m)} {v:.2f}")
                continue
            xe = [[max(0, v - ci[0])], [max(0, ci[1] - v)]] if np.isfinite(ci).all() else None
            ax.errorbar(v, j, xerr=xe, fmt=mk, color=c, mfc=c if m == P else "white", mec=c, ms=2.8, lw=1.0, capsize=1.2, zorder=3)
            NOTES_S6.setdefault(MOD, {})[m] = [round(v, 3)] + [round(x, 3) for x in ci]
        ax.axvline(pv, color=STYLE[P][0], lw=1.0, ls=(0, (1, 1.5)), zorder=1)
        ax.set_xlim(0, xmax)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([lab.get(m, SHORT.get(m, m)) for m in rows] if i == 0 else [])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_title(MOD, loc="left")
        ax.set_xlabel("CRPS at 50% loss" if i == 1 else "")


src = (here / "s5_figures.py").read_text()
start = src.index("# ============================================================================================ Figure 7")
c0 = src.index("# (c) recovery ratio with 95% CIs at 50% for E3")
d0 = src.index("# (d) per technique at 50%")
end = src.index('C.save("Fig7_degradation_reconstruction_comparison")')
ns = dict(globals())
exec(compile(src[start:c0], "s5_figures.py:fig7ab", "exec"), ns)
panel_c(ns["C"])
exec(compile(src[d0:end], "s5_figures.py:fig7d", "exec"), ns)
ns["C"].save("Fig7_degradation_reconstruction_comparison")
(AG / "s6_fig7c_values.json").write_text(json.dumps(NOTES_S6, indent=1))
print("Fig. 7 rebuilt with the S6 comparison panel")
