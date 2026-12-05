# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S5: Supplementary results — Supplementary Fig. S2 (downstream findings under MAR and MNAR loss),
# Supplementary Fig. S3 (CRPS against the missing rate, MCAR and the primary anti-forensic mask), and the
# supplementary tables as CSV: every method and setting, the real replays and the D1 -> D3 test, the ablations, the
# predictions P1-P6, the conditioning experiment and the discrete-support check. Measured values only.
# Usage: python3 -I s5_supp.py <runs_dir> <out_dir>
import csv
import json
import sys
from pathlib import Path

runs, outd = Path(sys.argv[1]), Path(sys.argv[2])
(outd / "figures").mkdir(parents=True, exist_ok=True)
(outd / "tables").mkdir(parents=True, exist_ok=True)
sys.argv = [sys.argv[0], str(runs), str(outd / "figures")]
sys.path.insert(0, str(Path(__file__).resolve().parent))                   # the shared style module (this repository)
from s5_figures_style import *  # noqa: E402,F401,F403
from s5_figures_style import AG, EX, np  # noqa: E402

# ------------------------------------------------------------------------------------------------ Supplementary Fig. S2
C = Canvas(160, 92)
C.letter(0, 91, "a")
cases = [("E3", "mar_group", "E3, MAR (group)"), ("E3", "mnar_cell", "E3, MNAR (cell)"),
         ("E1", "mar_group", "E1, MAR (group)"), ("E1", "mnar_cell", "E1, MNAR (cell)")]
hs = {}
for i, (MOD, fam, ttl) in enumerate(cases):
    ax = C.ax(12 + 39 * i, 40, 27, 40)
    F = fam_rates(MOD).get(fam, {})
    rs = sorted(F)
    if rs:
        full = np.mean([F[r]["methods"][P]["down_full"] for r in rs])
        hs["Complete evidence"] = ax.axhline(full, color="black", lw=1.0, zorder=2)
        for m in ("Floor (zero fill)", NATIVE[MOD], "kNN", P):
            ys = [F[r]["methods"].get(m, {}).get("down") for r in rs]
            if any(y is None for y in ys):
                continue
            if m == P and all("down_ci" in F[r]["methods"][P] for r in rs):
                band(ax, rs, [F[r]["methods"][P]["down_ci"][0] for r in rs], [F[r]["methods"][P]["down_ci"][1] for r in rs], P)
            hs["Native missing-value model" if m == NATIVE[MOD] else SHORT.get(m, m)] = mline(ax, rs, ys, m)
        rate_axis(ax, rs)
    ax.set_title(ttl, loc="left")
    ax.set_ylabel(DOWN[MOD] if i in (0, 2) else "")
    ax.set_ylim((0, 0.42) if MOD == "E3" else (0.40, 0.75))
C.legend(list(hs.values()), list(hs.keys()), 12, 22, ncol=5)
C.save("FigS2_downstream_MAR_MNAR")

# ------------------------------------------------------------------------------------------------ Supplementary Fig. S3
C = Canvas(160, 112)
handles = {}
for row, famf in enumerate(("mcar_cell", "af")):
    C.letter(0, 111 - 50 * row, "ab"[row])
    for i, MOD in enumerate(("E1", "E2", "E3")):
        ax = C.ax(12 + 52.5 * i, 66 - 50 * row, 40, 36)
        fam = "mcar_cell" if famf == "mcar_cell" else AF[MOD]
        F = fam_rates(MOD).get(fam, {})
        rs = sorted(F)
        series = {m: [F[r]["methods"].get(m, {}).get("crps") for r in rs] for m in RECON}
        series = {m: ys for m, ys in series.items() if rs and all(y is not None for y in ys)}
        core = [max(ys) for m, ys in series.items() if m in (P, "kNN", "MICE", "DAE", "Mean", "Median")]
        top = 1.12 * max(core) if core else 1.0
        for m, ys in series.items():
            if m == P:
                band(ax, rs, [F[r]["methods"][P]["crps_ci"][0] for r in rs], [F[r]["methods"][P]["crps_ci"][1] for r in rs], P)
            handles.setdefault(SHORT.get(m, m), mline(ax, rs, ys, m))
        if rs:
            rate_axis(ax, rs, "MCAR rate" if famf == "mcar_cell" else HIT[MOD], ticks=(0.1, 0.3, 0.5, 0.7, 0.9))
            ax.set_ylim(0, top)
        ax.set_title(f"{MOD}, {'MCAR' if famf == 'mcar_cell' else AF[MOD].replace('/missing', ' (loss)')}", loc="left")
        ax.set_ylabel("CRPS (s.d. units)" if i == 0 else "")
order = [SHORT.get(m, m) for m in RECON if SHORT.get(m, m) in handles]
C.legend([handles[k] for k in order], order, 12, 6.5, ncol=6, loc="upper left")
C.save("FigS3_CRPS_by_rate")

# ------------------------------------------------------------------------------------------------ Supplementary Fig. S4
cost = (EX or {}).get("cost", {})
if cost:
    C = Canvas(160, 62)
    for col, met in enumerate(("nrmse", "crps")):
        C.letter(0 + 80 * col, 61, "ab"[col])
        ax = C.ax(14 + 80 * col, 10, 44, 42)
        for k, v in sorted(cost.items()):
            MOD = k.split("|")[0]
            for K_, ls in ((2, ":"), (10, "-")) if met == "crps" else ((1, ":"), (10, "-")):
                pts = sorted([(x["S"], x[met]) for x in v["grid"] if x["K"] == K_ and x.get(met) is not None and np.isfinite(x[met])])
                if pts:
                    ax.plot([q[0] for q in pts], [q[1] for q in pts], marker=MOD_M[MOD], ls=ls, color=MOD_C[MOD], mfc="white",
                            ms=3.0, lw=1.0, label=f"{MOD}, K = {K_}")
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 50])
        ax.set_xticklabels(["5", "10", "20", "50"])
        ax.set_xlabel("Sampling steps S")
        ax.set_ylabel(f"{met.upper()} at 50% MCAR")
        ax.set_ylim(0, None)
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    C.save("FigS4_quality_vs_steps_and_samples")

# ------------------------------------------------------------------------------------------------ Supplementary tables
def write_csv(name, rows):
    if rows:
        fields = list(dict.fromkeys(k for r in rows for k in r))          # union of keys, first-seen order
        with open(outd / "tables" / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(rows)


rows = list(csv.DictReader(open(AG / "summary_main.csv", encoding="utf-8")))
write_csv("TableS_all_methods_all_settings.csv", rows)
rep = []
for sd in sorted((runs / "E1" / "main").glob("seed*")):
    f = sd / "results" / "replays.json"
    if f.exists():
        for r in json.loads(f.read_text()):
            for m, v in r["methods"].items():
                rep.append({"seed": sd.name, "incident": r["incident"], "technique": r["technique"], "status": r["status"],
                            "scored_cells": r["scored_cells"], "method": m, "nrmse": v["nrmse"], "mae": v["mae"], "crps": v["crps"]})
write_csv("TableS_replays_D1.csv", rep)
d3 = []
for sd in sorted((runs / "E1" / "main").glob("seed*")):
    f = sd / "results" / "d3.json"
    if f.exists():
        j = json.loads(f.read_text())
        for fa, st in j["settings"].items():
            for m, v in st.items():
                d3.append({"seed": sd.name, "mask": fa, "method": m, "nrmse": v.get("nrmse"), "crps": v.get("crps"),
                           "tactic_macro_roc_auc": v.get("macro_roc_auc"), "complete_macro_roc_auc": j["complete_macro_roc_auc"]})
        for r in j["replays"]:
            for m in [k for k in r if isinstance(r[k], dict)]:
                d3.append({"seed": sd.name, "mask": f"replay {r['archive']} {r['channel']} ({r['status']})", "method": m,
                           "nrmse": r[m]["nrmse"], "crps": r[m].get("crps"), "tactic_macro_roc_auc": None, "complete_macro_roc_auc": None})
write_csv("TableS_cross_source_D3.csv", d3)
ab = json.loads((AG / "ablations.json").read_text()) if (AG / "ablations.json").exists() else {}
write_csv("TableS_ablations.csv", [{"ablation": k, **{kk: v[kk] for kk in v if kk != "settings"}} for k, v in ab.items()])
ab_set = [{"ablation": k, "setting": s, **vv} for k, v in ab.items() for s, vv in v["settings"].items()]
write_csv("TableS_ablations_by_setting.csv", ab_set)
vd = json.loads((AG / "verdicts.json").read_text()) if (AG / "verdicts.json").exists() else {}
write_csv("TableS_predictions_P1_P6.csv", [{"prediction": k, "verdict": vd[k]["verdict"]} for k in ("P1", "P2", "P3", "P4", "P5", "P6") if k in vd])
ex = json.loads((AG / "extras.json").read_text()) if (AG / "extras.json").exists() else {}
cond = [{"run": k, "setting": s, "hidden": v["hidden"], "rows": v["rows"], "scored_cells": v["scored_cells"],
         "full_nrmse": v["full"]["nrmse"], "hidden_nrmse": v["hidden_context"]["nrmse"], "full_crps": v["full"]["crps"],
         "hidden_crps": v["hidden_context"]["crps"]} for k, r in ex.get("cond", {}).items() for s, v in r["settings"].items()]
write_csv("TableS_conditioning.csv", cond)
sc = json.loads((AG / "support_check.json").read_text()) if (AG / "support_check.json").exists() else {}
write_csv("TableS_support_check.csv", [{"modality": m, "setting": s, "variant": var, **{k: v for k, v in st.items()}}
                                       for m, mv in sc.get("modalities", {}).items() for s, sv in mv["settings"].items()
                                       for var, st in sv.items() if isinstance(st, dict)])
print("supplementary figures and tables written to", outd)
