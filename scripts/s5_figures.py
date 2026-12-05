# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S5: results figures 7-10 from the aggregated run files (measured values only). Every figure is laid out in
# millimetres at its final size (160 mm text width) and saved without cropping, so lettering stays at 7 pt (bold 9-pt
# panel letters, as in Figs. 1-6). Okabe-Ito colours with a distinct marker and line style per method, so the meaning
# survives grey-scale printing; no dual axes; bars start at zero; error bars and bands are bootstrap 95% CIs over test
# units; solid tints instead of transparency (EPS-safe). Observed evidence is drawn blue and solid, inferred evidence
# orange, dashed and hatched, as in Figs. 1-6.
# Usage: python3 -I s5_figures.py <runs_dir> <fig_dir>
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))                   # the shared style module (this repository)
from s5_figures_style import *  # noqa: E402,F401,F403
from s5_figures_style import AG, EX, NOTES, T, Canvas, Line2D, Patch, json, np, plt, runs  # noqa: E402,F401

# ============================================================================================ Figure 7
C = Canvas(160, 212)
# (a) downstream findings against the missing rate
C.letter(0, 211, "a")
cases = [("E3", "mcar_cell", "E3, MCAR"), ("E3", AF["E3"], "E3, T1027.002 (loss)"),
         ("E1", "mcar_cell", "E1, MCAR"), ("E1", AF["E1"], "E1, T1685.005")]
hs = {}
for i, (MOD, fam, ttl) in enumerate(cases):
    ax = C.ax(12 + 39 * i, 170, 27, 32)
    F = fam_rates(MOD).get(fam, {})
    rs = sorted(F)
    if rs:
        full = np.mean([F[r]["methods"][P]["down_full"] for r in rs if P in F[r]["methods"]])
        hs["Complete evidence"] = ax.axhline(full, color="black", lw=1.0, zorder=2)
        for m in ("Floor (zero fill)", NATIVE[MOD], "kNN", P):
            ys = [F[r]["methods"].get(m, {}).get("down") for r in rs]
            if any(y is None for y in ys):
                continue
            if m == P and all("down_ci" in F[r]["methods"][P] for r in rs):
                band(ax, rs, [F[r]["methods"][P]["down_ci"][0] for r in rs], [F[r]["methods"][P]["down_ci"][1] for r in rs], P)
            h = mline(ax, rs, ys, m)
            hs["Native missing-value model" if m == NATIVE[MOD] else SHORT.get(m, m)] = h
        rate_axis(ax, rs, "Missing rate" if fam == "mcar_cell" else HIT[MOD])
    ax.set_title(ttl, loc="left")
    ax.set_ylabel(DOWN[MOD] if i in (0, 2) else "")
    if MOD == "E3":
        ax.set_ylim(0, 0.42)
    else:
        ax.set_ylim(0.40, 0.75)
C.legend(list(hs.values()), list(hs.keys()), 12, 158, ncol=5)
# (b) reconstruction error under MCAR for every method: NRMSE (top row) and CRPS (bottom row)
C.letter(0, 148, "b")
handles = {}
for row, met in enumerate(("nrmse", "crps")):
    for i, MOD in enumerate(("E1", "E2", "E3")):
        ax = C.ax(12 + 52.5 * i, 117 - 33 * row, 40, 23)
        F = fam_rates(MOD).get("mcar_cell", {})
        rs = sorted(F)
        series = {m: [F[r]["methods"].get(m, {}).get(met) for r in rs] for m in RECON}
        series = {m: ys for m, ys in series.items() if rs and all(y is not None for y in ys)}
        core = [max(ys) for m, ys in series.items() if m in (P, "kNN", "MICE", "DAE", "Mean", "Median")]
        top = 1.12 * max(core) if core else 1.0
        off = []
        for m, ys in series.items():
            if m == P:
                band(ax, rs, [F[r]["methods"][P][f"{met}_ci"][0] for r in rs], [F[r]["methods"][P][f"{met}_ci"][1] for r in rs], P)
            handles.setdefault(SHORT.get(m, m), mline(ax, rs, ys, m, ms=2.6))
            if max(ys) > top:
                off.append(f"{SHORT.get(m, m)} {min(ys):.1f}–{max(ys):.1f}")
        if rs:
            rate_axis(ax, rs, "MCAR rate" if row == 1 else "", ticks=(0.1, 0.3, 0.5, 0.7, 0.9))
            if row == 0:
                ax.set_xticklabels([])
            ax.set_ylim(0, top)
            if off:                                                 # stated in the caption (fig_notes.json)
                NOTES.setdefault(f"fig7b_off_scale_{met}", {})[MOD] = off
                ax.plot([0.92], [0.985], marker="^", color=OI["grey"], ms=3.0, transform=ax.transAxes, clip_on=False)
        if row == 0:
            ax.set_title(LABEL[MOD], loc="left")
        ax.set_ylabel(("NRMSE" if met == "nrmse" else "CRPS") if i == 0 else "")
order = [SHORT.get(m, m) for m in RECON if SHORT.get(m, m) in handles]
C.legend([handles[k] for k in order], order, 12, 73, ncol=6)
# (c) recovery ratio with 95% CIs at 50% for E3
C.letter(0, 64, "c")
ax = C.ax(37, 8, 36, 47)
F = fam_rates("E3")
fams_c = [("mcar_cell", "MCAR", "o", -0.22), ("mnar_cell", "MNAR", "s", 0.0), (AF["E3"], "T1027.002", "^", 0.22)]
meths_c = [m for m in RECON + [NATIVE["E3"]] if any(F.get(f, {}).get(0.5, {}).get("methods", {}).get(m, {}).get("recovery") is not None
                                                     for f, *_ in fams_c)]
for j, m in enumerate(meths_c):
    for fam, lab, mk, off in fams_c:
        st = F.get(fam, {}).get(0.5, {}).get("methods", {}).get(m)
        if not st or st.get("recovery") is None:
            continue
        v, ci = st["recovery"], st.get("recovery_ci", [np.nan, np.nan])
        c = STYLE.get(m, (OI["grey"],))[0]
        xe = [[max(0, v - ci[0])], [max(0, ci[1] - v)]] if np.isfinite(ci).all() else None
        ax.errorbar(v, j + off, xerr=xe, fmt=mk, color=c, mfc=c if m == P else "white", mec=c, ms=3.0, lw=1.0, capsize=1.4, zorder=3)
ax.axvline(0, color="black", lw=1.0)
ax.axvline(1, color="black", lw=1.0, ls=":")
ax.set_yticks(range(len(meths_c)))
ax.set_yticklabels([SHORT.get(m, m) for m in meths_c])
ax.set_ylim(len(meths_c) - 0.5, -0.5)
ax.set_xlabel("Recovery ratio R, E3 family accuracy")
ax.set_title("E3, 50% loss", loc="left")
ax.legend(handles=[Line2D([], [], color="black", marker=mk, ls="none", mfc="white", ms=3.0, label=lab) for _, lab, mk, _ in fams_c],
          loc="upper left", frameon=False, ncol=1, handletextpad=0.1)
# (d) per technique at 50%: NRMSE and CRPS of P relative to the best baseline (95% CI)
C.letter(78, 64, "d")
ax = C.ax(117, 8, 41, 47)
rows = []
for MOD in ("E1", "E2", "E3"):
    for k, r in sorted(T[MOD].get("settings", {}).items(), key=lambda kv: kv[1]["family"]):
        if r["rate"] != 0.5 or not r["family"].startswith("T"):
            continue
        cm = r.get("comparison", {})
        if "nrmse" not in cm or "crps" not in cm:
            continue
        ent = [MOD, r["family"]]
        for met in ("nrmse", "crps"):
            c = cm[met]
            bv = c["baseline_value"]
            ent += [100 * c["diff"] / bv, 100 * c["diff_ci"][0] / bv, 100 * c["diff_ci"][1] / bv]
        rows.append(ent)
for i, (MOD, fam, vn, ln, hn, vc, lc, hc) in enumerate(rows):
    for v, lo, hi, mk, off in ((vn, ln, hn, "o", -0.17), (vc, lc, hc, "D", 0.17)):
        win = hi < 0
        ax.plot([lo, hi], [i + off, i + off], color=MOD_C[MOD], lw=1.0, zorder=2)
        ax.plot(v, i + off, marker=mk, color=MOD_C[MOD], mfc=MOD_C[MOD] if win else "white", mec=MOD_C[MOD], ms=3.0, zorder=3)
ax.axvline(0, color="black", lw=1.0)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([tech_label(r[0], r[1]) for r in rows])
ax.set_ylim(len(rows) - 0.5, -0.5)
lim = max([abs(x) for r in rows for x in (r[3], r[4], r[6], r[7])] + [10])
ax.set_xlim(-min(lim, 80) * 1.05, min(lim, 80) * 1.05)
ax.set_xlabel("Change vs best baseline (%)")
ax.set_title("Technique masks, 50%", loc="left")
ax.legend(handles=[Line2D([], [], color="black", marker="o", ls="none", mfc="white", ms=3.0, label="NRMSE"),
                   Line2D([], [], color="black", marker="D", ls="none", mfc="white", ms=3.0, label="CRPS")],
          loc="lower left", bbox_to_anchor=(0.0, 1.07), ncol=2, frameon=False, handletextpad=0.1, columnspacing=0.8)
C.save("Fig7_degradation_reconstruction_comparison")

# ============================================================================================ Figure 8
C = Canvas(160, 150)
C.letter(0, 149, "a")
for i, MOD in enumerate(("E1", "E2", "E3")):
    ax = C.ax(11 + 23.5 * i, 92, 16, 46)
    tp = T[MOD].get("temporal")
    if tp:
        xs = []
        for m, vals in tp["periods"].items():
            if m not in (P, "kNN", "DAE", "Mean"):
                continue
            xs = [v[0] for v in vals]
            mline(ax, range(len(xs)), [v[1] for v in vals], m)
        ns = [v[2] for v in tp["periods"][P]]
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([(x[-2:] if MOD != "E3" else f"T{int(x) + 1}") + f"\n{n}" for x, n in zip(xs, ns)])
        if tp.get("within_period_P_nrmse") is not None:
            ax.axhline(tp["within_period_P_nrmse"], color=STYLE[P][0], lw=1.0, ls=(0, (1, 1.5)))
        ax.set_xlim(-0.5, len(xs) - 0.5)
        ax.set_ylim(0, None)
        ax.set_title(f"{MOD}\nAUT {tp['aut_P']:.2f}" if tp.get("aut_P") is not None else MOD, loc="left")
    ax.set_xlabel({"E1": "Year (20–); n", "E2": "Year (20–); n", "E3": "Tercile; n"}[MOD])
    ax.set_ylabel("NRMSE, MCAR 50%" if i == 0 else "")
hh = [Line2D([], [], color=STYLE[m][0], marker=STYLE[m][1], ls=STYLE[m][2], mfc=STYLE[m][0] if m == P else "white",
             ms=3.0, lw=1.5 if m == P else 1.0) for m in (P, "kNN", "DAE", "Mean")] + \
     [Line2D([], [], color=STYLE[P][0], ls=(0, (1, 1.5)), lw=1.0)]
C.legend(hh, [P, "kNN", "DAE", "Mean", "EvidenceDiff-Mal within period"], 3, 79, ncol=3)
# (b) cross-source D1 -> D3
C.letter(82, 149, "b")
ax = C.ax(97, 92, 61, 46)
d3f = [json.loads(p.read_text()) for p in sorted((runs / "E1" / "main").glob("seed*/results/d3.json"))]
if d3f:
    fams = list(d3f[0]["settings"])
    meths = [m for m in (P, "kNN", "MICE", "DAE", "Mean", "LOCF", "Linear interpolation") if m in d3f[0]["settings"][fams[0]]]
    w = 0.8 / len(meths)
    hd = []
    for j, m in enumerate(meths):
        v = [np.mean([f["settings"][fa][m]["nrmse"] for f in d3f if m in f["settings"][fa]]) for fa in fams]
        c, mk, _ = STYLE[m]
        hd.append(ax.plot(np.arange(len(fams)) + j * w - 0.4 + w / 2, v, ls="none", marker=mk, color=c, mfc=c if m == P else "white",
                          mec=c, ms=3.2, zorder=3)[0])
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels([f.replace("@0.5", "").replace("mcar_cell", "MCAR").replace("mnar_cell", "MNAR") for f in fams])
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
    ax.yaxis.set_major_locator(FixedLocator([2, 3, 4, 6, 8, 10, 15, 20]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("NRMSE on D3 (trained on D1)")
    ax.set_xlabel("Mask at 50%")
    ax.set_title(f"D3: {d3f[0]['archives']} archives, {d3f[0]['windows']} windows", loc="left")
    C.legend(hd, [SHORT.get(m, m) for m in meths], 97, 79, ncol=3)
# (c) conformal coverage against nominal (test and within period)
C.letter(0, 64, "c")
ax = C.ax(11, 8, 48, 50)
fam_c = {"mcar_cell": (OI["blue"], "MCAR"), "mnar_cell": (OI["verm"], "MNAR"), "af": (OI["green"], "anti-forensic")}
off = {"E1": -0.008, "E2": 0.0, "E3": 0.008}
for MOD in ("E1", "E2", "E3"):
    F = fam_rates(MOD)
    for fk, (c, _) in fam_c.items():
        r = F.get(AF[MOD] if fk == "af" else fk, {}).get(0.5)
        if not r or "conformal" not in r:
            continue
        for a, v in r["conformal"].items():
            x = 1 - float(a) + off[MOD]
            ax.plot(x, v["test_coverage"], marker=MOD_M[MOD], color=c, mfc=c, ms=3.2, ls="none", zorder=3)
            if v.get("within_coverage") is not None:
                ax.plot(x + 0.004, v["within_coverage"], marker=MOD_M[MOD], color=c, mfc="white", ms=3.2, ls="none", zorder=3)
ax.plot([0.75, 1.0], [0.75, 1.0], color="black", lw=1.0, zorder=1)
ax.set_xlim(0.77, 0.97)
ax.set_ylim(0.70, 1.0)
ax.set_xticks([0.8, 0.9, 0.95])
ax.set_xlabel("Nominal coverage 1 − α")
ax.set_ylabel("Empirical coverage")
hc = [Line2D([], [], color=c, marker="s", ls="none", ms=3.2) for c, _ in fam_c.values()] + \
     [Line2D([], [], color="black", marker=MOD_M[m], ls="none", mfc="black", ms=3.2) for m in MOD_M] + \
     [Line2D([], [], color="black", marker="o", ls="none", mfc="white", ms=3.2)]
ax.legend(hc, [l for _, l in fam_c.values()] + list(MOD_M) + ["within period"], loc="upper left", bbox_to_anchor=(1.02, 1.0),
          frameon=False, ncol=1)
# (d) risk-coverage
C.letter(82, 64, "d")
ax = C.ax(97, 8, 40, 50)
hr = []
for MOD in ("E1", "E2", "E3"):
    for fam, ls in (("mcar_cell", "-"), ("mnar_cell", ":")):
        r = fam_rates(MOD).get(fam, {}).get(0.5)
        if r and r.get("abstention"):
            rc = np.array(r["abstention"]["risk_coverage"], dtype=float)
            rc = rc[np.isfinite(rc[:, 1])]
            hr.append((ax.plot(rc[:, 0], rc[:, 1], ls=ls, marker=MOD_M[MOD], ms=2.4, color=MOD_C[MOD], mfc="white", lw=1.0)[0],
                       f"{MOD} {'MCAR' if fam == 'mcar_cell' else 'MNAR'}"))
ax.set_xlim(0, 1.02)
ax.set_ylim(0, None)
ax.set_xlabel("Accepted share")
ax.set_ylabel("NRMSE of accepted reconstructions")
ax.legend([h for h, _ in hr], [l for _, l in hr], loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, ncol=1)
C.save("Fig8_robustness_reliability_uncertainty")

# ============================================================================================ Figure 9
C = Canvas(160, 168)
C.letter(0, 167, "a")
ax = C.ax(40, 88, 38, 74)
gap = EX.get("gap", {})
rows = []
for MOD in ("E1", "E2", "E3"):
    rr = [v for k, v in gap.items() if k.startswith(MOD)]
    if rr:
        for t in rr[0]["per_technique"]:
            v = [r["per_technique"][t]["roc_auc"] for r in rr if t in r["per_technique"]]
            rows.append((MOD, t, np.mean(v), np.min(v), np.max(v), False))
        if MOD == "E1" and rr[0].get("replays"):
            for j, rp in enumerate(rr[0]["replays"]):
                v = [r["replays"][j]["roc_auc"] for r in rr if r.get("replays") and r["replays"][j]["roc_auc"] is not None]
                if v:
                    kind = "switch-off" if rp["technique"] != "T1685.005" else f"clearing, {rp['status'].split(' ')[0][:-2] + '.' if rp['status'].startswith('un') else 'conf.'}"
                    kind = {"clearing, unconfirm.": "clearing, unconf."}.get(kind, kind)
                    rows.append(("E1", f"replay: {kind}", np.mean(v), np.min(v), np.max(v), True))
for i, (MOD, t, mn, lo, hi, real) in enumerate(rows):
    ax.barh(i, mn, height=0.62, color="white" if real else tint(MOD_C[MOD], 0.55), edgecolor=MOD_C[MOD], lw=1.0,
            hatch="////" if real else None, zorder=2)
    ax.plot([lo, hi], [i, i], color="black", lw=1.0, zorder=3)
ax.axvline(0.5, color="black", lw=1.0, ls=":")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([tech_label(r[0], r[1]) if not r[5] else f"E1 {r[1]}" for r in rows])
ax.set_ylim(len(rows) - 0.5, -0.5)
ax.set_xlim(0, 1)
ax.set_xlabel("Gap/tamper detection ROC-AUC")
# (b) incident-level tactic findings
C.letter(84, 167, "b")
ax = C.ax(100, 100, 44, 62)
hm = AG / "fig9b.npz"
if hm.exists():
    z = np.load(hm, allow_pickle=True)
    Dg, Rc, tac = z["degraded"], z["reconstructed"], [str(t) for t in z["tactics"]]
    o = np.argsort(-(Rc.mean(1) - Dg.mean(1)))
    vmax = float(np.quantile(np.concatenate([Dg, Rc]), 0.98))
    M_ = np.concatenate([Dg[o], np.full((Dg.shape[0], 1), np.nan), Rc[o]], 1)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("white")
    im = ax.imshow(M_, aspect="auto", cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_xticks(list(range(len(tac))) + list(range(len(tac) + 1, 2 * len(tac) + 1)))
    ax.set_xticklabels(tac + tac, rotation=90)
    ax.set_yticks([])
    ax.set_ylabel(f"Test incidents with tactic labels (n = {Dg.shape[0]})")
    ax.set_title("degraded" + " " * 22 + "reconstructed", loc="center")
    ax.spines[["left", "bottom"]].set_visible(False)
    cax = C.ax(146, 100, 2.5, 62)
    cb = C.fig.colorbar(im, cax=cax)
    cb.set_label("|score − complete-evidence score|")
    cb.outline.set_linewidth(1.0)
# (c) case study timeline (confirmed clearing replay)
C.letter(0, 72, "c")
ax = C.ax(12, 8, 64, 52)
cs = AG / "fig9c.npz"
if cs.exists():
    z = np.load(cs, allow_pickle=True)
    x = np.arange(len(z["truth"]))
    o = z["observed_mask"].astype(bool)
    hc = [ax.plot(x, z["truth"], color=OI["lgrey"], lw=0.8, zorder=2)[0]]
    hc.append(ax.plot(x, np.where(o, z["truth"], np.nan), color=OBS_C, lw=1.0, ls="-", zorder=3)[0])
    lo_, hi_ = np.where(~o, z["lo_conf"], np.nan), np.where(~o, z["hi_conf"], np.nan)
    ax.fill_between(x, lo_, hi_, facecolor=tint(INF_C, 0.82), edgecolor=INF_C, hatch="////", lw=0, zorder=1)
    hc.append(Patch(facecolor=tint(INF_C, 0.82), edgecolor=INF_C, hatch="////"))
    hc.append(ax.plot(x, np.where(~o, z["median"], np.nan), color=INF_C, lw=1.0, ls="--", zorder=4)[0])
    ax.set_xlabel("30-s window of the incident")
    ax.set_ylabel("Security events per window, log(1 + n)")
    ax.set_xlim(0, len(x))
    ax.set_ylim(0, 1.55 * np.nanmax([np.nanmax(z["truth"]), np.nanmax(hi_)]))
    ax.legend(hc, ["Forwarded copy (truth)", "Observed", "Inferred: conformal band", "Inferred: median, K = 10"],
              loc="upper left", frameon=False, ncol=2, columnspacing=0.8, bbox_to_anchor=(0.0, 1.0))
    ax.set_title(str(z["title"]), loc="left")
# (d) false insertion: share of units with an inserted finding against acceptance (anti-forensic 50%), and FIR per
# finding against the number of samples K (all accepted)
C.letter(84, 72, "d")
ax = C.ax(98, 8, 32, 52)
hd = []
for MOD in ("E1", "E2", "E3"):
    r = fam_rates(MOD).get(AF[MOD], {}).get(0.5)
    if r and r.get("abstention"):
        rc = np.array(r["abstention"]["risk_coverage"], dtype=float)
        rc = rc[np.isfinite(rc[:, 2])]
        hd.append((ax.plot(rc[:, 0], rc[:, 2], marker=MOD_M[MOD], ms=2.4, color=MOD_C[MOD], mfc="white", lw=1.0)[0],
                   f"{MOD} {AF[MOD].split('/')[0]}"))
hd.append((ax.axhline(0.05, color="black", lw=1.0, ls=":"), "φ = 0.05"))
ax.set_xlim(0, 1.02)
ax.set_ylim(0, None)
ax.set_xlabel("Accepted share")
ax.set_ylabel("Units with an inserted finding")
ax.legend([h for h, _ in hd], [l for _, l in hd], loc="center left", frameon=False)
ax2 = C.ax(140, 8, 18, 52)
fk = EX.get("firk", {})
for k, v in sorted(fk.items()):
    MOD = k.split("|")[0]
    for tname, byk in v.get("by_K", {}).items():
        if tname.split("/")[0] != AF[MOD].split("/")[0]:
            continue
        ks = sorted(int(a) for a in byk)
        ax2.plot(range(len(ks)), [byk[str(K_)]["fir"] for K_ in ks], ls="-", marker=MOD_M[MOD], color=MOD_C[MOD],
                 mfc="white", ms=2.6, lw=1.0, zorder=3)
        ax2.set_xticks(range(len(ks)))
        ax2.set_xticklabels([str(K_) for K_ in ks])
ax2.axhline(0.05, color="black", lw=1.0, ls=":")
ax2.set_ylim(0, None)
ax2.set_xlabel("Samples K")
ax2.set_ylabel("FIR per finding")
C.save("Fig9_antiforensic_evidence_case_study")

# ============================================================================================ Figure 10
C = Canvas(160, 128)
C.letter(0, 127, "a")
ax = C.ax(12, 76, 22, 44)
led = EX.get("ledger", {})
if led:
    v = list(led.values())
    vals = [np.mean([x["append_ms_per_1000"] for x in v]), np.mean([x["verify_ms_per_1000"] for x in v])]
    ax.bar(range(2), vals, width=0.55, color=tint(OI["grey"], 0.6), edgecolor=OI["grey"], lw=1.0)
    for i, val in enumerate(vals):
        ax.text(i, val, f"{val:,.0f}", ha="center", va="bottom")
    ax.set_xticks(range(2))
    ax.set_xticklabels(["Append", "Verify"])
    ax.set_ylabel("ms per 1,000 ledger entries")
    ax.set_ylim(0, 1.3 * max(vals))
    ax.set_title(f"{np.mean([x['bytes_per_entry'] for x in v]):.0f} bytes per entry", loc="left")
    td = v[0]["tamper_detection_rate"]
    ax2 = C.ax(68, 76, 22, 44)
    names = list(td)
    nice = {"relabel inferred as observed": "inferred → observed", "altered digest": "altered digest", "deleted entry": "deleted entry",
            "swapped entries": "swapped entries", "truncated tail": "truncated tail"}
    ax2.barh(range(len(names)), [100 * td[n] for n in names], height=0.6, color=tint(OI["green"], 0.55), edgecolor=OI["green"], lw=1.0)
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels([nice.get(n, n) for n in names])
    ax2.set_ylim(len(names) - 0.5, -0.5)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Tampering detected (%)")
C.letter(98, 127, "b")
ax = C.ax(112, 76, 46, 44)
mia = EX.get("mia", {})
if mia:
    meths = [m for m in (P, "DAE", "GAIN", "MIWAE", "not-MIWAE", "kNN", "MICE") if m in next(iter(mia.values()))["methods"]]
    for j, MOD in enumerate(("E1", "E2", "E3")):
        rr = [v for k, v in mia.items() if k.startswith(MOD)]
        for i, m in enumerate(meths):
            vals = [r["methods"][m]["mia_auc"] for r in rr if m in r["methods"]]
            if not vals:
                continue
            c = STYLE[m][0]
            xx = i + (j - 1) * 0.25
            ax.vlines(xx, min(vals), max(vals), color=c, lw=1.0)
            ax.plot(xx, np.mean(vals), marker=MOD_M[MOD], color=c, mfc=c if m == P else "white", ms=3.2, ls="none")
    ax.axhline(0.5, color="black", lw=1.0, ls=":")
    ax.set_xticks(range(len(meths)))
    ax.set_xticklabels([SHORT.get(m, m) for m in meths], rotation=35, ha="right")
    ax.set_ylabel("Membership-inference ROC-AUC")
    ax.legend(handles=[Line2D([], [], color="black", marker=MOD_M[m], ls="none", mfc="white", ms=3.2, label=m) for m in MOD_M],
              loc="lower left", bbox_to_anchor=(0.0, 1.02), frameon=False, ncol=3)
C.letter(0, 58, "c")
ax = C.ax(40, 8, 40, 46)
dep = EX.get("depend", {})
if dep:
    rws = []
    for k, v in sorted(dep.items()):
        for t, s in v["per_technique"].items():
            if s.get("dependence_quartiles"):
                rws.append((tech_label(k.split("|")[0], t), s["dependence_quartiles"], s["dependence_mean"], k.split("|")[0]))
    for i, (lab, q, mn, MOD) in enumerate(rws):
        ax.plot([q[0], q[2]], [i, i], color=tint(MOD_C[MOD], 0.45), lw=4.0, solid_capstyle="butt", zorder=2)
        ax.plot(q[1], i, marker="|", color="black", ms=6, mew=1.2, zorder=3)
        ax.plot(mn, i, marker="o", color=STYLE[P][0], mfc="white", ms=3.2, zorder=4)
    ax.set_yticks(range(len(rws)))
    ax.set_yticklabels([r[0] for r in rws])
    ax.set_ylim(len(rws) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of a finding's attribution on inferred cells")
    ax.legend(handles=[Line2D([], [], color=OI["grey"], lw=4.0, label="IQR"),
                       Line2D([], [], color="black", marker="|", ls="none", ms=6, label="median"),
                       Line2D([], [], color=STYLE[P][0], marker="o", ls="none", mfc="white", ms=3.2, label="mean")],
              loc="lower left", bbox_to_anchor=(0.0, 1.02), frameon=False, ncol=3, columnspacing=0.8)
C.letter(98, 58, "d")
ax = C.ax(112, 8, 46, 46)
cost = EX.get("cost", {})
for k, v in sorted(cost.items()):
    MOD = k.split("|")[0]
    for K_, ls in ((1, ":"), (10, "-")):
        pts = sorted([(x["S"], x["ms_per_record"]) for x in v["grid"] if x["K"] == K_])
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=MOD_M[MOD], ls=ls, color=MOD_C[MOD], mfc="white",
                    ms=3.0, lw=1.0, label=f"{MOD}, K = {K_}")
if cost:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator([5, 10, 20, 50]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    hh = [Line2D([], [], color=MOD_C[m], marker=MOD_M[m], ls="none", mfc="white", ms=3.0) for m in ("E1", "E2", "E3")] + \
         [Line2D([], [], color="black", ls=":", lw=1.0), Line2D([], [], color="black", ls="-", lw=1.0)]
    ax.legend(hh, ["E1", "E2", "E3", "K = 1", "K = 10"], loc="lower left", bbox_to_anchor=(-0.12, 1.02), frameon=False, ncol=5,
              columnspacing=0.7, handletextpad=0.2, handlelength=1.6)
ax.set_xlabel("Sampling steps S")
ax.set_ylabel("ms per record (2 vCPUs)")
C.save("Fig10_provenance_privacy_explanation_cost")
(AG / "fig_notes.json").write_text(json.dumps(NOTES, indent=1))
print("figures written to", figd)
