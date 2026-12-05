# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S5: data for Fig. 9b (incident-level tactic findings: deviation from complete evidence, degraded versus
# reconstructed, T1685.005 at 50%, seed-averaged) and Fig. 9c (replay of the confirmed clearing: Security events per
# window — observed, inferred median, the raw 5-95% sample band and the conformal band — against the forwarded copy).
# The conformal band uses the calibration quantiles of the seed-0 T1685.005 setting at 50%, recomputed exactly as in
# s5_main.py (same mask and sampling seeds); per-cell intervals are mapped to event counts and summed per window.
# Usage: python3 -I s5_casestudy.py <src_dir> <proc_dir> <runs_dir>
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import data, evaluate as ev, masks, models  # noqa: E402

proc, runs = Path(sys.argv[2]), Path(sys.argv[3])
AG = runs / "aggregate"
AG.mkdir(parents=True, exist_ok=True)
D = data.load_e1(proc)
SP = np.load(runs / "E1" / "split.npz")
test, cal = SP["test"], SP["cal"]
u = np.unique(D["inc"][test])
lab = D["has_label"][u]
dg, rc, orc = [], [], []
for sd in sorted((runs / "E1" / "main").glob("seed*")):
    f = list((sd / "results").glob("*_T1685.005@0.5.npz"))
    o = sd / "oracle_units.npz"
    if not f or not o.exists():
        continue
    z = np.load(f[0])
    dg.append(z["Floor (zero fill)|down"])
    rc.append(z["EvidenceDiff-Mal|down"])
    orc.append(np.load(o)["out"])
if dg:
    full = np.mean(orc, 0)[lab]
    dev_d, dev_r = np.abs(np.mean(dg, 0)[lab] - full), np.abs(np.mean(rc, 0)[lab] - full)
    np.savez_compressed(AG / "fig9b.npz", degraded=dev_d, reconstructed=dev_r, tactics=np.array(D["tactics"]), seeds=len(dg))
    per_tac = {t: [float(dev_d[:, j].mean()), float(dev_r[:, j].mean())] for j, t in enumerate(D["tactics"])}
    print("fig9b:", len(dg), "seeds;", int(lab.sum()), "incidents; mean deviation degraded", round(float(dev_d.mean()), 4),
          "reconstructed", round(float(dev_r.mean()), 4))
    (AG / "fig9b_summary.json").write_text(json.dumps({"seeds": len(dg), "incidents": int(lab.sum()),
                                                        "mean_deviation_degraded": float(dev_d.mean()),
                                                        "mean_deviation_reconstructed": float(dev_r.mean()),
                                                        "share_cells_reconstructed_closer": float((dev_r < dev_d).mean()),
                                                        "per_tactic_degraded_reconstructed": per_tac}, indent=1))
conf = [r for r in D["replays"] if r["status"] == "confirmed"]
f = runs / "E1" / "main" / "seed0" / "results" / f"replay_{conf[0]['iid']}.npz" if conf else None
if conf and f.exists():
    r = conf[0]
    z = np.load(f)
    X, mu, sd_ = D["X"], D["mu"], D["sd"]
    zf = lambda a: ((a - mu) / sd_).astype(np.float32)
    lo_z, hi_z = zf(D["lo"][None])[0], zf(D["hi"][None])[0]
    GROUP_ID = np.unique(D["groups"], return_inverse=True)[1]
    # calibration quantiles of the seed-0 T1685.005 setting at 50% (as in s5_main.py)
    si = int(sorted((runs / "E1" / "main" / "seed0" / "results").glob("*_T1685.005@0.5.json"))[0].name.split("_")[0])
    P = models.EvidenceDiff(X.shape[1], n_ctx=4, h=512, seed=0, lo=lo_z, hi=hi_z).load(runs / "E1" / "main" / "seed0" / "models" / "P.pt")
    xc, oc, _, tyc = masks.make("E1", "T1685.005", X[cal], 0.5, np.random.default_rng([0, si, 1]), data.spec_of(D, cal))[:4]
    smp_c = P.sample(zf(xc), oc, np.full(len(cal), tyc), K=10, S=50, nb=models.neighbours(D["inc"][cal]), seed=si + 500,
                     fixed=~D["native"][cal], x_fixed=zf(X[cal]))
    qh = ev.conformal_fit(smp_c, zf(X[cal]), ~oc & D["native"][cal], GROUP_ID, alpha=0.10, gamma=0.01)
    S_, Zr, obs = z["samples"], z["Z"], z["obs"]
    rows = r["inc_rows"]
    scored = ~obs & D["native"][rows]
    cv, half = ev.conformal_apply(S_, Zr, scored, GROUP_ID, qh, gamma=0.01)
    med = np.median(S_, 0)
    cols = D["cols"]
    sel = np.array([c[0] == "security" and c[1] == "count" for c in cols])
    raw = lambda zz: np.clip(zz * sd_ + mu, 0, None)                    # log(1 + count) per cell
    tot = lambda zz: np.log1p(np.expm1(raw(zz))[..., sel].sum(-1))
    St = tot(S_)
    truth, median = tot(Zr), np.median(St, 0)
    lo_s, hi_s = np.quantile(St, 0.05, 0), np.quantile(St, 0.95, 0)
    lo_c = np.log1p(np.expm1(raw(np.where(scored, med - half, Zr)))[..., sel].sum(-1))
    hi_c = np.log1p(np.expm1(raw(np.where(scored, med + half, Zr)))[..., sel].sum(-1))
    destroyed = ~obs[:, sel].any(1) & D["native"][rows][:, sel].any(1)
    ins_s = (truth >= lo_s) & (truth <= hi_s)
    ins_c = (truth >= lo_c) & (truth <= hi_c)
    np.savez_compressed(AG / "fig9c.npz", truth=truth, median=median, lo=lo_s, hi=hi_s, lo_conf=lo_c, hi_conf=hi_c,
                        observed_mask=~destroyed, title=f"Confirmed clearing replay ({r['technique']}, Security)")
    summ = {"descriptor": r["descriptor"], "technique": r["technique"], "windows": int(len(destroyed)), "destroyed_windows": int(destroyed.sum()),
            "cell_conformal_coverage_alpha0.1": cv["coverage"], "window_sum_raw_5_95_coverage": float(ins_s[destroyed].mean()),
            "window_sum_conformal_coverage": float(ins_c[destroyed].mean()),
            "median_minus_truth_mean": float((median - truth)[destroyed].mean()), "setting_index": si}
    (AG / "fig9c_summary.json").write_text(json.dumps(summ, indent=1))
    print("fig9c:", json.dumps(summ))
