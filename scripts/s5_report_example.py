# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S5: end-to-end case study at report level (Fig. 9c and Supplementary Note). The confirmed D1 clearing replay
# is carried through acquisition, gap detection, reconstruction, findings and the ledger; one D2 memory record
# (T1014 Rootkit, plugin groups lost) and one D4 file (T1027.002 Software Packing, feature groups lost) are added at
# report level only, because the three datasets share no samples. Every reconstructed value is labelled inferred
# and carries its interval; every step is written to a hash-chained ledger that is verified at the end. Seed-0
# models; conformal quantiles recomputed on the calibration rows exactly as in s5_main.py.
# Usage: python3 -I s5_report_example.py <src_dir> <proc_dir> <runs_dir> <out_dir>
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import data, evaluate as ev, masks, models  # noqa: E402
from evidencediff_mal.ledger import Ledger, merkle_root  # noqa: E402

proc, runs, outd = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
outd.mkdir(parents=True, exist_ok=True)
K, S, ALPHA, GAMMA = 10, 50, 0.10, 0.01
sha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
led_path = outd / "case_study_ledger.jsonl"
if led_path.exists():
    led_path.unlink()
ledger = Ledger(led_path, proc.parent / "secret" / "ledger_ed25519.pem", study="EvidenceDiff-Mal S5 case study")
report = {"title": "EvidenceDiff-Mal case-study report (inferred evidence is labelled and never replaces acquired evidence)"}
CFG = {"E1": dict(h=512, n_ctx=4), "E2": dict(h=256, n_ctx=0), "E3": dict(h=512, n_ctx=0)}


def setup(MOD):
    D = {"E1": data.load_e1, "E2": data.load_e2, "E3": data.load_e3}[MOD](proc)
    zf = lambda a, D=D: ((a - D["mu"]) / D["sd"]).astype(np.float32)
    rawf = lambda z, D=D: (z * D["sd"] + D["mu"]).astype(np.float32)
    lo_z, hi_z = zf(D["lo"][None])[0], zf(D["hi"][None])[0]
    SP = {k: v for k, v in np.load(runs / MOD / "split.npz").items()}
    P = models.EvidenceDiff(D["X"].shape[1], n_ctx=CFG[MOD]["n_ctx"], h=CFG[MOD]["h"], seed=0, lo=lo_z, hi=hi_z)
    P.load(runs / MOD / "main" / "seed0" / "models" / "P.pt")
    if MOD == "E3":
        P.set_support(zf(D["X"][SP["fit"]]), 20)
    DS = pickle.load(open(runs / MOD / "main" / "seed0" / "models" / "downstream.pkl", "rb"))
    gid = np.unique(D["groups"], return_inverse=True)[1]
    return D, zf, rawf, SP, P, DS, gid


def qhat_for(MOD, D, zf, SP, P, gid, fam, variant=None):
    """Calibration quantiles of the seed-0 setting `fam` at 50% (same mask and sampling seeds as s5_main.py)."""
    key = f"{fam}{'-' + variant if variant else ''}@0.5"
    si = int(sorted((runs / MOD / "main" / "seed0" / "results").glob(f"*_{key}.json"))[0].name.split("_")[0])
    cal = SP["cal"]
    kw = {"variant": variant} if variant else {}
    xc, oc, _, tyc = masks.make(MOD, fam, D["X"][cal], 0.5, np.random.default_rng([0, si, 1]), data.spec_of(D, cal), **kw)[:4]
    fx = dict(fixed=~D["native"][cal], x_fixed=zf(D["X"][cal])) if MOD == "E1" else {}
    nb = models.neighbours(D["inc"][cal]) if MOD == "E1" else None
    smp = P.sample(zf(xc), oc, np.full(len(cal), tyc), K=K, S=S, nb=nb, seed=si + 500, **fx)
    res = json.loads((runs / MOD / "main" / "seed0" / "results" / f"{si:02d}_{key}.json").read_text())
    return ev.conformal_fit(smp, zf(D["X"][cal]), ~oc & D["native"][cal], gid, alpha=ALPHA, gamma=GAMMA), res


# ------------------------------------------------------------------------------------------------ E1: replayed clearing
D, zf, rawf, SP, P, DS, gid = setup("E1")
r = [x for x in D["replays"] if x["status"] == "confirmed"][0]
rows = r["inc_rows"]
z = np.load(runs / "E1" / "main" / "seed0" / "results" / f"replay_{r['iid']}.npz")
smp, Zr, obs = z["samples"], z["Z"], z["obs"]
X = D["X"][rows]
nat = D["native"][rows]
ledger.append("acquire", evidence=f"E1/replay/{r['iid']}", records=int(len(rows)), label="observed", sha256=sha(np.where(obs, X, 0)))
ledger.append("mask", evidence=f"E1/replay/{r['iid']}", label="gap", mask_sha256=sha(obs), technique=r["technique"],
              lost_cells=int((~obs & nat).sum()))
qh, res13 = qhat_for("E1", D, zf, SP, P, gid, "T1685.005")
scored = ~obs & nat
cv, half = ev.conformal_apply(smp, Zr, scored, gid, qh, gamma=GAMMA)
ledger.append("reconstruct", evidence=f"E1/replay/{r['iid']}", records=int(len(rows)), label="inferred", samples_sha256=sha(smp),
              model_sha256=P.state_digest(), seed=77, mask_sha256=sha(obs), K=K, S=S)
tac = D["tactics"]
inc_score = lambda Xraw: DS["det"].proba(Xraw).mean(0)
s_obs = inc_score(np.where(obs, X, 0.0))
s_inf = np.stack([inc_score(rawf(smp[k])) for k in range(K)])
s_full = inc_score(X)
iid = D["inc"][rows[0]]
truth = D["Y_inc"][iid].astype(bool) if D["has_label"][iid] else None
med = rawf(np.median(smp, 0))
dep = []
for j, m in enumerate(DS["det"].ms):
    if not DS["det"].ok[j]:
        continue
    fnd = m.predict_proba(med)[:, 1] >= DS["thr"][j]
    if fnd.any():
        C = np.abs(m.predict(med[fnd], pred_contrib=True)[:, :-1])
        dep.append(float(((C * scored[fnd]).sum(1) / np.maximum(C.sum(1), 1e-12)).mean()))
cols = D["cols"]
sel = np.array([c[0] == "security" and c[1] == "count" for c in cols])
destroyed = ~obs[:, sel].any(1) & nat[:, sel].any(1)
ev_true = np.expm1(np.clip(X[:, sel], 0, None)).sum(1)
ev_inf = np.expm1(np.clip(rawf(smp)[..., sel], 0, None)).sum(-1)
report["E1"] = {
    "incident": r["descriptor"].split("datasets/")[-1], "technique": r["technique"], "channel": r["channel"],
    "windows": int(len(rows)), "destroyed_windows": int(destroyed.sum()),
    "gap_detection": "clearing event 1102 found in the observed Security log; Security events before it are missing",
    "observed_security_events": int(round(ev_true[~destroyed].sum())),
    "inferred_security_events_median": int(round(np.median(ev_inf[:, destroyed].sum(1)))),
    "inferred_security_events_range_over_samples": [int(round(np.min(ev_inf[:, destroyed].sum(1)))), int(round(np.max(ev_inf[:, destroyed].sum(1))))],
    "forwarded_copy_security_events_destroyed_span": int(round(ev_true[destroyed].sum())),
    "cell_conformal_coverage": cv["coverage"],
    "tactic_scores": [{"tactic": t, "observed_only": float(s_obs[j]), "inferred_median": float(np.median(s_inf[:, j])),
                       "inferred_5_95": [float(np.quantile(s_inf[:, j], 0.05)), float(np.quantile(s_inf[:, j], 0.95))],
                       "complete_forwarded": float(s_full[j]), "label": None if truth is None else bool(truth[j])}
                      for j, t in enumerate(tac)],
    "dependence_on_inferred_mean": float(np.mean(dep)) if dep else None,
    "abstention_setting_T1685.005@0.5": {k: res13.get("abstention", {}).get(k) for k in ("tau", "accepted_test", "unit_fir_accepted")},
}
ledger.append("report", evidence=f"E1/replay/{r['iid']}", label="inferred", report_sha256=hashlib.sha256(json.dumps(report["E1"], sort_keys=True).encode()).hexdigest())

# ------------------------------------------------------------------------------------------------ E2: one memory record
D, zf, rawf, SP, P, DS, gid = setup("E2")
test = SP["test"]
rng = np.random.default_rng(20261129)
xt, obs, tam, ty = masks.make("E2", "T1014", D["X"][test], 0.5, rng, data.spec_of(D, test), variant="missing")[:4]
cand = np.where((D["y"][test] == 1) & (~obs).any(1))[0]
i = int(cand[0])
row = test[[i]]
ledger.append("acquire", evidence=f"E2/record/{int(row[0])}", records=1, label="observed", sha256=sha(np.where(obs[[i]], D["X"][row], 0)))
ledger.append("mask", evidence=f"E2/record/{int(row[0])}", label="gap", mask_sha256=sha(obs[[i]]), technique="T1014 (loss)")
qh, res_e2 = qhat_for("E2", D, zf, SP, P, gid, "T1014", "missing")
smp = P.sample(zf(xt[[i]]), obs[[i]], np.full(1, ty), K=K, S=S, seed=11)
cv, half = ev.conformal_apply(smp, zf(D["X"][row]), ~obs[[i]], gid, qh, gamma=GAMMA)
ledger.append("reconstruct", evidence=f"E2/record/{int(row[0])}", records=1, label="inferred", samples_sha256=sha(smp),
              model_sha256=P.state_digest(), seed=11, mask_sha256=sha(obs[[i]]), K=K, S=S)
feats = D["features"]
mu_, s_ = ev.summary(smp)
lost = np.where(~obs[i])[0]
p_inf = np.array([DS["det"].proba(rawf(smp[k]))[0] for k in range(K)])
report["E2"] = {
    "record": int(row[0]), "class": "malicious", "family": str(D["family"][row[0]]), "technique": "T1014 Rootkit (plugin groups lost)",
    "lost_features": int(len(lost)), "lost_groups": sorted({str(D["groups"][j]) for j in lost}),
    "inferred_examples": [{"feature": str(feats[j]), "inferred_median": float(rawf(mu_)[0, j]),
                           "interval_90": [float(max(D["lo"][j], rawf(mu_ - half[0])[0, j])), float(min(D["hi"][j], rawf(mu_ + half[0])[0, j]))],
                           "acquired_before_loss": float(D["X"][row[0], j])} for j in lost[:5]],
    "detection_probability": {"observed_only": float(DS["det"].proba(np.where(obs[[i]], xt[[i]], 0.0))[0]),
                              "inferred_median": float(np.median(p_inf)), "inferred_range": [float(p_inf.min()), float(p_inf.max())],
                              "complete": float(DS["det"].proba(D["X"][row])[0])},
    "note": "D2 benign-versus-malicious detection is a capture artefact (S4); the record illustrates the report format only",
}
ledger.append("report", evidence=f"E2/record/{int(row[0])}", label="inferred", report_sha256=hashlib.sha256(json.dumps(report["E2"], sort_keys=True).encode()).hexdigest())

# ------------------------------------------------------------------------------------------------ E3: one PE file
D, zf, rawf, SP, P, DS, gid = setup("E3")
test = SP["test"]
closed = np.isin(test, SP["closed"])
xt, obs, tam, ty = masks.make("E3", "T1027.002", D["X"][test], 0.5, np.random.default_rng(20261129), data.spec_of(D, test), variant="missing")[:4]
cand = np.where(closed & (~obs).any(1))[0]
qh, res_e3 = qhat_for("E3", D, zf, SP, P, gid, "T1027.002", "missing")
cls = DS["det"].m.classes_
picked = None
for i in cand[:40]:                                    # first closed-set file whose complete evidence is attributed correctly
    if cls[DS["det"].proba(np.clip(zf(D["X"][test[[i]]]), -10, 10)).argmax(1)][0] == D["family"][test[i]]:
        picked = int(i)
        break
i = picked if picked is not None else int(cand[0])
row = test[[i]]
ledger.append("acquire", evidence=f"E3/file/{int(row[0])}", records=1, label="observed", sha256=sha(np.where(obs[[i]], D["X"][row], 0)))
ledger.append("mask", evidence=f"E3/file/{int(row[0])}", label="gap", mask_sha256=sha(obs[[i]]), technique="T1027.002 (loss)")
smp = P.sample(zf(xt[[i]]), obs[[i]], np.full(1, ty), K=K, S=S, seed=13)
cv, half = ev.conformal_apply(smp, zf(D["X"][row]), ~obs[[i]], gid, qh, gamma=GAMMA)
w = float(ev.record_width(half, ~obs[[i]])[0])
tau = res_e3.get("abstention", {}).get("tau")
ledger.append("reconstruct", evidence=f"E3/file/{int(row[0])}", records=1, label="inferred", samples_sha256=sha(smp),
              model_sha256=P.state_digest(), seed=13, mask_sha256=sha(obs[[i]]), K=K, S=S)
pk = np.stack([DS["det"].proba(np.clip(zf(rawf(smp[k])), -10, 10))[0] for k in range(K)])
top = lambda p: [[str(cls[j]), float(p[j])] for j in np.argsort(-p)[:3]]
modal = cls[pk.argmax(1)]
fam_mode = max(set(modal), key=list(modal).count)
report["E3"] = {
    "file": int(row[0]), "true_family": str(D["family"][row[0]]), "technique": "T1027.002 Software Packing (feature groups lost)",
    "lost_features": int((~obs[i]).sum()), "lost_groups": sorted({str(D["groups"][j]) for j in np.where(~obs[i])[0]}),
    "top3_observed_only": top(DS["det"].proba(np.clip(zf(np.where(obs[[i]], xt[[i]], 0.0)), -10, 10))[0]),
    "top3_inferred_mean_over_K": top(pk.mean(0)), "top3_complete": top(DS["det"].proba(np.clip(zf(D["X"][row]), -10, 10))[0]),
    "finding_stability": float((modal == fam_mode).mean()), "modal_family_over_K": str(fam_mode),
    "record_interval_width": w, "risk_controlled_threshold_tau": tau,
    "decision": ("accept: report the family as a finding that rests partly on inferred evidence" if tau is not None and np.isfinite(tau) and w <= tau
                 else "abstain: report the reconstruction as too uncertain to support a family finding"),
}
ledger.append("report", evidence=f"E3/file/{int(row[0])}", label="inferred", report_sha256=hashlib.sha256(json.dumps(report["E3"], sort_keys=True).encode()).hexdigest())
ledger.close_batch()

# ------------------------------------------------------------------------------------------------ verify and write
lines = [json.loads(x) for x in led_path.read_text().splitlines()]
entries = [x for x in lines if x["kind"] == "entry"]
roots = [x for x in lines if x["kind"] != "entry"]
chain = [bytes.fromhex(x["h"]) for x in entries]
report["ledger"] = {"entries": len(entries), "actions": [x["body"]["action"] for x in entries],
                    "merkle_root_matches": bool(roots and merkle_root(chain).hex() == roots[-1].get("root")),
                    "labels": sorted({x["body"].get("label") for x in entries})}
(outd / "case_study_report.json").write_text(json.dumps(report, indent=1, default=float))
E1, E2, E3 = report["E1"], report["E2"], report["E3"]
md = [f"# {report['title']}", "",
      "## E1 host telemetry — replayed log clearing (T1685.005)",
      f"Incident {E1['incident']}: {E1['windows']} 30-s windows; the Security log was cleared, destroying the channel in "
      f"{E1['destroyed_windows']} windows. Observed (acquired) Security events after the clearing: {E1['observed_security_events']:,}. "
      f"Inferred Security events in the destroyed span: median {E1['inferred_security_events_median']:,} "
      f"(range over K = {K} samples {E1['inferred_security_events_range_over_samples'][0]:,}–{E1['inferred_security_events_range_over_samples'][1]:,}); "
      f"the forwarded copy, available only because this is a replay, holds {E1['forwarded_copy_security_events_destroyed_span']:,}. "
      f"Cell-level conformal coverage on this incident: {E1['cell_conformal_coverage']:.2f} at nominal {1 - ALPHA:.2f}.", "",
      "| Tactic | Observed only | Inferred (median; 5–95% over K) | Complete (forwarded) | Label |", "|---|---|---|---|---|"]
for t in E1["tactic_scores"]:
    md.append(f"| {t['tactic']} | {t['observed_only']:.3f} | {t['inferred_median']:.3f} ({t['inferred_5_95'][0]:.3f}–{t['inferred_5_95'][1]:.3f}) | "
              f"{t['complete_forwarded']:.3f} | {'' if t['label'] is None else ('yes' if t['label'] else 'no')} |")
md += ["", f"Share of finding attribution on inferred cells (TreeSHAP, mean over flagged windows): "
           f"{E1['dependence_on_inferred_mean']:.2f}." if E1['dependence_on_inferred_mean'] is not None else "", "",
       "## E2 volatile memory — one record (report level only)",
       f"Record {E2['record']} ({E2['class']}, family {E2['family']}), {E2['technique']}: {E2['lost_features']} features lost in groups "
       f"{', '.join(E2['lost_groups'])}. Detection probability — observed only {E2['detection_probability']['observed_only']:.3f}; inferred median "
       f"{E2['detection_probability']['inferred_median']:.3f} (range {E2['detection_probability']['inferred_range'][0]:.3f}–"
       f"{E2['detection_probability']['inferred_range'][1]:.3f}); complete {E2['detection_probability']['complete']:.3f}. {E2['note']}.", "",
       "| Feature (inferred) | Median | 90% interval (clipped to the training range) | Acquired value (known only because the loss is simulated) |", "|---|---|---|---|"]
for x in E2["inferred_examples"]:
    md.append(f"| {x['feature']} | {x['inferred_median']:.2f} | {x['interval_90'][0]:.2f}–{x['interval_90'][1]:.2f} | {x['acquired_before_loss']:.2f} |")
md += ["", "## E3 static file — one PE file (report level only)",
       f"File {E3['file']} (true family {E3['true_family']}), {E3['technique']}: {E3['lost_features']} features lost in groups "
       f"{', '.join(E3['lost_groups'])}. Top-3 families — observed only: "
       + "; ".join(f"{a} {b:.2f}" for a, b in E3["top3_observed_only"]) + "; inferred (mean over K): "
       + "; ".join(f"{a} {b:.2f}" for a, b in E3["top3_inferred_mean_over_K"]) + "; complete: "
       + "; ".join(f"{a} {b:.2f}" for a, b in E3["top3_complete"]) + ". "
       f"Finding stability over K: {E3['finding_stability']:.1f} (modal family {E3['modal_family_over_K']}). Record interval width "
       f"{E3['record_interval_width']:.3f} against the risk-controlled threshold "
       f"{'none (abstain on all)' if E3['risk_controlled_threshold_tau'] is None or not np.isfinite(E3['risk_controlled_threshold_tau']) else format(E3['risk_controlled_threshold_tau'], '.3f')}: "
       f"{E3['decision']}.", "",
       "## Ledger", f"{report['ledger']['entries']} entries ({', '.join(report['ledger']['actions'])}); labels "
       f"{', '.join(report['ledger']['labels'])}; Merkle root of the batch verified: {report['ledger']['merkle_root_matches']}."]
(outd / "case_study_report.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
