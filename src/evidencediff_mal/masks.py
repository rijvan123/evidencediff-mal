# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Mask and tamper generators (equations (4)-(5)).

Every generator returns (x_tilde, obs, tam):
  x_tilde  degraded evidence: NaN where a cell is missing, an altered value where it was tampered;
  obs      True where the cell is observed and untouched (the working mask m after oracle tamper detection);
  tam      True where the value was altered (tampered cells are also not in obs).
Masks act only on natively observed cells (spec['native']); a channel that was never acquired stays unknown and is
never scored. Every family is applied to records independently of their label (matched rates for benign and
malicious records), so the mask alone cannot reveal the label (prediction P6).
Families: random and structured missingness (MCAR, MAR, MNAR) and ATT&CK v20.1 technique operators:
  E1  T1685.005 clearing, T1685.001 logging switched off, T1685 Sysmon switched off, T1690 script-block history
      switched off, T1070.004 file deletion (simulated), T1070.006 timestomping (simulated), T1564.004 alternate
      data streams hidden (simulated);
  E2  T1014 rootkit, T1055 process injection, T1055.012 process hollowing (tamper towards benign donors, or drop);
  E3  T1027.002 software packing, T1027 obfuscation (strings, header) (tamper with packer-like donors, or drop)."""
import numpy as np
from scipy.special import expit

E1_TECHNIQUES = ["T1685.005", "T1685.001", "T1685", "T1690", "T1070.004", "T1070.006", "T1564.004"]
E2_TECHNIQUES = ["T1014", "T1055", "T1055.012"]
E3_TECHNIQUES = ["T1027.002", "T1027", "T1027-header"]
GENERIC = ["mcar_cell", "mcar_group", "mar_group", "mnar_cell", "mnar_group"]
TYPE_ID = {f: i for i, f in enumerate(["none"] + GENERIC + E1_TECHNIQUES + E2_TECHNIQUES + E3_TECHNIQUES + ["mcar_window"])}
E2_GROUPS = {"T1014": ["psxview", "modules", "callbacks"], "T1055": ["malfind"], "T1055.012": ["malfind", "ldrmodules", "dlllist"]}
E3_GROUPS = {"T1027.002": ["imports", "strings", "section"], "T1027": ["strings"], "T1027-header": ["header"]}


def _sigmoid_at_rate(score, rate, a=2.0):
    """Probabilities sigmoid(a*score + b) with b found by bisection so that their mean equals `rate`."""
    lo, hi = -40.0, 40.0
    for _ in range(80):
        b = 0.5 * (lo + hi)
        p = expit(a * score + b)
        lo, hi = (b, hi) if p.mean() < rate else (lo, b)
    return p


def _finish(X, obs, tam, native):
    obs = obs & native & ~tam
    xt = X.copy()
    xt[~obs & ~tam] = np.nan
    return xt, obs, tam


def generic(X, family, rate, rng, spec):
    """MCAR, MAR and MNAR at cell or group level; spec: groups (d,), native (n x d), mu and sd (training)."""
    n, d = X.shape
    native, groups = spec["native"], spec["groups"]
    G = np.unique(groups)
    obs = np.ones((n, d), dtype=bool)
    if family == "mcar_cell":
        obs = rng.random((n, d)) >= rate
    elif family == "mcar_group":
        for g in G:
            obs[np.ix_(rng.random(n) < rate, groups == g)] = False
    # E1 groups are (channel, event type) units, so structured loss also acts inside single-channel incidents
    elif family == "mar_group":
        # collector loss driven by observed volume: the group with the largest observed mass in a row stays
        # observed and drives the loss probability of every other group of that row
        mass = np.stack([np.where(native[:, groups == g], np.abs(X[:, groups == g]), 0).sum(1) for g in G], 1)
        driver = mass.argmax(1)
        v = np.log1p(mass.max(1))
        z = (v - v.mean()) / (v.std() + 1e-9)
        n_nat = np.stack([native[:, groups == g].any(1) for g in G], 1)          # acquired groups per row
        share = np.clip(rate * n_nat.sum(1) / np.maximum(1, n_nat.sum(1) - 1), 0, 1)
        p = _sigmoid_at_rate(z, float(np.mean(share)))
        for k, g in enumerate(G):
            hit = (rng.random(n) < p) & (driver != k) & n_nat[:, k]
            obs[np.ix_(hit, groups == g)] = False
    elif family == "mnar_cell":                       # a cell's own (hidden) value drives its loss
        z = (X - spec["mu"]) / spec["sd"]
        p = _sigmoid_at_rate(z[native], rate)              # calibrated on acquired cells only
        o = np.ones(native.sum(), dtype=bool)
        o[rng.random(len(p)) < p] = False
        obs[native] = o
    elif family == "mnar_group":                      # a group's own mean (hidden) value drives its loss
        z = (X - spec["mu"]) / spec["sd"]
        for g in G:
            cg = groups == g
            valid = native[:, cg].any(1)
            if not valid.any():
                continue
            s = np.nanmean(np.where(native[np.ix_(valid, cg)], z[np.ix_(valid, cg)], np.nan), 1)
            rows = np.where(valid)[0][rng.random(valid.sum()) < _sigmoid_at_rate(s, rate)]
            obs[np.ix_(rows, cg)] = False
    elif family == "mcar_window":                      # whole windows lost (E1); neighbours stay as context
        obs[rng.random(n) < rate] = False
    else:
        raise ValueError(family)
    return _finish(X, obs, np.zeros_like(obs), native)


def e1_technique(X, tech, rate, rng, spec, keep_marker=True):
    """ATT&CK v20.1 operators on E1 windows. spec: inc (n,), cols [(channel, kind, key)], native (n x d)."""
    n, d = X.shape
    inc, cols, native = spec["inc"], spec["cols"], spec["native"]
    ch = np.array([c[0] for c in cols])
    key = np.array([str(c[2]) for c in cols])
    obs, tam, xt0 = np.ones((n, d), dtype=bool), np.zeros((n, d), dtype=bool), X.copy()
    col = lambda c, k: np.where((ch == c) & (key == str(k)))[0]
    for i in np.unique(inc):
        rows = np.where(inc == i)[0]
        m = len(rows)
        have = [c for c in ("sysmon", "security", "powershell", "system") if native[rows][:, ch == c].any()]
        if not have:
            continue
        k = max(1, int(np.ceil(rate * m)))                                   # windows hit by the action
        if tech == "T1685.005":                                              # clearing: everything before the clear
            c = rng.choice(have)
            hit = rows[:k]
            obs[np.ix_(hit, np.where(ch == c)[0])] = False
            if keep_marker and len(col("security", 1102)) and len(col("system", 104)):
                mk = col("security", 1102) if c == "security" else col("system", 104)
                if native[hit[-1], mk].all():                                # the clearing event survives (1102/104)
                    xt0[hit[-1], mk] = np.log1p(np.expm1(X[hit[-1], mk]) + 1)
                    obs[hit[-1], mk] = True
                    tam[hit[-1], mk] = False
        elif tech in ("T1685.001", "T1685", "T1690"):                        # switched off from a time onwards
            hit = rows[m - k:]
            if tech == "T1685.001":
                c = rng.choice(have)
                sel = np.where(ch == c)[0]
            elif tech == "T1685":
                if "sysmon" not in have:
                    continue
                sel = np.where(ch == "sysmon")[0]
            else:                                                            # PowerShell script-block events
                if "powershell" not in have:
                    continue
                sel = np.concatenate([col("powershell", 4103), col("powershell", 4104),
                                      np.where((ch == "powershell") & (key == "script_len_mean"))[0],
                                      np.where((ch == "powershell") & (key == "script_len_max"))[0]])
            obs[np.ix_(hit, sel)] = False
        elif tech in ("T1070.004", "T1564.004"):                             # simulated: artefacts hidden
            if "sysmon" not in have:
                continue
            sel = np.concatenate([col("sysmon", 11), np.where((ch == "sysmon") & (key == "exec_files"))[0]]) \
                if tech == "T1070.004" else col("sysmon", 15)
            hit = rows[rng.random(m) < rate]
            obs[np.ix_(hit, sel)] = False
        elif tech == "T1070.006":                                            # simulated timestomping
            if "sysmon" not in have:
                continue
            sel = np.concatenate([col("sysmon", 11), col("sysmon", 2)])
            src = rows[(rng.random(m) < rate) & (np.expm1(X[rows][:, sel]).sum(1) > 0)]
            for r in src:
                pos = int(np.where(rows == r)[0][0])
                cand = [q for q in range(max(0, pos - 3), min(m, pos + 4)) if q != pos]
                if not cand:
                    continue
                dst = rows[rng.choice(cand)]
                moved = np.expm1(xt0[r, sel])
                xt0[dst, sel] = np.log1p(np.expm1(xt0[dst, sel]) + moved)
                xt0[r, sel] = 0.0
                tam[np.ix_([r, dst], sel)] = True
        else:
            raise ValueError(tech)
    xt, obs, tam = _finish(xt0, obs, tam, native)
    return xt, obs, tam


def row_technique(X, tech, rate, rng, spec, variant="tamper"):
    """E2 and E3 operators: a `rate` share of records (benign and malicious alike) has the technique's feature
    groups replaced by donor values (tamper) or dropped (missing). spec: groups (d,), donors (k x d)."""
    n, d = X.shape
    groups = spec["groups"]
    gl = E2_GROUPS.get(tech) or E3_GROUPS.get(tech)
    sel = np.where(np.isin(groups, gl))[0]
    hit = np.where(rng.random(n) < rate)[0]
    obs, tam, xt0 = np.ones((n, d), dtype=bool), np.zeros((n, d), dtype=bool), X.copy()
    if variant == "tamper":
        # the flag covers every cell the operator touched, whether or not the donor value happens to differ:
        # an investigator cannot tell which values changed, and a value-dependent flag would reveal the label
        donors = spec["donors"][rng.integers(0, len(spec["donors"]), len(hit))]
        xt0[np.ix_(hit, sel)] = donors[:, sel]
        tam[np.ix_(hit, sel)] = True
    else:
        obs[np.ix_(hit, sel)] = False
    return _finish(xt0, obs, tam, spec["native"])


def make(modality, family, X, rate, rng, spec, **kw):
    """Dispatch a mask family for one modality; returns (x_tilde, obs, tam, type_id)."""
    if family in GENERIC or family == "mcar_window":
        xt, obs, tam = generic(X, family, rate, rng, spec)
    elif modality == "E1":
        xt, obs, tam = e1_technique(X, family, rate, rng, spec, **kw)
    else:
        xt, obs, tam = row_technique(X, family, rate, rng, spec, **kw)
    return xt, obs, tam, TYPE_ID[family]
