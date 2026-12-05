# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Loaders for the three evidence modalities, with the splits, feature groups, training-only scaling and the
donor pools used by the tamper operators. Every statistic is fitted on the training period only."""
import json
from pathlib import Path

import numpy as np

E1_TACTICS_MIN_TRAIN = 10          # E1 downstream task: tactics with at least 10 training incidents
E3_FAMILY_MIN_TRAIN = 5            # E3 closed-set families: at least 5 training files; the rest are open set


def slog(X):
    """Signed log1p, a parameter-free variance-stabilising transform for heavy-tailed memory and file features
    (E1 counts are already log1p-scaled); it is fitted on nothing, so it cannot leak."""
    return (np.sign(X) * np.log1p(np.abs(X))).astype(np.float32)


SD_FLOOR = 0.05                    # floor on the training s.d. (log units): features that are (nearly) constant in
#                                    the training period would otherwise turn small later shifts into huge z-scores


def _scaling(X, native, train_rows):
    """Training-only mean, s.d. (floored at SD_FLOOR), min and max per feature (acquired cells only)."""
    Xt = np.where(native[train_rows], X[train_rows], np.nan).astype(np.float64)
    mu = np.nan_to_num(np.nanmean(Xt, 0))
    sd = np.maximum(np.nan_to_num(np.nanstd(Xt, 0)), SD_FLOOR)
    lo = np.nan_to_num(np.nanmin(Xt, 0), nan=0.0)
    hi = np.nan_to_num(np.nanmax(Xt, 0), nan=0.0)
    return mu.astype(np.float32), sd.astype(np.float32), lo.astype(np.float32), hi.astype(np.float32)


def load_e1(proc):
    proc = Path(proc)
    z = np.load(proc / "e1_dataset.npz")
    meta = json.loads((proc / "e1_meta.json").read_text())
    X, native, inc = z["X"], z["native_obs"], z["inc"]
    incs = meta["incidents"]
    cols = [tuple(c) for c in meta["cols"]]
    split = np.array([incs[k]["split"] for k in inc])
    replay_inc = np.array([incs[k]["is_replay"] for k in inc])
    train = (split == "train") & ~replay_inc                       # replay incidents: evaluation only
    test = (split == "test") & ~replay_inc
    groups = np.array([f"{c[0]}:{c[2]}" if c[1] == "count" else f"{c[0]}:stats" for c in cols])
    channel = np.array([c[0] for c in cols])
    tac_count = {}
    for i in incs:
        if i["split"] == "train" and not i["is_replay"]:
            for t in i["tactics"]:
                tac_count[t] = tac_count.get(t, 0) + 1
    tactics = sorted(t for t, n in tac_count.items() if n >= E1_TACTICS_MIN_TRAIN)
    Y_inc = np.array([[t in i["tactics"] for t in tactics] for i in incs], dtype=np.int8)
    has_lab = np.array([bool(i["tactics"]) for i in incs])
    replays = []
    for r in meta["replays"]:
        rows = np.where(inc == r["incident"])[0]
        replays.append({**r, "rows_global": rows[np.array(r["rows"], dtype=int)], "inc_rows": rows})
    mu, sd, lo, hi = _scaling(X, native, train)
    return {"name": "E1", "X": X, "native": native, "inc": inc, "train": train, "test": test, "split": split,
            "groups": groups, "channel": channel, "cols": cols, "tactics": tactics, "Y_inc": Y_inc,
            "has_label": has_lab, "incidents": incs, "replays": replays, "year": np.array([incs[k]["year"] for k in inc]),
            "mu": mu, "sd": sd, "lo": lo, "hi": hi, "win": z["win"]}


def load_e2(proc):
    z = np.load(Path(proc) / "e2_dataset.npz")
    meta = json.loads((Path(proc) / "e23_meta.json").read_text())["E2"]
    X = slog(z["X"])
    native = np.ones(X.shape, dtype=bool)
    train, test = z["split"] == "train", z["split"] == "test"
    mu, sd, lo, hi = _scaling(X, native, train)
    donors = X[train & ~z["is_mal"]]                              # benign training records (T1014, T1055)
    return {"name": "E2", "X": X, "native": native, "train": train, "test": test, "groups": np.array(meta["groups"]),
            "y": z["is_mal"].astype(np.int8), "category": z["category"], "family": z["family"], "sample": z["sample"],
            "year": z["year"], "mu": mu, "sd": sd, "lo": lo, "hi": hi, "donors": donors, "features": meta["features"]}


def load_e3(proc):
    z = np.load(Path(proc) / "e3_dataset.npz")
    X = slog(z["X"])
    native = np.ones(X.shape, dtype=bool)
    train, test = z["split"] == "train", z["split"] == "test"
    groups = np.array(["histogram"] * 256 + ["byteentropy"] * 256 + ["strings"] * 104 + ["general"] * 10 +
                      ["header"] * 62 + ["section"] * 255 + ["imports"] * 1280 + ["exports"] * 128 +
                      ["datadirectories"] * 30)
    mu, sd, lo, hi = _scaling(X, native, train)
    # packer-like donors: training files in the top decile of high-entropy byte mass (byte-entropy histogram:
    # 16 entropy bins x 16 byte bins; the top four entropy bins are taken as high entropy)
    be = z["X"][:, groups == "byteentropy"].reshape(len(X), 16, 16)
    high = be[:, 12:, :].sum((1, 2)) / np.maximum(be.sum((1, 2)), 1e-9)
    thr = np.quantile(high[train], 0.9)
    donors = X[train & (high >= thr)]
    fam = z["family"]
    counts = {f: int(((fam == f) & train).sum()) for f in np.unique(fam[train])}
    closed = np.array([counts.get(f, 0) >= E3_FAMILY_MIN_TRAIN for f in fam])
    return {"name": "E3", "X": X, "native": native, "train": train, "test": test, "groups": groups, "family": fam,
            "closed": closed, "open_set": z["open_set"], "report_date": z["report_date"], "mu": mu, "sd": sd,
            "lo": lo, "hi": hi, "donors": donors, "high_entropy_share": high}


def spec_of(D, rows=None):
    """Arguments for the mask generators on a subset of rows."""
    rows = np.arange(len(D["X"])) if rows is None else rows
    s = {"native": D["native"][rows], "groups": D["groups"], "mu": D["mu"], "sd": D["sd"]}
    if D["name"] == "E1":
        s.update({"inc": D["inc"][rows], "cols": D["cols"]})
    else:
        s["donors"] = D["donors"]
    return s
