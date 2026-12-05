# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S4: assemble the E1 dataset from the per-incident windows: minimum-size rule (>= 10 events and >= 3
# non-empty windows), temporal split by descriptor year (train 2020-2024, test 2025-2026), vocabulary fitted on
# the training period only, ATT&CK v20.1 labels through the S0 crosswalk, and the replay plan for incidents whose
# logs prove the anti-forensic action (clearing, logging switched off, file deletion).
# Usage: python3 -I s4_e1_assemble.py <src_dir> <e1_inc_dir> <index.csv> <d1_descriptors.csv> <crosswalk.json> <out_dir>
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from evidencediff_mal.e1 import CHANNELS, build_vocab, feature_layout, to_matrix  # noqa: E402

inc_dir, idx_csv, desc_csv, cw_json, out = (Path(a) for a in sys.argv[2:7])
cw = json.load(open(cw_json))["map"]
desc = {r["descriptor"]: r for r in csv.DictReader(open(desc_csv))}
index = {r["iid"]: r["descriptor"] for r in csv.DictReader(open(idx_csv))}


def v20(legacy):
    """ATT&CK v20.1 ID for a legacy D1 label (revoked IDs follow the STIX revoked-by chain built at S0)."""
    if not legacy:
        return ""
    m = cw.get(legacy)
    if m is None or m.get("current_status") != "active" or not m.get("current_id"):
        UNMAPPED[legacy] += 1                                           # not an ATT&CK ID, or deprecated without
        return ""                                                       # a replacement: no v20.1 label
    return m["current_id"]


UNMAPPED = Counter()


TACTICS = {v["current_id"]: [t.split()[0] for t in v.get("current_tactics", [])] for v in cw.values()
           if v.get("current_status") == "active" and v.get("current_id")}
collected = {}
for f in csv.DictReader(open(Path(sys.argv[4]).parent / "d1_files.csv")):          # channels acquired per incident
    if f["oid"] and f["exists"] == "True" and f["channel"] in CHANNELS:
        collected.setdefault(f["descriptor"], set()).add(f["channel"])
inc = []
for iid, d in sorted(index.items()):
    r = desc[d]
    z = dict(np.load(inc_dir / f"{iid}.npz"))
    n_ev, n_win = int(z["n_events"].sum()), len(z["win"])
    keep = r["year"] != "" and n_ev >= 10 and n_win >= 3
    split = ("train" if int(r["year"]) <= 2024 else "test") if r["year"] else "undated"
    inc.append({"iid": iid, "descriptor": d, "year": int(r["year"]) if r["year"] else -1, "split": split, "keep": keep,
                "n_events": n_ev, "n_windows": n_win, "primary": v20(r["primary_legacy_id"]),
                "techniques": sorted(set(t for t in r["techniques_v20_1"].replace(";", " ").split() if t)),
                "family": r["malware_family"] or "", "z": z})
    i_ = inc[-1]
    i_["channels_collected"] = sorted(collected.get(d, set()) | {c for c, n in zip(CHANNELS, z["n_events"]) if n > 0})
    i_["tactics"] = sorted({ta for t in set(i_["techniques"]) | {i_["primary"]} if t for ta in TACTICS.get(t, [])})
plans_by_iid = {}
for p in json.load(open(out / "replay_plans.json")):                    # from s4_replay_audit.py (event-level proof)
    plans_by_iid.setdefault(p["iid"], []).append(p)


def plans_of(i):
    """Replay plans of incident i with the cut mapped to its window rows: 'before' masks the channel in every
    window up to and including the cut window (clearing); 'after' from the cut window on (logging switched off)."""
    out_ = []
    for p in plans_by_iid.get(i["iid"], []):
        w = i["z"]["win"]
        rows = np.where(w <= p["cut_window"])[0] if p["side"] == "before" else np.where(w >= p["cut_window"])[0]
        out_.append({k: p[k] for k in ("technique", "channel", "side", "cut_window", "events_destroyed", "proof", "status", "cells")} |
                    {"rows": rows.tolist()})
    return out_


for i in inc:
    i["plans"] = plans_of(i)
    i["replay_excluded"] = bool(i["plans"]) and not i["keep"]          # too small to condition on: audit only
    i["plans"] = i["plans"] if i["keep"] else []
    i["is_replay"] = bool(i["plans"])
kept = [i for i in inc if i["keep"]]
vocab = build_vocab((i["z"]["sp_c"], i["z"]["sp_e"], i["z"]["sp_n"]) for i in kept if i["split"] == "train" and not i["plans"])  # replay incidents: evaluation only
cols = feature_layout(vocab)

X, inc_of_win, win_start = [], [], []
for k, i in enumerate(kept):
    Xi, _ = to_matrix(i["z"], vocab)
    X.append(Xi)
    inc_of_win += [k] * len(Xi)
    win_start += i["z"]["win"].tolist()
X = np.concatenate(X).astype(np.float32)
# native observation: a channel that was not acquired for an incident is missing (unknown), not zero
col_ch = np.array([c[0] for c in cols])
native = np.zeros(X.shape, dtype=bool)
for k, i in enumerate(kept):
    rows = np.array(inc_of_win) == k
    native[np.ix_(rows, np.isin(col_ch, i["channels_collected"]))] = True

replays = [{"incident": k, "iid": i["iid"], "descriptor": i["descriptor"], "split": i["split"], **p}
           for k, i in enumerate(kept) for p in i["plans"]]
prim = Counter(i["primary"] for i in kept if i["split"] == "train")
meta = {"vocab": vocab, "cols": [list(c) for c in cols], "d": len(cols),
        "incidents": [{k: v for k, v in i.items() if k not in ("z", "plans")} for i in kept],
        "excluded": {"min_size_or_undated": sum(not i["keep"] for i in inc), "total": len(inc),
                     "replays_below_size_rule": [i["descriptor"] for i in inc if i["replay_excluded"]]},
        "replays": replays, "train_primary_top": prim.most_common(40), "unmapped_labels": dict(UNMAPPED)}
np.savez_compressed(out / "e1_dataset.npz", X=X, native_obs=native, inc=np.array(inc_of_win, dtype=np.int32), win=np.array(win_start, dtype=np.int64))
(out / "e1_meta.json").write_text(json.dumps(meta, indent=1))
tr = [i for i in kept if i["split"] == "train"]
te = [i for i in kept if i["split"] == "test"]
print(f"incidents kept {len(kept)}/{len(inc)} (train {len(tr)}, test {len(te)}); windows {len(X)} "
      f"(train {sum(i['n_windows'] for i in tr)}, test {sum(i['n_windows'] for i in te)}); d1 = {len(cols)}")
print("vocab sizes:", {c: len(v) for c, v in vocab.items()}, "| primary techniques in train:", len(prim),
      "| families:", len({i['family'] for i in kept if i['family']}))
print("replay plans:", len(replays), "on", len({r['iid'] for r in replays}), "incidents:", Counter(r["technique"] + "/" + r["channel"] for r in replays))
