# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S4: D3 (OTRF Security-Datasets) cross-source set. Host archives are read member by member in memory (never
# extracted, never executed); events are aggregated into the same 30-s windows with the same pseudonymisation key,
# mapped onto the D1 training vocabulary, labelled with ATT&CK v20.1 techniques and tactics from the dataset metadata
# and audited for replayable log-destroying actions. D3 is never used for training.
# Usage: python3 -I s4_d3_extract.py <src_dir> <d3_root> <crosswalk.json> <key_file> <e1_meta.json> <out_dir>
import io
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import replay  # noqa: E402
from evidencediff_mal.e1 import aggregate, iter_lines, to_matrix  # noqa: E402
from evidencediff_mal.ledger import Pseudonymiser, sha256_file  # noqa: E402

root, cw_path, key_file, meta_path, out = (Path(a) for a in sys.argv[2:7])
cw = json.load(open(cw_path))["map"]
vocab = {k: v for k, v in json.load(open(meta_path))["vocab"].items()}
ps = Pseudonymiser(key_file)
TACTICS = {v["current_id"]: [t.split()[0] for t in v.get("current_tactics", [])] for v in cw.values()
           if v.get("current_status") == "active" and v.get("current_id")}


def v20(t):
    m = cw.get(t)
    return m["current_id"] if m and m.get("current_status") == "active" else ""


records, X, owner = [], [], []
metas = sorted((root / "datasets/atomic/_metadata").glob("SDWIN-*.yaml"))
for mp in metas:
    md = yaml.safe_load(open(mp, encoding="utf-8", errors="replace"))
    links = [f.get("link", "") for f in md.get("files", []) or [] if str(f.get("type", "")).lower() == "host"]
    zips = [root / re.sub(r"^.*/master/", "", l) for l in links]
    zips = [z for z in zips if z.suffix == ".zip" and z.exists()]
    if not zips:
        continue
    legacy = []
    for a in md.get("attack_mappings", []) or []:
        t = str(a.get("technique", "")).strip()
        st = a.get("sub-technique")
        legacy.append(f"{t}.{str(st).zfill(3)}" if st not in (None, "", "None") else t)
    techs = sorted({v20(t) for t in legacy if t and v20(t)})
    for z in zips:
        events = []
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                if info.is_dir() or info.filename.startswith("__MACOSX") or not info.filename.lower().endswith((".json", ".txt", ".log")):
                    continue
                with zf.open(info) as fh:
                    events += list(iter_lines(io.TextIOWrapper(fh, encoding="utf-8", errors="replace")))
        times, proofs, boots, clears = replay.scan(events)
        plans, reasons = replay.plans(times, proofs, boots, clears)
        rec = aggregate(((t, ch, e, f) for t, ch, e, f, _ in events), ps)
        n_ev, n_win = int(rec["n_events"].sum()), len(rec["win"])
        r = {"id": md.get("id"), "title": md.get("title"), "zip": str(z.relative_to(root)), "sha256": sha256_file(z),
             "creation_date": str(md.get("creation_date", "")), "legacy_ids": legacy, "techniques": techs,
             "tactics": sorted({ta for t in techs for ta in TACTICS.get(t, [])}), "n_events": n_ev, "n_windows": n_win,
             "events_by_channel": rec["n_events"].tolist(), "keep": n_ev >= 10 and n_win >= 3,
             "replay_plans": [], "replay_reasons": reasons}
        if r["keep"]:
            Xi, cols = to_matrix(rec, vocab)
            for p in plans:
                w = rec["win"]
                rows = np.where(w <= p["cut_window"])[0] if p["side"] == "before" else np.where(w >= p["cut_window"])[0]
                r["replay_plans"].append({**p, "rows": rows.tolist()})
            X.append(Xi)
            owner += [len(records)] * len(Xi)
        records.append(r)
keep = [r for r in records if r["keep"]]
np.savez_compressed(out / "d3_dataset.npz", X=np.concatenate(X).astype(np.float32), inc=np.array(owner, dtype=np.int32))
(out / "d3_meta.json").write_text(json.dumps({"records": records, "n_metadata": len(metas)}, indent=1, default=str))
print(f"D3: metadata files {len(metas)}; host archives parsed {len(records)}; kept {len(keep)} "
      f"(windows {sum(r['n_windows'] for r in keep)}, events {sum(r['n_events'] for r in keep):,})")
print("techniques:", len({t for r in keep for t in r["techniques"]}), "| tactics:", Counter(t for r in keep for t in r["tactics"]).most_common())
rp = [(r["zip"].split("/")[-1], p["technique"], p["channel"], p["side"], p["events_destroyed"]) for r in keep for p in r["replay_plans"]]
print("replay plans:", len(rp), "on", len({x[0] for x in rp}), "archives:", rp)
print("proofs without a replay:", sum(1 for r in records if r["replay_reasons"] and not r["replay_plans"]))
