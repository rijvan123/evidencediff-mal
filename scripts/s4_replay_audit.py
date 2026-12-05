# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S4: replay audit. A D1 incident is replayable only if its forwarded logs contain event-level proof of a
# log-destroying action (a clearing or logging-disable command, or the clearing/configuration event itself) AND
# events of the affected channel on the destroyed side of that time (before a clearing; after a disable).
# Only then can the evidence that a host without log forwarding would have lost be removed and scored.
# Usage: python3 -I s4_replay_audit.py <src_dir> <prefilter_files.txt> <d1_files.csv> <d1_descriptors.csv>
#                                       <e1_incident_index.csv> <d1_logs> <out_csv> <out_json>
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from evidencediff_mal.e1 import CHANNELS, iter_raw  # noqa: E402
from evidencediff_mal import replay  # noqa: E402

pref, files_csv, desc_csv, idx_csv, logs, out_csv, out_json = sys.argv[2:9]
oids = {Path(p).stem for p in open(pref).read().split()}
files = list(csv.DictReader(open(files_csv)))
desc = {r["descriptor"]: r for r in csv.DictReader(open(desc_csv))}
iid_of = {r["descriptor"]: r["iid"] for r in csv.DictReader(open(idx_csv))}
by_desc = defaultdict(list)
for r in files:
    if r["oid"] and (Path(logs) / f"{r['oid']}.log").exists():
        by_desc[r["descriptor"]].append(r)
cands = sorted({r["descriptor"] for r in files if r["oid"] in oids} | {d for d, r in desc.items() if r["evidence_destroying"] == "True"})

rows, plans = [], []
for d in cands:
    r = desc[d]
    evs = (ev for f in by_desc.get(d, []) for ev in iter_raw(Path(logs) / f"{f['oid']}.log", f["channel"] if f["channel"] in CHANNELS else None))
    times, proofs, boots, clears = replay.scan(evs)
    ps, reasons = replay.plans(times, proofs, boots, clears)
    for p in ps:
        plans.append({"descriptor": d, "iid": iid_of.get(d, ""), **p})
    rows.append({"descriptor": d, "iid": iid_of.get(d, ""), "year": r["year"], "evidence_destroying_label": r["evidence_destroying"],
                 "techniques_v20_1": r["techniques_v20_1"], "proofs_found": len(reasons), "replay_plans": len(ps),
                 "detail": " | ".join(reasons) if reasons else "no event-level proof of a log-destroying action"})
with open(out_csv, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
json.dump(plans, open(out_json, "w"), indent=1)
lab = [x for x in rows if x["evidence_destroying_label"] == "True"]
print(f"candidates {len(rows)} (labelled evidence-destroying {len(lab)}); with proof {sum(x['proofs_found'] > 0 for x in rows)}; "
      f"replayable incidents {len({p['descriptor'] for p in plans})} with {len(plans)} plans "
      f"(labelled {len({p['descriptor'] for p in plans if desc[p['descriptor']]['evidence_destroying'] == 'True'})})")
from collections import Counter  # noqa: E402
print("plans by technique/channel:", Counter(p["technique"] + "/" + p["channel"] for p in plans))
print("replayable by year:", Counter(desc[p["descriptor"]]["year"] for p in {p["descriptor"]: p for p in plans}.values()))
