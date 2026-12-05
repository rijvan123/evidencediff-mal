# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S4: stream-parse every D1 incident (all of its Windows logs) into 30-s windows with pseudonymised
# identifiers; one compressed file per incident. Resumable and time-budgeted (two worker processes).
# Usage: python3 -I s4_e1_extract.py <src_dir> <d1_descriptors.csv> <d1_files.csv> <d1_logs> <out_dir> <key_file> <budget_s>
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from evidencediff_mal.e1 import aggregate, iter_events  # noqa: E402
from evidencediff_mal.ledger import Pseudonymiser  # noqa: E402

desc_csv, files_csv, logs, out, key_file = (Path(a) for a in sys.argv[2:7])
budget = float(sys.argv[7])
out.mkdir(parents=True, exist_ok=True)
CORE = {"sysmon", "security", "powershell", "system"}

desc = {r["descriptor"]: r for r in csv.DictReader(open(desc_csv)) if r["is_template"] == "False"}
files = {}
for f in csv.DictReader(open(files_csv)):
    if f["descriptor"] in desc and f["channel"] in CORE and f["exists"] == "True" and f["lfs"] == "True" and f["oid"]:
        files.setdefault(f["descriptor"], []).append((f["oid"], f["channel"], int(f["size"])))
import hashlib                                                      # descriptor ids are not unique in D1: key by path
iid_of = {d: hashlib.sha1(d.encode()).hexdigest()[:16] for d in files}
jobs = sorted(((d, iid_of[d], v) for d, v in files.items()), key=lambda j: sum(s for _, _, s in j[2]))
with open(out.parent / "e1_incident_index.csv", "w") as fh:          # descriptor path -> incident key
    fh.write("descriptor,iid\n" + "".join(f"{d},{i}\n" for d, i in sorted(iid_of.items())))
_ps = None


def work(job):
    global _ps
    if _ps is None:
        _ps = Pseudonymiser(key_file)
    descriptor, iid, fl = job
    dest = out / f"{iid}.npz"
    if dest.exists():
        return iid, "cached"
    t0 = time.perf_counter()
    events = (ev for oid, ch, _ in fl for ev in iter_events(logs / f"{oid}.log", ch))
    rec = aggregate(events, _ps)
    tmp = out / f"{iid}.tmp.npz"
    import numpy as np
    np.savez_compressed(tmp, **rec)
    os.replace(tmp, dest)                                           # atomic: a file exists only when complete
    return iid, f"{time.perf_counter() - t0:.1f}s, {len(rec['win'])} windows, {int(rec['n_events'].sum())} events"


if __name__ == "__main__":
    Pseudonymiser(key_file)                                         # create the key once, before the workers start
    t_start, done, cached = time.time(), 0, 0
    with Pool(2) as pool:
        for iid, msg in pool.imap_unordered(work, jobs):
            done += 1
            cached += msg == "cached"
            if time.time() - t_start > budget:
                print(f"budget reached after {done} incidents; stopping (resumable)", flush=True)
                pool.terminate()
                break
    n_out = len(list(out.glob("*.npz"))) - len(list(out.glob("*.tmp.npz")))
    print(f"{n_out}/{len(jobs)} incidents extracted ({cached} cached this run); {time.time() - t_start:.0f} s", flush=True)
