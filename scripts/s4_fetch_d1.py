# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S4: download the D1 Windows event logs (Splunk attack_data, frozen at commit dee658ae32f1) from the
# Git LFS media host. A file is accepted only if its SHA-256 and size equal the oid and size of its LFS pointer;
# a mismatch is fetched once more, then excluded and logged as an integrity failure. Resumable: files already
# verified are skipped. Files already verified in the S2 probe are reused (hard link) instead of re-downloaded.
# Usage: python3 s4_fetch_d1.py <d1_files.csv> <d1_descriptors.csv> <dest_dir> <status.csv> [reuse_dir]
import csv
import datetime as dt
import hashlib
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

MEDIA = "https://media.githubusercontent.com/media/splunk/attack_data/master/"
CORE = {"sysmon", "security", "powershell", "system"}          # Windows channels used for E1
files_csv, desc_csv, dest, status_csv = (Path(a) for a in sys.argv[1:5])
reuse = Path(sys.argv[5]) if len(sys.argv) > 5 else None
dest.mkdir(parents=True, exist_ok=True)

desc_ok = {r["descriptor"] for r in csv.DictReader(open(desc_csv)) if r["is_template"] == "False"}
todo = {}                                                       # oid -> [path in repo, size, descriptors]
for f in csv.DictReader(open(files_csv)):
    if f["descriptor"] in desc_ok and f["channel"] in CORE and f["exists"] == "True" and f["lfs"] == "True" and f["oid"]:
        todo.setdefault(f["oid"], [f["resolved_file"], int(f["size"]), set()])[2].add(f["descriptor"])

done = {}
if status_csv.exists():                                         # resume: keep earlier verified results
    for r in csv.DictReader(open(status_csv)):
        if r["status"] == "verified":
            done[r["oid"]] = r
lock = threading.Lock()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def get(oid):
    rel, size, _ = todo[oid]
    out = dest / f"{oid}.log"
    if reuse is not None and not out.exists() and (reuse / f"{oid}.log").exists():
        os.link(reuse / f"{oid}.log", out)                     # verified in S2; verified again below
    for attempt in (1, 2):
        if not (out.exists() and out.stat().st_size == size):
            subprocess.run(["curl", "-sS", "-L", "--retry", "2", "--max-time", "900", "-o", str(out), MEDIA + rel],
                           check=False, capture_output=True)
        if out.exists() and out.stat().st_size == size and sha256(out) == oid:
            return oid, "verified", attempt
        if out.exists():
            out.unlink()                                        # never keep a file that failed its hash check
    return oid, "integrity_failure", 2


pending = sorted((o for o in todo if o not in done), key=lambda o: todo[o][1])
print(f"{len(todo)} files ({sum(v[1] for v in todo.values()) / 1e9:.2f} GB); {len(done)} already verified; {len(pending)} to fetch", flush=True)
new_rows = []
with ThreadPoolExecutor(max_workers=6) as pool:
    futs = [pool.submit(get, o) for o in pending]
    for i, fut in enumerate(as_completed(futs), 1):
        oid, status, attempts = fut.result()
        rel, size, descs = todo[oid]
        row = {"oid": oid, "path_in_repo": rel, "size": size, "status": status, "attempts": attempts,
               "n_descriptors": len(descs), "access_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        with lock:
            new_rows.append(row)
            if i % 50 == 0 or i == len(pending):
                got = sum(todo[r["oid"]][1] for r in new_rows if r["status"] == "verified")
                print(f"{i}/{len(pending)} done, {got / 1e9:.2f} GB verified this run", flush=True)
rows = list(done.values()) + new_rows
with open(status_csv, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["oid", "path_in_repo", "size", "status", "attempts", "n_descriptors", "access_utc"])
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: r["path_in_repo"]))
fails = [r for r in rows if r["status"] != "verified"]
print(f"verified {len(rows) - len(fails)}/{len(todo)}; integrity failures {len(fails)}", flush=True)
