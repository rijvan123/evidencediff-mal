# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S4: Data Provenance Log and the 'acquire' entries of the evidence ledger. Every input file is hashed
# (SHA-256) and logged with its source URL, commit, licence, size and access date; D1 log files must also match the
# SHA-256 and size in their Git LFS pointer. The ledger is hash-chained and its Merkle roots are signed (Ed25519,
# local key; no external time-stamping service).
# Usage: python3 -I s4_provenance.py <src_dir> <s0_dir> <raw_dir> <out_csv> <ledger.jsonl> <ledger_key.pem> <d3_meta.json>
import csv
import datetime as dt
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from evidencediff_mal.ledger import Ledger, sha256_file  # noqa: E402

s0, raw, out_csv, led_path, key, d3_meta = (Path(a) for a in sys.argv[2:8])
heads = {r["repo"]: r["head_commit"] for r in csv.DictReader(open(s0 / "out/git_heads.txt"), delimiter="\t")}
rows = []


BASE = raw.parent.parent                                                  # stage folder (s4); paths are logged relative


def add(ds, src_path, local, url, commit, licence, access, check=""):
    p = Path(local)
    rows.append({"dataset": ds, "file": src_path, "local_path": os.path.relpath(p, BASE),
                 "source_url": url, "commit_or_version": commit, "licence": licence, "size_bytes": p.stat().st_size,
                 "sha256": sha256_file(p), "access_utc": access, "verification": check})


mtime = lambda p: dt.datetime.fromtimestamp(Path(p).stat().st_mtime, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
# D1 Splunk attack_data: LFS logs (verified against their pointer stubs at download)
c1 = heads["splunk/attack_data"]
for r in csv.DictReader(open(raw.parent.parent / "out/d1_download_status.csv")):
    p = raw / "d1_logs" / f"{r['oid']}.log"
    add("D1 Splunk attack_data", r["path_in_repo"], p, f"https://media.githubusercontent.com/media/splunk/attack_data/master/{r['path_in_repo']}",
        c1, "Apache-2.0", r["access_utc"], "LFS pointer SHA-256 and size matched" if r["status"] == "verified" else r["status"])
    if rows[-1]["sha256"] != r["oid"]:
        rows[-1]["verification"] = "INTEGRITY FAILURE: digest differs from the LFS pointer"
# D1 descriptors (labels): YAML files of the sparse clone used at S0
for p in sorted((s0 / "data/attack_data/datasets").rglob("*.yml")):
    rel = "datasets/" + str(p.relative_to(s0 / "data/attack_data/datasets"))
    add("D1 Splunk attack_data (descriptor)", rel, p, f"https://raw.githubusercontent.com/splunk/attack_data/{c1}/{rel}", c1,
        "Apache-2.0", mtime(p), "git proxy clone")
# D2 MemMal-D2024
c2 = heads["mpasco/MemMal-D2024"]
for name, rel in (("memmal_malware.csv", "Benign and Malware Features-CSV Files/All Malware Samples-Combined2006-2021.csv"),
                  ("memmal_benign.csv", "Benign and Malware Features-CSV Files/All Benign Samples-combined.csv"), ("LICENSE", "LICENSE")):
    add("D2 MemMal-D2024", rel, raw / "d2" / name, f"https://raw.githubusercontent.com/mpasco/MemMal-D2024/main/{rel}", c2,
        "Apache-2.0", mtime(raw / "d2" / name), "raw file host")
# D3 OTRF Security-Datasets: host archives parsed, metadata and licence
c3 = heads["OTRF/Security-Datasets"]
d3root = raw / "d3/Security-Datasets"
used = {r["zip"] for r in json.load(open(d3_meta))["records"]}
for rel in sorted(used) + sorted(str(p.relative_to(d3root)) for p in (d3root / "datasets/atomic/_metadata").glob("SDWIN-*.yaml")) + ["LICENSE"]:
    add("D3 OTRF Security-Datasets", rel, d3root / rel, f"https://raw.githubusercontent.com/OTRF/Security-Datasets/{c3}/{rel}", c3,
        "MIT", mtime(d3root / rel), "git proxy clone; archives read in memory, never extracted")
# D4 MOTIF feature files (MOTIF.7z, the disarmed binaries, is never downloaded)
c4 = heads["boozallen/MOTIF"]
for rel in ["dataset/X_train.dat", "dataset/y_train.dat", "dataset/motif_dataset.jsonl", "dataset/motif_families.csv",
            "dataset/motif_reports.csv", "LICENSE.md"]:
    add("D4 MOTIF", rel, raw / "d4/MOTIF" / rel, f"https://raw.githubusercontent.com/boozallen/MOTIF/{c4}/{rel}", c4,
        "Booz Allen Public License v1.0", mtime(raw / "d4/MOTIF" / rel), "git proxy sparse clone (dataset/ only)")
# ATT&CK Enterprise v20.1 STIX bundle (crosswalk)
rel = "enterprise-attack/enterprise-attack-20.1.json"
add("MITRE ATT&CK Enterprise v20.1", rel, s0 / "data/attack_stix/enterprise-attack-20.1.json",
    f"https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/{rel}", heads["mitre-attack/attack-stix-data"],
    "ATT&CK Terms of Use (royalty-free licence)", mtime(s0 / "data/attack_stix/enterprise-attack-20.1.json"), "raw file host")

with open(out_csv, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
led = Ledger(led_path, key, study="EvidenceDiff-Mal")
for r in rows:
    led.append("acquire", evidence=r["file"], dataset=r["dataset"], sha256=r["sha256"], size=r["size_bytes"],
               commit=r["commit_or_version"], licence=r["licence"], label="observed")
led.close_batch()
fails = [r for r in rows if r["verification"].startswith("INTEGRITY")]
by = {}
for r in rows:
    by.setdefault(r["dataset"], [0, 0])
    by[r["dataset"]][0] += 1
    by[r["dataset"]][1] += r["size_bytes"]
print("files:", len(rows), "| integrity failures:", len(fails))
for k, (n, b) in by.items():
    print(f"  {k}: {n} files, {b / 1e9:.3f} GB")
print("ledger entries:", led.n, "| signed Merkle roots:", len(led.roots))
