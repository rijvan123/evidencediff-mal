# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S4: verification walk of a ledger (equation (1)): recompute every chain value, every Merkle batch root and
# check every Ed25519 signature; then check that tampering is detected on copies — an altered digest, a deleted
# entry, and an attempt to relabel inferred evidence as observed.
# Usage: python3 -I s4_verify_ledger.py <src_dir> <ledger.jsonl> <ledger_key.pem> <study> <out_json>
import copy
import hashlib
import json
import sys
from pathlib import Path

from cryptography.hazmat.primitives import serialization

sys.path.insert(0, sys.argv[1])
from evidencediff_mal.ledger import merkle_root  # noqa: E402

path, key, study, out = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
pk = serialization.load_pem_private_key(key.read_bytes(), password=None).public_key()


def verify(lines):
    prev = hashlib.sha256(f"{study} ledger v1".encode()).digest()
    batch, b = [], 0
    for n, rec in enumerate(lines):
        if rec["kind"] == "entry":
            raw = json.dumps(rec["body"], sort_keys=True, separators=(",", ":")).encode()
            prev = hashlib.sha256(raw + prev).digest()
            if prev.hex() != rec["h"]:
                return False, f"chain break at line {n + 1}"
            batch.append(prev)
        else:
            b += 1
            root = merkle_root(batch)
            if root.hex() != rec["root"] or rec["batch"] != b:
                return False, f"Merkle root mismatch in batch {b}"
            try:
                pk.verify(bytes.fromhex(rec["sig"]), root + b.to_bytes(8, "big") + rec["ts"].encode())
            except Exception:
                return False, f"bad signature on batch {b}"
            batch = []
    if batch:
        return False, "entries after the last signed root"
    return True, f"{sum(r['kind'] == 'entry' for r in lines)} entries, {b} signed roots"


lines = [json.loads(x) for x in path.read_text().splitlines()]
res = {"ledger": path.name, "original": verify(lines)}
ent = [i for i, r in enumerate(lines) if r["kind"] == "entry"]
t1 = copy.deepcopy(lines)
k = ent[len(ent) // 2]
t1[k]["body"]["sha256" if "sha256" in t1[k]["body"] else "samples_sha256"] = "0" * 64
res["altered digest"] = verify(t1)
t2 = copy.deepcopy(lines)
del t2[ent[1]]
res["deleted entry"] = verify(t2)
inf = [i for i in ent if lines[i]["body"].get("label") == "inferred"]
if inf:
    t3 = copy.deepcopy(lines)
    t3[inf[0]]["body"]["label"] = "observed"
    res["relabel inferred as observed"] = verify(t3)
res["all tampering detected"] = all(not v[0] for k_, v in res.items() if k_ not in ("ledger", "original"))
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
