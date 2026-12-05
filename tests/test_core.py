# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Unit tests: ledger chain and signatures, tamper detection, pseudonymisation, masks, metadata."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives import serialization

from evidencediff_mal import masks
from evidencediff_mal.ledger import Ledger, Pseudonymiser, merkle_root

ROOT = Path(__file__).resolve().parents[1]


def _verify(path, key_path, study="EvidenceDiff-Mal"):
    prev = hashlib.sha256(f"{study} ledger v1".encode()).digest()
    batch = []
    pk = serialization.load_pem_private_key(Path(key_path).read_bytes(), password=None).public_key()
    for line in Path(path).read_text().splitlines():
        rec = json.loads(line)
        if rec["kind"] == "entry":
            raw = json.dumps(rec["body"], sort_keys=True, separators=(",", ":")).encode()
            prev = hashlib.sha256(raw + prev).digest()
            if prev.hex() != rec["h"]:
                return False
            batch.append(prev)
        else:
            root = merkle_root(batch)
            if root.hex() != rec["root"]:
                return False
            pk.verify(bytes.fromhex(rec["sig"]), root + rec["batch"].to_bytes(8, "big") + rec["ts"].encode())
            batch = []
    return True


def test_ledger_chain_and_tamper(tmp_path):
    led = Ledger(tmp_path / "l.jsonl", tmp_path / "k.pem", W=4)
    for i in range(10):
        led.append("reconstruct", evidence=f"e{i}", label="inferred")
    led.close_batch()
    assert _verify(tmp_path / "l.jsonl", tmp_path / "k.pem")
    lines = (tmp_path / "l.jsonl").read_text().splitlines()
    rec = json.loads(lines[2])
    rec["body"]["label"] = "observed"                     # relabelling inferred evidence as observed
    lines[2] = json.dumps(rec)
    (tmp_path / "l.jsonl").write_text("\n".join(lines) + "\n")
    assert not _verify(tmp_path / "l.jsonl", tmp_path / "k.pem")


def test_pseudonymiser(tmp_path):
    p = Pseudonymiser(tmp_path / "key")
    assert p("Alice") == p(" alice ") and p("alice") != p("bob") and len(p("x")) == 32 and p("") is None


def test_masks_matched_and_shapes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 12))
    spec = {"native": np.ones_like(X, dtype=bool), "groups": np.repeat(np.arange(4), 3),
            "mu": X.mean(0), "sd": X.std(0)}
    xt, obs, tam, tid = masks.make("E2", "mcar_cell", X, 0.5, rng, spec)
    assert xt.shape == X.shape and np.isnan(xt[~obs & ~tam]).all() and np.allclose(xt[obs], X[obs])
    assert 0.4 < 1 - obs.mean() < 0.6 and tid == masks.TYPE_ID["mcar_cell"]


def test_repository_metadata():
    r = subprocess.run([sys.executable, str(ROOT / "tools/check_metadata.py"), str(ROOT)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
