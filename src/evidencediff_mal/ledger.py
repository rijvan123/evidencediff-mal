# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Evidence ledger (equations (1)-(2)): SHA-256 hash chain, Merkle batch roots with domain-separated
hashing, Ed25519 batch signatures with a local key, and keyed pseudonymisation (equation (3))."""
import datetime as dt
import hashlib
import hmac
import json
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def sha256_file(path, block=1 << 20):
    """SHA-256 of a file, read in blocks so that large logs never sit in memory."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def merkle_root(leaves):
    """Merkle tree hash with 0x00 leaf and 0x01 node prefixes (split at the largest power of two)."""
    if len(leaves) == 1:
        return hashlib.sha256(b"\x00" + leaves[0]).digest()
    k = 1 << ((len(leaves) - 1).bit_length() - 1)
    return hashlib.sha256(b"\x01" + merkle_root(leaves[:k]) + merkle_root(leaves[k:])).digest()


class Ledger:
    """Append-only JSON-lines ledger. Each entry stores its chain value h_i = SHA256(entry || h_{i-1});
    every W entries a Merkle root over the chain values is signed with the custodian's local key."""

    def __init__(self, path, key_path, study="EvidenceDiff-Mal", W=1024):
        self.path, self.W = Path(path), W
        key_path = Path(key_path)
        if key_path.exists():
            self.sk = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
        else:
            self.sk = Ed25519PrivateKey.generate()
            key_path.parent.mkdir(parents=True, exist_ok=True)
            key_path.write_bytes(self.sk.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                       serialization.NoEncryption()))
        self.prev = hashlib.sha256(f"{study} ledger v1".encode()).digest()
        self.batch, self.n, self.roots = [], 0, []
        if self.path.exists():                                   # resume an existing ledger
            for line in self.path.read_text().splitlines():
                rec = json.loads(line)
                if rec.get("kind") == "entry":
                    self.prev = bytes.fromhex(rec["h"])
                    self.batch.append(self.prev)
                    self.n += 1
                elif rec.get("kind") == "root":
                    self.batch, self.roots = [], self.roots + [rec["root"]]

    def append(self, action, **fields):
        """Write one ledger entry (action: acquire, mask, reconstruct, report) and return its chain value."""
        body = {"i": self.n + 1, "action": action, "time": dt.datetime.now(dt.timezone.utc).isoformat(), **fields}
        raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        self.prev = hashlib.sha256(raw + self.prev).digest()
        self.n += 1
        self.batch.append(self.prev)
        with open(self.path, "a") as fh:
            fh.write(json.dumps({"kind": "entry", "body": body, "h": self.prev.hex()}) + "\n")
        if len(self.batch) == self.W:
            self.close_batch()
        return self.prev.hex()

    def close_batch(self):
        """Sign the Merkle root of the open batch (call once more at the end of a run)."""
        if not self.batch:
            return None
        root = merkle_root(self.batch)
        b = len(self.roots) + 1
        ts = dt.datetime.now(dt.timezone.utc).isoformat()
        sig = self.sk.sign(root + b.to_bytes(8, "big") + ts.encode())
        with open(self.path, "a") as fh:
            fh.write(json.dumps({"kind": "root", "batch": b, "root": root.hex(), "ts": ts, "sig": sig.hex()}) + "\n")
        self.roots.append(root.hex())
        self.batch = []
        return root.hex()


class Pseudonymiser:
    """p(v) = first 128 bits of HMAC-SHA256(kappa, v); the key is created once and kept outside the evidence store."""

    def __init__(self, key_path):
        key_path = Path(key_path)
        if not key_path.exists():
            import os
            key_path.parent.mkdir(parents=True, exist_ok=True)
            key_path.write_bytes(os.urandom(32))
        self.key = key_path.read_bytes()

    def __call__(self, value):
        if value is None or value == "":
            return None
        return hmac.new(self.key, str(value).strip().lower().encode(), hashlib.sha256).hexdigest()[:32]
