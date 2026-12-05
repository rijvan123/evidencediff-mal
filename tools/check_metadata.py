# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Check the repository metadata before release.

Fails (exit code 1) when a placeholder remains, when a code file lacks the author header block, when an author field
differs from the expected value, or — with --final — when the Zenodo DOI token has not yet been replaced.

Usage: python tools/check_metadata.py [repo_dir] [--final]
"""
import json
import re
import sys
from pathlib import Path

NAME, EMAIL = "Rijvan Beg", "rijvan.beg@gmail.com"
AFF = "Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India"
TOKEN = "10.5281/zenodo." + "X" * 7
PLACEHOLDERS = ["[Author", "Your Name", "[Affiliation", "[City", "TO" + "DO", "example.com", "user@"]
HEADER_KEYS = ("# Project : ", f"# Author  : {NAME} <{EMAIL}>", f"# Affil.  : {AFF}",
               "# Code    : https://github.com/rijvan123/evidencediff-mal", "# Archive : https://doi.org/10.5281/zenodo.",
               "# Licence : ")
TEXT = {".py", ".md", ".cff", ".bib", ".json", ".toml", ".txt", ".sh", ".csv", ".dot", ".js", ".yml", ".yaml"}
SELF = {"check_metadata.py"}


def main(root, final):
    root = Path(root)
    errors, token_files = [], []
    for f in sorted(root.rglob("*")):
        if not f.is_file() or f.suffix not in TEXT or ".git" in f.parts:
            continue
        s = f.read_text(encoding="utf-8", errors="replace")
        rel = f.relative_to(root)
        if f.name not in SELF:
            for p in PLACEHOLDERS:
                if p in s:
                    errors.append(f"{rel}: placeholder {p!r}")
        if TOKEN in s:
            token_files.append(str(rel))
        if f.suffix in (".py", ".sh") and "third_party" not in f.parts:
            head = s.split("\n", 8)
            body = "\n".join(head[:8])
            for k in HEADER_KEYS:
                if k not in body:
                    errors.append(f"{rel}: header line missing {k.strip()!r}")
    cff = (root / "CITATION.cff").read_text()
    for k in ("family-names: Beg", "given-names: Rijvan", f"email: {EMAIL}", f'affiliation: "{AFF}"'):
        if k not in cff:
            errors.append(f"CITATION.cff: missing {k!r}")
    z = json.loads((root / ".zenodo.json").read_text())
    if z["creators"] != [{"name": "Beg, Rijvan", "affiliation": AFF}]:
        errors.append(".zenodo.json: creators differ from the expected author")
    if EMAIL not in z["description"]:
        errors.append(".zenodo.json: contact e-mail missing")
    for f, keys in (("README.md", (NAME, AFF, EMAIL)), ("LICENSE", (f"Copyright (c) 2026 {NAME}",)),
                    ("pyproject.toml", (f'name = "{NAME}"', EMAIL)), ("CITATION.bib", ("Beg, Rijvan",))):
        s = (root / f).read_text()
        for k in keys:
            if k not in s:
                errors.append(f"{f}: missing {k!r}")
    if final and token_files:
        errors.append("DOI token still present in: " + ", ".join(token_files))
    for e in errors:
        print("FAIL", e)
    print(f"checked {root}: {len(errors)} problem(s); DOI token in {len(token_files)} file(s)"
          + ("" if final else " (allowed until update_doi.py has run)"))
    return 1 if errors else 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sys.exit(main(args[0] if args else ".", "--final" in sys.argv))
