# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Replace the reserved-DOI token with the real Zenodo DOI in the repository and in Word files.

Usage: python tools/update_doi.py 10.5281/zenodo.1234567 [repo_dir] [extra.docx ...]
Text files of the repository are edited in place; .docx files (manuscript, Supplementary Information, cover letter)
are edited inside their XML parts. The release date in CITATION.cff and .zenodo.json is set to today. Every file and
the number of replacements are printed. Rebuild PDFs afterwards (e.g. LibreOffice --convert-to pdf).
"""
import datetime as dt
import re
import shutil
import sys
import zipfile
from pathlib import Path

TOKEN = "10.5281/zenodo." + "X" * 7
TEXT = {".py", ".md", ".cff", ".bib", ".json", ".toml", ".txt", ".sh", ".dot", ".js", ".yml", ".yaml"}


def update_text(f, doi):
    s = f.read_text(encoding="utf-8")
    n = s.count(TOKEN)
    if n:
        f.write_text(s.replace(TOKEN, doi), encoding="utf-8")
    return n


def update_docx(f, doi):
    tmp, n = f.with_suffix(".tmp.docx"), 0
    with zipfile.ZipFile(f) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith(".xml") or item.filename.endswith(".rels"):
                s = data.decode("utf-8")
                n += s.count(TOKEN)
                data = s.replace(TOKEN, doi).encode("utf-8")
            zout.writestr(item, data)
    shutil.move(tmp, f)
    return n


def main():
    doi = sys.argv[1].strip()
    doi = re.sub(r"^https?://doi\.org/", "", doi)
    if not re.fullmatch(r"10\.5281/zenodo\.\d{5,10}", doi):
        sys.exit(f"not a Zenodo DOI: {doi}")
    root = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
    total = 0
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix in TEXT and ".git" not in f.parts:
            n = update_text(f, doi)
            if n:
                print(f"{f.relative_to(root)}: {n} replacement(s)")
                total += n
    today = dt.date.today().isoformat()
    cff = root / "CITATION.cff"
    if cff.exists():
        cff.write_text(re.sub(r'date-released: "[^"]*"', f'date-released: "{today}"', cff.read_text()))
        print(f"CITATION.cff: date-released {today}")
    z = root / ".zenodo.json"
    if z.exists():
        z.write_text(re.sub(r'"publication_date": "[^"]*"', f'"publication_date": "{today}"', z.read_text()))
        print(f".zenodo.json: publication_date {today}")
    for d in sys.argv[3:]:
        n = update_docx(Path(d), doi)
        print(f"{d}: {n} replacement(s)")
        total += n
    print("total replacements:", total)


if __name__ == "__main__":
    main()
