# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S5: Table 2 updated with the evaluation subsets actually used in S5 (model-fitting, calibration,
# within-period and test sets, read from the saved split files). The S4 rows are kept; only the Split column gains
# the S5 subsets, and the notes say how each subset was drawn. Editable, colour-free Word table with its title
# above, notes below and its description paragraph, plus CSV and JSON copies.
# Usage: python3 -I s5_table2.py <src_dir> <proc_dir> <s4_out_dir> <runs_dir> <out_dir>
import csv
import json
import sys
from pathlib import Path

import numpy as np
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import data  # noqa: E402

proc, s4out, runs, out = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
out.mkdir(parents=True, exist_ok=True)
T2 = json.loads((s4out / "table2.json").read_text(encoding="utf-8"))
fmt = lambda n: f"{n:,}"
sp = {m: {k: v for k, v in np.load(runs / m / "split.npz").items()} for m in ("E1", "E2", "E3")}

D1 = data.load_e1(proc)
inc = lambda r: len(np.unique(D1["inc"][r]))
e1 = sp["E1"]
s1 = (f" S5 subsets: model fitting {inc(e1['fit'])} training incidents ({fmt(len(e1['fit']))} windows), calibration "
      f"{inc(e1['cal'])} ({fmt(len(e1['cal']))}), within-period check {inc(e1['within'])} ({fmt(len(e1['within']))}); test "
      f"{inc(e1['test'])} incidents, at most 40 windows each ({fmt(len(e1['test']))} windows; "
      f"{int(D1['has_label'][np.unique(D1['inc'][e1['test']])].sum())} with tactic labels).")
D2 = data.load_e2(proc)
e2 = sp["E2"]
mb = lambda r: f"{fmt(int(D2['y'][r].sum()))} malicious, {fmt(int((D2['y'][r] == 0).sum()))} benign"
s2 = (f" S5 subsets: model fitting {fmt(len(e2['fit']))} training records ({mb(e2['fit'])}); calibration {fmt(len(e2['cal']))} and "
      f"within-period check {fmt(len(e2['within']))}, stratified by year and class; test {fmt(len(e2['test']))} ({mb(e2['test'])}), stratified.")
D4 = data.load_e3(proc)
e3 = sp["E3"]
fam = D4["family"]
cl = np.zeros(len(fam), dtype=bool)
cl[e3["closed"]] = True
s3 = (f" S5 subsets: model fitting {fmt(len(e3['fit']))} training files; calibration {len(e3['cal'])} and within-period check "
      f"{len(e3['within'])}; test {len(e3['test'])} files = all {int(cl[e3['test']].sum())} closed-set test files "
      f"({len(set(fam[e3['test']][cl[e3['test']]]))} families) + {int((~cl[e3['test']]).sum())} open-set files drawn at random; "
      f"closed set = {len(set(fam[cl]))} families with ≥ 5 model-fitting files.")
add = {"D1": s1, "D2": s2, "D4": s3, "D3": " S5: all 81 kept archives (406 windows), masked as D1."}
rows = []
for r in T2["rows"]:
    r = dict(r)
    key = r["Dataset (evidence)"].split()[0]
    r["Split"] = r["Split"].rstrip(".") + "." + add.get(key, "")
    rows.append(r)

title = "Table 2. Datasets, provenance, splits and mask protocols."
notes = (T2["notes"] + " S5 subsets: the training period was divided at random into model-fitting (70%), calibration "
         "(15%) and within-period (15%) parts, by incident (D1), by sample hash (D2) and by file (D4); every reconstructor "
         "and downstream model was fitted on the model-fitting part only. Test subsets were drawn once (fixed seed) to keep "
         "the full grid within the 2-vCPU budget, and the same rows were used for every method and seed.")
description = (
    f"Table 2 lists the four evidence sources, how each was split in time and how its evidence was degraded. Read each row "
    f"from left to right: source and commit, what was kept, the training and test periods with the subsets used in the "
    f"experiments, the labels and the mask families. Every method saw the same fixed rows: {inc(e1['test'])} D1 test incidents, "
    f"{fmt(len(e2['test']))} D2 test records and {len(e3['test'])} D4 test files. Real anti-forensic ground truth is scarce "
    f"(three D1 incidents and four D3 archives with forwarded evidence on the destroyed side), so the ATT&CK-grounded masks, "
    f"applied to every record alike, carry objective O1 and the replays serve as a real-incident check.")
wc = len(description.split())
json.dump({"title": title, "rows": rows, "notes": notes, "description": description, "description_words": wc},
          open(out / "table2.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
with open(out / "table2.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Times New Roman", Pt(11)
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Cm(2.5))
doc.core_properties.author = "Rijvan Beg"
doc.core_properties.title = "Table 2"
p = doc.add_paragraph()
p.add_run(title).bold = True
cols = list(rows[0])
t = doc.add_table(rows=1 + len(rows), cols=len(cols))
t.style = "Table Grid"
for j, c in enumerate(cols):
    cell = t.rows[0].cells[j]
    cell.text = ""
    run = cell.paragraphs[0].add_run(c)
    run.bold, run.font.size = True, Pt(8)
for i, row in enumerate(rows, 1):
    for j, c in enumerate(cols):
        cell = t.rows[i].cells[j]
        cell.text = ""
        cell.paragraphs[0].add_run(row[c]).font.size = Pt(8)
trPr = t.rows[0]._tr.get_or_add_trPr()                                       # repeat the header row across pages
h = OxmlElement("w:tblHeader")
h.set(qn("w:val"), "true")
trPr.append(h)
doc.add_paragraph().add_run(notes).font.size = Pt(9)
doc.add_paragraph(description)
doc.save(out / "Table2_datasets_provenance_splits_masks.docx")
print(f"Table 2: {len(rows)} rows x {len(cols)} columns; description {wc} words")
for r in rows:
    print("-", r["Dataset (evidence)"], "|", r["Split"][-260:])
