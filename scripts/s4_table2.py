# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S4: Table 2 (datasets, provenance, splits and mask protocols). Every number is read from the S4 output files;
# the table is written as an editable, colour-free Word table with its title above, notes below and its
# description paragraph, plus CSV and JSON copies.
# Usage: python3 -I s4_table2.py <src_dir> <proc_dir> <out_dir>
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.shared import Cm, Pt

sys.path.insert(0, sys.argv[1])
from evidencediff_mal import data  # noqa: E402

proc, out = Path(sys.argv[2]), Path(sys.argv[3])
e1 = json.loads((proc / "e1_meta.json").read_text())
e23 = json.loads((proc / "e23_meta.json").read_text())
d3 = json.loads((proc / "d3_meta.json").read_text())
prov = list(csv.DictReader(open(out / "data_provenance_log.csv")))
fmt = lambda n: f"{n:,}"

inc = e1["incidents"]
tr = [i for i in inc if i["split"] == "train" and not i["is_replay"]]
te = [i for i in inc if i["split"] == "test" and not i["is_replay"]]
rep = e1["replays"]
D1 = data.load_e1(proc)
n_tac = len(D1["tactics"])
d1_logs = [r for r in prov if r["dataset"] == "D1 Splunk attack_data"]
d1_gb = sum(int(r["size_bytes"]) for r in d1_logs) / 1e9
vocab_n = sum(len(v) for v in e1["vocab"].values())
status = Counter(r["status"].split(" (")[0] for r in rep)
d3k = [r for r in d3["records"] if r["keep"]]
d3_rep = [r for r in d3k if r["replay_plans"]]
E2 = e23["E2"]
E3 = e23["E3"]
D2 = data.load_e2(proc)
n_fam2 = len(set(D2["family"][D2["y"] == 1]))
D3e = data.load_e3(proc)
closed_families = len(set(D3e["family"][D3e["train"] & D3e["closed"]]))
closed_test = int((D3e["test"] & D3e["closed"]).sum())

rows = [
    {"Dataset (evidence)": "D1 Splunk attack_data (E1 host telemetry)",
     "Source, commit, licence": f"github.com/splunk/attack_data, commit dee658ae (25 Nov 2026), Apache-2.0",
     "Records used": f"{fmt(len(d1_logs))} Windows log files ({d1_gb:.2f} GB) of {fmt(e1['excluded']['total'])} incidents with Windows logs; "
                     f"{fmt(len(inc))} incidents kept (≥ 10 events, ≥ 3 windows); {fmt(sum(i['n_windows'] for i in inc))} 30-s windows × {len(e1['cols'])} features "
                     f"({vocab_n} event-ID counts, 4 other-event counts, 19 field statistics)",
     "Split": f"Temporal by descriptor date: train 2020–2024 ({len(tr)} incidents, {fmt(sum(i['n_windows'] for i in tr))} windows), "
              f"test 2025–2026 ({len(te)} incidents, {fmt(sum(i['n_windows'] for i in te))} windows); group-aware by incident",
     "Labels": f"ATT&CK v20.1 techniques ({len({i['primary'] for i in tr if i['primary']})} in training) and tactics ({n_tac} with ≥ 10 training incidents); "
               f"malware family ({len({i['family'] for i in inc if i['family']})}); one label set per incident",
     "Masks": "MCAR, MAR, MNAR (cell, event-type group, window) at 10–90%; T1685.005, T1685.001, T1685, T1690; T1070.004, T1070.006, T1564.004 (simulated); all incidents alike",
     "Replays": f"{len(rep)} incidents, evaluation only: {status.get('confirmed', 0)} confirmed clearing, "
                f"{status.get('unconfirmed', 0)} unconfirmed clearing, {status.get('anchored', 0)} anchored switch-off; "
                f"{fmt(sum(r['events_destroyed'] for r in rep))} events destroyed"},
    {"Dataset (evidence)": "D3 OTRF Security-Datasets (E1, external)",
     "Source, commit, licence": "github.com/OTRF/Security-Datasets, commit d9d40ef1 (20 Sep 2023), MIT",
     "Records used": f"{len(d3['records'])} host archives with metadata; {len(d3k)} kept, {fmt(sum(r['n_windows'] for r in d3k))} windows, "
                     f"{fmt(sum(r['n_events'] for r in d3k))} events; D1 training vocabulary",
     "Split": "Test only (cross-source D1 → D3); never used for training",
     "Labels": f"ATT&CK v20.1 techniques ({len({t for r in d3k for t in r['techniques']})}) from dataset metadata",
     "Masks": "As D1",
     "Replays": f"{len(d3_rep)} archives, anchored switch-offs ({sum(len(r['replay_plans']) for r in d3_rep)} channel plans, "
                f"{fmt(sum(p['events_destroyed'] for r in d3_rep for p in r['replay_plans']))} events)"},
    {"Dataset (evidence)": "D2 MemMal-D2024 (E2 volatile memory)",
     "Source, commit, licence": "github.com/mpasco/MemMal-D2024, commit c0504581 (27 Apr 2024), Apache-2.0",
     "Records used": f"{fmt(E2['n_raw'])} records; {fmt(E2['duplicates_dropped']['benign'] + E2['duplicates_dropped']['malicious'])} exact duplicates removed "
                     f"→ {fmt(E2['n'])}; 55 Volatility features in 9 plugin groups",
     "Split": f"Temporal on malware year: train ≤ 2018 ({fmt(E2['counts']['train']['malicious'])} malicious, {fmt(E2['counts']['train']['benign'])} benign), "
              f"test 2019–2021 ({fmt(E2['counts']['test']['malicious'])}, {fmt(E2['counts']['test']['benign'])}); benign records split at random in "
              "the same proportion; group-aware by sample hash; test streams at 1, 5 and 10% malicious",
     "Labels": f"Benign or malicious; category (3); family ({n_fam2})",
     "Masks": "MCAR, MAR, MNAR (cell, plugin group) at 10–90%; T1014, T1055, T1055.012 on 10–90% of records (benign and malicious alike), tamper towards benign donors or drop",
     "Replays": "None (no real memory anti-forensics in the data)"},
    {"Dataset (evidence)": "D4 MOTIF (E3 static PE file)",
     "Source, commit, licence": "github.com/boozallen/MOTIF, commit 68525d48 (27 Oct 2022), Booz Allen Public License v1.0",
     "Records used": f"{fmt(E3['n'])} files, {fmt(E3['d'])} EMBER v2 features in 9 groups (binaries never downloaded)",
     "Split": f"Temporal on report date: train ≤ {E3['split_cut_report_date']} ({fmt(E3['counts']['train'])}), later test ({fmt(E3['counts']['test'])}); "
              f"{fmt(E3['open_set_test'])} test files from families unseen in training (open set)",
     "Labels": f"Family ({E3['families']}); closed set: {closed_families} families with ≥ 5 training files ({closed_test} test files)",
     "Masks": "MCAR, MAR, MNAR (cell, group) at 10–90%; T1027.002, T1027 (strings, header) on 10–90% of files, tamper with packer-like donors or drop",
     "Replays": "None"},
]
title = "Table 2. Datasets, provenance, splits and mask protocols."
notes = ("ATT&CK, MITRE Adversarial Tactics, Techniques and Common Knowledge (Enterprise v20.1); MCAR, MAR, MNAR, missing "
         "completely at random, at random and not at random; PE, portable executable; EMBER v2, EMBER feature version 2. "
         "Techniques: T1685.005 Clear Windows Event Logs; T1685.001 Disable or Modify Windows Event Log; T1685 Disable or "
         "Modify Tools; T1690 Prevent Command History Logging; T1070.004 File Deletion; T1070.006 Timestomp; T1564.004 NTFS "
         "File Attributes; T1014 Rootkit; T1055 Process Injection; T1055.012 Process Hollowing; T1027.002 Software Packing; "
         "T1027 Obfuscated Files or Information. Replay status: confirmed, a clearing event follows the clearing command; "
         "unconfirmed, the command is logged but no clearing event; anchored, logging continued after a switch-off command, "
         "so the loss is counterfactual at a real time point. Masks act only on evidence that was acquired; channels never "
         "acquired for an incident stay unknown and are never scored. All values were measured from the downloaded files "
         "(Data Provenance Log, Supplementary Table S4).")
description = (
    f"Table 2 lists the four evidence sources, how each was split in time and how its evidence was degraded. Read each row "
    f"from left to right: source and commit, what was kept, the training and test periods, the labels and the mask families. "
    f"D1 yields {fmt(sum(i['n_windows'] for i in inc))} windows from {len(inc)} incidents, but only {len(rep)} D1 incidents and "
    f"{len(d3_rep)} D3 archives hold event-level proof of a log-destroying action together with forwarded events on its destroyed side, and only "
    f"{status.get('confirmed', 0)} is a confirmed clearing. Real anti-forensic ground truth is therefore scarce, which is why the "
    f"ATT&CK-grounded masks, applied to every record alike, carry objective O1 and the replays serve as a real-incident check.")
wc = len(description.split())
json.dump({"title": title, "rows": rows, "notes": notes, "description": description, "description_words": wc},
          open(out / "table2.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
with open(out / "table2.csv", "w", newline="") as fh:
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
r = p.add_run(title)
r.bold = True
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
tr_el = t.rows[0]._tr                                                        # repeat the header row across pages
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
trPr = tr_el.get_or_add_trPr()
h = OxmlElement("w:tblHeader")
h.set(qn("w:val"), "true")
trPr.append(h)
n = doc.add_paragraph()
n.add_run(notes).font.size = Pt(9)
doc.add_paragraph(description)
doc.save(out / "Table2_datasets_provenance_splits_masks.docx")
print(f"Table 2: {len(rows)} rows x {len(cols)} columns; description {wc} words")
print(description)
