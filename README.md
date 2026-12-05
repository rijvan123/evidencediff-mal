# EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24864945.svg)](https://doi.org/10.5281/zenodo.24864945)

**Author:** Rijvan Beg · Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India · rijvan.beg@gmail.com
**Code:** https://github.com/rijvan123/evidencediff-mal · **Archive:** https://doi.org/10.5281/zenodo.24864945 · **Licence:** MIT

EvidenceDiff-Mal, a diffusion-based framework for reconstructing malware evidence, fills in event-log, memory and
static-file evidence that was lost or destroyed by anti-forensic techniques, without altering acquired evidence. It
draws K plausible reconstructions per record with a mask-conditioned denoising diffusion model, turns their spread
into conformal intervals, abstains when a reconstruction is too uncertain, and writes every inferred value to a
hash-chained, signed ledger. **Every reconstructed value is labelled inferred**; the code never outputs unlabelled
synthetic evidence.

## Contents

| Folder | Content |
|---|---|
| `src/evidencediff_mal/` | package: masks and tamper operators (ATT&CK v20.1), E1 window features, models (EvidenceDiff-Mal and baselines), conformal calibration and evaluation, downstream detectors, evidence ledger and pseudonymisation, replays |
| `scripts/` | pipeline: `s4_*` data acquisition, provenance, features, checks; `s5_*` experiments, statistics and figures; `s6_*` comparison with published imputers |
| `scripts/third_party/` | published GAIN, MIWAE and CSDI code with their licences and upstream hashes |
| `figures/` | sources of the framework diagrams (Figs. 1–6 of the 14-item layout) and Supplementary Fig. S1 |
| `data/` | data-provenance log (SHA-256 of every downloaded file), dataset commits, ATT&CK v20.1 crosswalk — **no raw data** |
| `results/` | aggregated results (CSV/JSON) behind every table and figure, with `numbers_provenance.csv` |
| `tools/` | `check_metadata.py` (author fields, header blocks, placeholders) and `update_doi.py` |
| `tests/` | unit tests for the ledger, pseudonymisation, masks and metadata |

## Installation

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e .
python -m pytest tests
```

Everything runs on CPU (2 vCPUs, 7.8 GB RAM were used); denoisers have at most 4.3 million parameters.

## Data

No dataset is redistributed. The scripts download the public sources and check every file against its published
hash: D1 Splunk attack_data (Apache-2.0, commit dee658ae32f1), D2 MemMal-D2024 (Apache-2.0, commit c0504581),
D3 OTRF Security-Datasets (MIT, commit d9d40ef1) and D4 MOTIF feature files (Booz Allen Public License v1.0,
commit 68525d48; the disarmed binaries in MOTIF.7z are never downloaded). `data/data_provenance_log.csv` lists the
source, commit, licence, size and SHA-256 of all 2,666 files used. Secret keys (pseudonymisation, ledger signing)
are created locally on first use and are never shared. Trained model weights are not released; the scripts retrain
them.

## Reproduction

See `docs/REPRODUCE.md` for the step-by-step commands (acquisition, features, ledger, experiments, comparison,
figures).

## Citation

If you use this software, please cite it (see `CITATION.cff` and `CITATION.bib`):

> Beg, R. EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence (v1.0.0). Zenodo https://doi.org/10.5281/zenodo.24864945 (2026).

## Contact

Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India — rijvan.beg@gmail.com
