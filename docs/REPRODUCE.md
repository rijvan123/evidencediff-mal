# Reproducing EvidenceDiff-Mal

EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence ·
Rijvan Beg <rijvan.beg@gmail.com> · Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India · https://github.com/rijvan123/evidencediff-mal · MIT licence

Every script reads downloaded data with an isolated interpreter (`python3 -I`); nothing that comes with a dataset is
executed. Raw data are not redistributed. Secret keys (pseudonymisation, ledger signing) are created on first use in
`data/secret/` and are never shared; `ledger/ledger_ed25519_public.pem` verifies the shipped ledgers.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
S=$PWD/src; S0=<S0 folder with out/d1_descriptors.csv, out/d1_files.csv, out/attack_v20_1_crosswalk.json, out/git_heads.txt,
                data/attack_data (descriptor clone) and data/attack_stix/enterprise-attack-20.1.json>
# 1. acquisition (D1 logs checked against their LFS pointers; D2 CSVs; D3 and D4 sparse clones through the git proxy)
python3 -I scripts/s4_fetch_d1.py $S0/out/d1_files.csv $S0/out/d1_descriptors.csv data/raw/d1_logs out/d1_download_status.csv
bash scripts/s4_fetch_d2_d3_d4.sh data/raw logs
# 2. E1 windows, replay audit and assembly; D3; E2 and E3
python3 -I scripts/s4_e1_extract.py $S $S0/out/d1_descriptors.csv $S0/out/d1_files.csv data/raw/d1_logs data/proc/e1_inc data/secret/pseudonym.key 540
grep -l -i -E '<pattern in logs/replay_prefilter_pattern.txt>' data/raw/d1_logs/*.log > out/replay_prefilter_files.txt
python3 -I scripts/s4_replay_audit.py $S out/replay_prefilter_files.txt $S0/out/d1_files.csv $S0/out/d1_descriptors.csv data/proc/e1_incident_index.csv data/raw/d1_logs out/replay_audit.csv data/proc/replay_plans.json
python3 -I scripts/s4_e1_assemble.py $S data/proc/e1_inc data/proc/e1_incident_index.csv $S0/out/d1_descriptors.csv $S0/out/attack_v20_1_crosswalk.json data/proc
python3 -I scripts/s4_d3_extract.py $S data/raw/d3/Security-Datasets $S0/out/attack_v20_1_crosswalk.json data/secret/pseudonym.key data/proc/e1_meta.json data/proc
python3 -I scripts/s4_e23_prepare.py data/raw data/proc
# 3. provenance and ledger
python3 -I scripts/s4_provenance.py $S $S0 $PWD/data/raw out/data_provenance_log.csv data/ledger/evidence_ledger.jsonl data/secret/ledger_ed25519.pem data/proc/d3_meta.json
python3 -I scripts/s4_verify_ledger.py $S data/ledger/evidence_ledger.jsonl data/secret/ledger_ed25519.pem EvidenceDiff-Mal out/ledger_verify_acquire.json
# 4. checks: leakage (P6), dry runs, learning checks, task difficulty, Table 2, record
python3 -I scripts/s4_leakage_check.py $S data/proc out/leakage_check.json
for M in E2 E1 E3; do python3 -I scripts/s4_dry_run.py $S data/proc out data/ledger/dry_run_ledger.jsonl data/secret/ledger_ed25519.pem $M 20; done
python3 -I scripts/s4_learning_check.py $S data/proc E2 180 out/learning_check_E2.json 512
python3 -I scripts/s4_learning_check.py $S data/proc E1 180 out/learning_check_E1.json 512
python3 -I scripts/s4_learning_check.py $S data/proc E3 180 out/learning_check_E3.json 64
python3 -I scripts/s4_task_difficulty.py $S data/proc out/task_difficulty.json
python3 -I scripts/s4_table2.py $S data/proc out
```

Derived matrices shipped in `proc/`: E1 (D1, Apache-2.0), D3 (MIT) and E2 (D2, Apache-2.0). The E3 matrix (MOTIF,
Booz Allen Public License v1.0) is rebuilt by `s4_e23_prepare.py` from the MOTIF feature files.

## S5 — experiments and results (29 November 2026)

Two CPU lanes share the 2 vCPUs (one thread each); every item is resumable and skipped when finished. Seeds 0–4 for the
main grid, 0–2 for ablations and most extras; timing (`cost`) runs alone on an idle machine.

```bash
S=$PWD/src
python3 -I scripts/s5_support_check.py $S data/proc runs              # E3 discrete-support decision (calibration data)
bash scripts/s5_lanes.sh $PWD $PWD/runs forward ns1 &                  # main grid, extras, ablations (two lanes)
bash scripts/s5_lanes.sh $PWD $PWD/runs reverse ns1; wait
for M in E1 E2 E3; do python3 -I scripts/s5_extras.py $S data/proc runs $M 0 cost; done   # idle machine
python3 -I scripts/s5_aggregate.py $S data/proc runs out
python3 -I scripts/s5_casestudy.py $S data/proc runs
python3 -I scripts/s5_verdicts.py $S data/proc runs out
python3 -I scripts/s5_figures.py runs out_s5/figures
python3 -I scripts/s5_captions.py runs out_s5
python3 -I scripts/s5_table3.py runs out_s5/tables
python3 -I scripts/s5_table2.py $S data/proc out runs out_s5/tables
python3 -I scripts/s5_supp.py runs out_s5/supp
python3 -I scripts/s5_report_example.py $S data/proc runs out_s5/case_study
node scripts/s5_review.js out_s5 runs out_s5/S5_results_review.docx
python3 -I scripts/build_s5_record.py $PWD S5_experiments_record.md
bash scripts/s5_package.sh $PWD
```

A single run: `python3 -I scripts/s5_main.py $S data/proc runs <E1|E2|E3> <seed> <main|notype|heldout|noctx|eps>`.
The earlier single-lane queue (`s5_queue.sh`) produced E1 seed 0, E2 seeds 0–1 and E3 seed 0 with two threads; the E3
seed-0 run made before the discrete-support decision is kept under `runs/E3/nosupport/seed0` as an ablation.

## Stage S6 — comparison with published imputers (run from their original code)

```bash
S=src
# 0. original code, read through the git proxy (licences and file hashes: scripts/third_party/UPSTREAM_SHA256.txt)
#    GAIN  github.com/jsyoon0823/GAIN       @ed53e6d0 (Apache-2.0)  -> scripts/third_party/gain/gain_s6.py (patched, see header)
#    MIWAE github.com/pamattei/miwae        @6e9d12c8 (BSD-3-Clause) -> scripts/third_party/miwae/miwae_torch.py
#    CSDI  github.com/ermongroup/CSDI       @7f24a436 (MIT)          -> scripts/third_party/csdi/ (unchanged but a lazy import)
# GAIN needs TensorFlow (compat.v1) in its own environment:
python3 -m venv venv_tf && venv_tf/bin/pip install -r requirements_gain_tf.txt
# 1. inputs = S5 training evidence and every S5 test setting; each test mask is checked against the S5 ledger hash
for M in E1 E2 E3; do for s in 0 1 2; do python3 -I scripts/s6_prep.py $S data/proc runs runs_s6 $M $s; done; done
# 2. published imputers (one thread each; s6_queue2.sh lists the order actually used)
venv_tf/bin/python -I scripts/s6_run_gain.py runs_s6/E2/seed0/inputs runs_s6/E2/seed0/imp_GAIN 0 10000 1     # E3: 2000
python3 -I scripts/s6_run_miwae.py runs_s6/E2/seed0/inputs runs_s6/E2/seed0/imp_MIWAE 0 4 500              # E1 5/500, E3 2/200
python3 -I scripts/s6_run_csdi.py runs_s6/E2/seed0/inputs runs_s6/E2/seed0/imp_CSDI data/proc E2 0 20000 \
  02_mcar_cell@0.5,13_T1014-missing@0.5,18_T1014-tamper@0.5,19_T1055-tamper@0.5,20_T1055-missing@0.5,21_T1055.012-tamper@0.5,22_T1055.012-missing@0.5 32 2
# 3. evaluation with the S5 metrics and ledger entries (labelled inferred)
python3 -I scripts/s6_eval.py $S data/proc runs runs_s6 <E1|E2|E3> <seed> <GAIN|MIWAE|CSDI>
# 4. literature check, comparison, tables, figure, captions, review, record, package
python3 -I scripts/s6_verify_refs.py runs_s6/verify/candidates.json runs_s6/verify/refcheck_raw.json
python3 -I scripts/s6_verification_log.py runs_s6/verify/refcheck_raw.json out_s6/logs/reference_verification_log_S6.csv
python3 -I scripts/s6_aggregate.py $S data/proc runs
python3 -I scripts/s6_figures.py runs out_s6/figures
python3 -I scripts/s6_captions.py runs out_s5 out_s6
python3 -I scripts/s6_tables.py runs out_s6/tables
python3 -I scripts/s6_review.py out_s6
python3 -I scripts/build_s6_record.py runs out_s6 S6_comparison_record.md
bash scripts/s6_package.sh $PWD
```

GAIN's losses became non-finite in every run; the trainable variables with the lowest training reconstruction loss
(50-iteration blocks, training data only) were used. CSDI ran with 32 channels and 2 residual layers on E2 seed 0
(sampling cost); it was not run on E1 or E3. Superseded GAIN outputs are kept under `imp_GAIN_*_v*` and
`runs/E*/repro/seed*/superseded_gain_v2`; their ledger entries stay in the append-only ledgers.

## Experiments, comparison and figures

The experiment grid (`scripts/s5_main.py`, queued by `s5_queue.sh` and `s5_lanes.sh`) trains one reconstructor per
modality and seed and evaluates every mask setting; `s5_aggregate.py`, `s5_verdicts.py`, `s5_table3.py`,
`s5_supp.py` and `s5_figures.py` produce the statistics, tables and figures. The comparison with published imputers
runs `s6_prep.py`, `s6_run_gain.py`, `s6_run_miwae.py`, `s6_run_csdi.py`, `s6_eval.py`, `s6_aggregate.py`,
`s6_tables.py` and `s6_figures.py`. Each script documents its arguments in its header.

Diagrams: `cd figures && python3 fig1_conceptual.py <out_dir>` (likewise fig2–fig6);
Supplementary Fig. S1: `dot -Tpdf figures/FigS1_evaluation_protocol.dot -o FigS1.pdf`.

Contact: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India, rijvan.beg@gmail.com.
