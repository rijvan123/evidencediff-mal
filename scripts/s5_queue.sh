#!/usr/bin/env bash
# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S5 queue, most important first: main grid seeds 0-2, extra experiments, ablations (3 seeds; eps 1 seed),
# main grid seeds 3-4. Every job is resumable, so the queue can be restarted at any time and skips finished work.
# Usage: bash s5_queue.sh <s4_dir> <runs_dir>
S4=$1; R=$2
run() { [ -f "$R/$1/$3/seed$2/done.json" ] && return 0
        python3 -I "$S4/scripts/s5_main.py" "$S4/src" "$S4/data/proc" "$R" "$1" "$2" "$3" >> "$R/queue.log" 2>&1; }
xtr() { python3 -I "$S4/scripts/s5_extras.py" "$S4/src" "$S4/data/proc" "$R" "$1" "$2" "$3" >> "$R/queue.log" 2>&1; }
for SEED in 0 1 2; do for M in E2 E1 E3; do run $M $SEED main; done; done
for M in E2 E1 E3; do xtr $M 0 cost; xtr $M 0 ledger; xtr $M 0 depend; done
for SEED in 0 1 2; do for M in E2 E1 E3; do xtr $M $SEED gap; xtr $M $SEED cond; xtr $M $SEED mia; done; done
for SEED in 0 1 2; do
  for M in E2 E1 E3; do run $M $SEED notype; run $M $SEED heldout; done
  run E1 $SEED noctx
done
run E2 0 eps; run E3 0 eps
for SEED in 3 4; do for M in E2 E1 E3; do run $M $SEED main; done; done
echo QUEUE_DONE >> "$R/queue.log"
