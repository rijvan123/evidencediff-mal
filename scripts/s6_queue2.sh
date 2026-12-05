#!/bin/bash
# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S6 shared work queue (second version: E3 MIWAE 2 epochs, L = 200, after one epoch took 7.5 CPU-minutes): each worker waits until the process it replaces has ended, then takes the next task
# that no other worker has claimed (a task is claimed by creating its lock directory). One thread per worker.
# Usage: bash s6_queue.sh <s4_dir> <pid_to_wait_for> <tf_python>
S4=$1; WAIT=$2; TFPY=$3
cd "$S4" || exit 1
while kill -0 "$WAIT" 2>/dev/null; do sleep 15; done
export EDM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE TF_CPP_MIN_LOG_LEVEL=2
R=runs_s6
mkdir -p $R/locks_v2
for T in gain-E3-1 miwae-E3-0 gain-E3-2 miwae-E3-1 miwae-E3-2; do
  IFS=- read -r M MOD S <<< "$T"
  mkdir "$R/locks_v2/$T" 2>/dev/null || continue
  echo "[queue $$] start $T $(date +%T)"
  if [ "$M" = miwae ]; then
    EP=$([ "$MOD" = E2 ] && echo 4 || ([ "$MOD" = E1 ] && echo 5 || echo 2)); LL=$([ "$MOD" = E3 ] && echo 200 || echo 500)
    python3 -I scripts/s6_run_miwae.py $R/$MOD/seed$S/inputs $R/$MOD/seed$S/imp_MIWAE "$S" "$EP" "$LL"
  else
    "$TFPY" -I scripts/s6_run_gain.py $R/$MOD/seed$S/inputs $R/$MOD/seed$S/imp_GAIN "$S" 2000 1 2>&1 | grep --line-buffered -E "GAIN|Error|error"
  fi
  echo "[queue $$] done $T $(date +%T)"
done
echo "[queue $$] FINISHED $(date +%T)"
