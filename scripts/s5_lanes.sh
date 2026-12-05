#!/bin/bash
# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S5: resumable work list for two CPU lanes. Lane "forward" walks the list from the top, lane "reverse" from
# the bottom. An atomic lock directory per item and per launch namespace keeps two lanes of the same launch from
# running the same item; locks are never removed, so an item interrupted in one launch is retried by relaunching
# both lanes under a new namespace. Finished items (done.json or the extras result file) are always skipped.
# Extras wait until the main model of their seed exists. Timing (cost) runs separately, on an idle machine.
# Usage: bash s5_lanes.sh <s4_dir> <runs_dir> <forward|reverse> <lock_namespace>
S4=$1; R=$2; DIR=$3; NS=$4
export EDM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE   # two lanes, 2 vCPUs
LOG="$R/lane_$DIR.log"
L="$R/locks/$NS"
mkdir -p "$L" "$R/extras"
items=()
for SEED in 0 1 2; do for M in E2 E1 E3; do items+=("main $M $SEED main"); done; done
for M in E2 E1 E3; do items+=("xtr $M 0 ledger" "xtr $M 0 depend"); done
for SEED in 0 1 2; do for M in E2 E1 E3; do items+=("xtr $M $SEED gap" "xtr $M $SEED cond" "xtr $M $SEED mia"); done; done
items+=("xtr E1 0 firk" "xtr E3 0 firk")
for SEED in 0 1 2; do
  for M in E2 E1 E3; do items+=("main $M $SEED notype" "main $M $SEED heldout"); done
  items+=("main E1 $SEED noctx")
done
items+=("main E2 0 eps" "main E3 0 eps")
for SEED in 3 4; do for M in E2 E1 E3; do items+=("main $M $SEED main"); done; done

run_item() {
  local kind=$1 M=$2 SEED=$3 V=$4
  if [ "$kind" = main ]; then
    [ -f "$R/$M/$V/seed$SEED/done.json" ] && return 0
    mkdir "$L/main_${M}_${V}_${SEED}" 2>/dev/null || return 0
    echo "--- $(date '+%H:%M:%S') start main $M $V seed $SEED" >> "$LOG"
    python3 -I "$S4/scripts/s5_main.py" "$S4/src" "$S4/data/proc" "$R" "$M" "$SEED" "$V" >> "$LOG" 2>&1
  else
    [ -f "$R/extras/${V}_${M}_seed${SEED}.json" ] && return 0
    [ -f "$R/$M/main/seed$SEED/models/P.pt" ] && [ -f "$R/$M/main/seed$SEED/models/downstream.pkl" ] || return 0
    mkdir "$L/xtr_${M}_${V}_${SEED}" 2>/dev/null || return 0
    echo "--- $(date '+%H:%M:%S') start extras $V $M seed $SEED" >> "$LOG"
    python3 -I "$S4/scripts/s5_extras.py" "$S4/src" "$S4/data/proc" "$R" "$M" "$SEED" "$V" >> "$LOG" 2>&1
  fi
}

n=${#items[@]}
for pass in 1 2; do                      # a second pass picks up extras whose main model appeared meanwhile
  for ((i = 0; i < n; i++)); do
    if [ "$DIR" = reverse ]; then k=$((n - 1 - i)); else k=$i; fi
    run_item ${items[$k]}
  done
done
echo "LANE_DONE $(date '+%H:%M:%S')" >> "$LOG"
