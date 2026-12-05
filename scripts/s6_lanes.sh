#!/bin/bash
# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S6 work lanes (one thread each, run side by side on the 2 vCPUs). Every step is resumable.
#   lane gm : inputs for seeds 1-2; GAIN (E1, E2, E3) and MIWAE (E1, E2, E3) on seeds 0-2
#   lane cs : CSDI (E2 then E1) on seed 0, the 50% settings
# Usage: bash s6_lanes.sh <s4_dir> <gm|cs> <tf_python>
S4=$1; LANE=$2; TFPY=$3
cd "$S4" || exit 1
export EDM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE TF_CPP_MIN_LOG_LEVEL=2
R=runs_s6
if [ "$LANE" = gm ]; then
  for S in 1 2; do for M in E1 E2 E3; do python3 -I scripts/s6_prep.py src data/proc runs $R $M $S; done; done
  for M in E2 E1; do for S in 0 1 2; do
    "$TFPY" -I scripts/s6_run_gain.py $R/$M/seed$S/inputs $R/$M/seed$S/imp_GAIN $S 10000 1 2>&1 | grep -v -i "warn\|deprecat\|non-resource\|oneDNN\|instructions"
  done; done
  for M in E2 E1 E3; do for S in 0 1 2; do
    EP=$([ $M = E2 ] && echo 4 || ([ $M = E1 ] && echo 5 || echo 10))
    python3 -I scripts/s6_run_miwae.py $R/$M/seed$S/inputs $R/$M/seed$S/imp_MIWAE $S $EP 500
  done; done
  for S in 0 1 2; do
    "$TFPY" -I scripts/s6_run_gain.py $R/E3/seed$S/inputs $R/E3/seed$S/imp_GAIN $S 2000 1 2>&1 | grep -v -i "warn\|deprecat\|non-resource\|oneDNN\|instructions"
  done
  echo "LANE gm FINISHED $(date +%T)"
fi
if [ "$LANE" = cs ]; then
  E2SET=$(ls $R/E2/seed0/inputs | grep -E '@0\.5\.npz$' | sed 's/\.npz$//' | paste -sd, -)
  python3 -I scripts/s6_run_csdi.py $R/E2/seed0/inputs $R/E2/seed0/imp_CSDI data/proc E2 0 20000 "$E2SET" 32 2 2>&1 | grep -v "Warning\|return nn"
  E1SET=$(ls $R/E1/seed0/inputs | grep -E '@0\.5\.npz$' | sed 's/\.npz$//' | paste -sd, -)
  python3 -I scripts/s6_run_csdi.py $R/E1/seed0/inputs $R/E1/seed0/imp_CSDI data/proc E1 0 10000 "$E1SET" 32 2 2>&1 | grep -v "Warning\|return nn"
  echo "LANE cs FINISHED $(date +%T)"
fi
