#!/usr/bin/env bash
# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S4: acquire D2 (MemMal-D2024 CSVs), D4 (MOTIF feature files only; never MOTIF.7z) and D3
# (OTRF Security-Datasets, Windows atomic datasets and their metadata) through the git proxy and the raw
# file host. Git LFS objects are never fetched (GIT_LFS_SKIP_SMUDGE=1). Nothing downloaded is executed.
# Usage: bash s4_fetch_d2_d3_d4.sh <raw_dir> <log_dir>
set -eu
RAW="$1"; LOG="$2"
export GIT_LFS_SKIP_SMUDGE=1

# D2 MemMal-D2024: two combined CSV files from the raw file host; record the repository HEAD
mkdir -p "$RAW/d2"
BASE="https://raw.githubusercontent.com/mpasco/MemMal-D2024/main/Benign%20and%20Malware%20Features-CSV%20Files"
curl -sS -L --max-time 300 -o "$RAW/d2/memmal_malware.csv" "$BASE/All%20Malware%20Samples-Combined2006-2021.csv"
curl -sS -L --max-time 300 -o "$RAW/d2/memmal_benign.csv" "$BASE/All%20Benign%20Samples-combined.csv"
curl -sS -L --max-time 60 -o "$RAW/d2/LICENSE" "https://raw.githubusercontent.com/mpasco/MemMal-D2024/main/LICENSE" || true
git ls-remote https://github.com/mpasco/MemMal-D2024 HEAD > "$LOG/d2_head.txt"

# D4 MOTIF: sparse checkout of dataset/ plus licence and readme; LFS pointer stubs only
mkdir -p "$RAW/d4"
if [ ! -d "$RAW/d4/MOTIF" ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/boozallen/MOTIF "$RAW/d4/MOTIF"
fi
git -C "$RAW/d4/MOTIF" sparse-checkout set --no-cone '/dataset/*' '/LICENSE*' '/README*'
git -C "$RAW/d4/MOTIF" rev-parse HEAD > "$LOG/d4_head.txt"

# D3 OTRF Security-Datasets: size the Windows atomic tree first, then check it out with its metadata
mkdir -p "$RAW/d3"
if [ ! -d "$RAW/d3/Security-Datasets" ]; then
  git clone -q --depth 1 --filter=blob:none --no-checkout https://github.com/OTRF/Security-Datasets "$RAW/d3/Security-Datasets"
fi
git -C "$RAW/d3/Security-Datasets" rev-parse HEAD > "$LOG/d3_head.txt"
git -C "$RAW/d3/Security-Datasets" ls-tree -r -l HEAD datasets/atomic/windows \
  | awk '{s+=$4; n+=1} END {printf "D3 datasets/atomic/windows: %d files, %.3f GB\n", n, s/1e9}' | tee "$LOG/d3_size.txt"
git -C "$RAW/d3/Security-Datasets" sparse-checkout set --no-cone '/datasets/atomic/windows/**' '/datasets/atomic/_metadata/**' '/LICENSE*' '/README*'
git -C "$RAW/d3/Security-Datasets" checkout -q
echo "D2, D3 and D4 acquired"
