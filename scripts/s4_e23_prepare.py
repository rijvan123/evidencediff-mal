# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S4: prepare E2 (D2 MemMal-D2024) and E3 (D4 MOTIF feature vectors).
# E2: clean column names and month strings, parse category, family and sample hash, drop exact duplicate feature
#     rows before splitting, group the 55 features by Volatility plugin, temporal split on malware year
#     (train <= 2018, test 2019-2021); benign records carry no year or sample identifier, so they are split at
#     random in the same proportion (stated as a limitation).
# E3: EMBER v2 vectors grouped by feature family; temporal split on the threat-report date (80% earliest for
#     training); families unseen in training form the open-set test part.
# Usage: python3 -I s4_e23_prepare.py <raw_dir> <out_dir>
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(20261128)

# ---------------- E2 ----------------
mal = pd.read_csv(raw / "d2/memmal_malware.csv")
ben = pd.read_csv(raw / "d2/memmal_benign.csv")
df = pd.concat([mal, ben], ignore_index=True)
df.columns = [c.strip() for c in df.columns]
meta_cols = ["Category", "Year", "Month", "Class"]
feat = [c for c in df.columns if c not in meta_cols]
plugins = ["pslist", "dlllist", "handles", "ldrmodules", "malfind", "psxview", "modules", "svcscan", "callbacks"]
group = [next(p for p in plugins if c.lower().startswith(p)) for c in feat]
months = {m[:3].lower(): i + 1 for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July",
                                                         "August", "September", "October", "November", "December"])}
fix = {"arp": "apr", "msy": "may"}                                    # typos found in the month strings
mon = df["Month"].fillna("").astype(str).str.strip().str[:3].str.lower().map(lambda m: months.get(fix.get(m, m), 0))
is_mal = (df["Class"].astype(str).str.strip().str.lower() == "malware").to_numpy()
parts = df["Category"].astype(str).str.split("-")
category = np.where(is_mal, parts.str[0], "Benign")
family = np.where(is_mal, parts.str[1].fillna(""), "Benign")
sample = np.where(is_mal, parts.str[2].fillna(""), "")
year = pd.to_numeric(df["Year"], errors="coerce").fillna(-1).astype(int).to_numpy()
X2 = df[feat].to_numpy(dtype=np.float64)
dup = pd.DataFrame(X2).duplicated(keep="first").to_numpy()
dup_by_class = {"benign": int((dup & ~is_mal).sum()), "malicious": int((dup & is_mal).sum())}
keep = ~dup
split = np.full(len(df), "train", dtype=object)
split[is_mal & (year >= 2019)] = "test"
ben_idx = np.where(~is_mal & keep)[0]
mal_test_share = (is_mal & keep & (year >= 2019)).sum() / max(1, (is_mal & keep).sum())
split[rng.choice(ben_idx, size=int(round(mal_test_share * len(ben_idx))), replace=False)] = "test"
# a sample hash must not straddle the split (group-aware); assign every snapshot of a sample to its first split
first = {}
for i in np.where(is_mal & keep)[0]:
    first.setdefault(sample[i], split[i])
    split[i] = first[sample[i]]
np.savez_compressed(out / "e2_dataset.npz", X=X2[keep].astype(np.float32), is_mal=is_mal[keep], year=year[keep],
                    month=mon.to_numpy()[keep], split=split[keep].astype(str), category=category[keep].astype(str),
                    family=family[keep].astype(str), sample=sample[keep].astype(str))
e2 = {"features": feat, "groups": group, "group_sizes": dict(Counter(group)), "n_raw": int(len(df)),
      "duplicates_dropped": dup_by_class, "n": int(keep.sum()),
      "counts": {s: {"benign": int(((split == s) & ~is_mal & keep).sum()), "malicious": int(((split == s) & is_mal & keep).sum())}
                 for s in ("train", "test")},
      "malware_years": dict(sorted(Counter(year[is_mal & keep].tolist()).items())),
      "categories": dict(Counter(category[is_mal & keep].tolist())), "families": len(set(family[is_mal & keep]))}

# ---------------- E3 ----------------
d4 = raw / "d4/MOTIF/dataset"
X3 = np.fromfile(d4 / "X_train.dat", dtype=np.float32).reshape(-1, 2381)
y3 = np.fromfile(d4 / "y_train.dat", dtype=np.float32 if (d4 / "y_train.dat").stat().st_size == 4 * len(X3) else np.int32)
recs = [json.loads(line) for line in open(d4 / "motif_dataset.jsonl")]
dates = pd.to_datetime([r.get("report_date") for r in recs], errors="coerce")
fam3 = np.asarray(y3).astype(np.int64).astype(str)                     # integer family labels of the dataset
cut = dates.dropna().sort_values()[int(0.8 * dates.notna().sum())]
split3 = np.where(dates <= cut, "train", "test")
seen = set(fam3[split3 == "train"])
open_set = np.array([s == "test" and f not in seen for s, f in zip(split3, fam3)])
groups3 = (["histogram"] * 256 + ["byteentropy"] * 256 + ["strings"] * 104 + ["general"] * 10 + ["header"] * 62 +
           ["section"] * 255 + ["imports"] * 1280 + ["exports"] * 128 + ["datadirectories"] * 30)
np.savez_compressed(out / "e3_dataset.npz", X=X3, y=np.asarray(y3).astype(np.int64), family=fam3, split=split3,
                    open_set=open_set, report_date=np.array([str(d.date()) if pd.notna(d) else "" for d in dates]))
e3 = {"n": int(len(X3)), "d": int(X3.shape[1]), "groups": dict(Counter(groups3)), "families": int(len(set(fam3))),
      "split_cut_report_date": str(cut.date()), "counts": {s: int((split3 == s).sum()) for s in ("train", "test")},
      "open_set_test": int(open_set.sum()), "report_date_range": [str(dates.min().date()), str(dates.max().date())],
      "families_with_ge5_train": int(sum(1 for f, n in Counter(fam3[split3 == "train"]).items() if n >= 5))}
(out / "e23_meta.json").write_text(json.dumps({"E2": e2, "E3": e3}, indent=1, default=str))
print("E2:", e2["n_raw"], "raw ->", e2["n"], "after dropping duplicates", e2["duplicates_dropped"], "| groups", e2["group_sizes"])
print("E2 split:", e2["counts"], "| years", e2["malware_years"])
print("E3:", e3["n"], "x", e3["d"], "| families", e3["families"], "| cut", e3["split_cut_report_date"], "| split", e3["counts"],
      "| open-set test", e3["open_set_test"], "| families >=5 in train", e3["families_with_ge5_train"])
