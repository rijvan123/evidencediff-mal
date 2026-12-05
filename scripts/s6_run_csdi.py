# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
#
# Stage S6: run CSDI from its original code (third_party/csdi: CSDI_base and diff_CSDI unchanged) on the S5 training
# evidence of one modality and seed, then impute the selected S5 test settings with K = 10 samples.
#   E2: every memory record is one sample with K = 55 features and L = 1 time point (feature attention only).
#   E1: the windows of each incident, in time order, are cut into chunks of L = 8 consecutive windows, so that CSDI's
#       temporal attention sees neighbouring windows, as EvidenceDiff-Mal does; time points are window offsets.
# Training follows CSDI's utils.train (Adam, lr 1e-3, weight decay 1e-6, learning rate x0.1 at 75% and 90% of
# training, batch size 16) with the "mix" target strategy (random and historical patterns), counted in iterations.
# Never-acquired E1 cells are not observed values (observed_mask = 0) and are clamped in the evaluation.
# Usage: python3 -I s6_run_csdi.py <inputs_dir> <out_dir> <proc_dir> <E1|E2> <seed> <iterations> <settings_csv|all>
#        [channels] [layers]
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent / "third_party" / "csdi"))
from main_model import CSDI_base  # noqa: E402

torch.set_num_threads(int(os.environ.get("EDM_THREADS", "2")))
inp, out, proc, MOD, SEED, ITERS = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
SEL = sys.argv[7]
CH = int(sys.argv[8]) if len(sys.argv) > 8 else 64
LAY = int(sys.argv[9]) if len(sys.argv) > 9 else 4
Lw = 8 if MOD == "E1" else 1
out.mkdir(parents=True, exist_ok=True)
log = lambda *a: print(f"[CSDI {MOD} s{SEED} {time.strftime('%H:%M:%S')}]", *a, flush=True)
torch.manual_seed(SEED)
np.random.seed(SEED)


class CSDI_Evidence(CSDI_base):
    """Data adapter in the form of CSDI_Physio.process_data: batch tensors are (B, L, K) and are permuted to (B, K, L)."""

    def __init__(self, config, device, target_dim):
        super(CSDI_Evidence, self).__init__(target_dim, config, device)

    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float().permute(0, 2, 1)
        observed_mask = batch["observed_mask"].to(self.device).float().permute(0, 2, 1)
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float().permute(0, 2, 1)
        cut_length = torch.zeros(len(observed_data)).long().to(self.device)
        for_pattern_mask = observed_mask
        return observed_data, observed_mask, observed_tp, gt_mask, for_pattern_mask, cut_length


config = {"train": {"epochs": None, "batch_size": 16, "lr": 1.0e-3},
          "diffusion": {"layers": LAY, "channels": CH, "nheads": 8, "diffusion_embedding_dim": 128, "beta_start": 0.0001,
                        "beta_end": 0.5, "num_steps": 50, "schedule": "quad", "is_linear": False},
          "model": {"is_unconditional": 0, "timeemb": 128, "featureemb": 16, "target_strategy": "mix"}}


def chunks_of(rows_inc, rows_win, rows_idx):
    """Chunks of up to Lw consecutive windows of one incident: list of (index array, time-point array)."""
    order = np.lexsort((rows_win, rows_inc))
    res = []
    for k in np.unique(rows_inc):
        o = order[rows_inc[order] == k]
        for b in range(0, len(o), Lw):
            sel = o[b:b + Lw]
            w = rows_win[sel]
            res.append((rows_idx[sel], (w - w[0]).astype(np.float32)))
    return res


def pack(Z, M, C, groups):
    """Tensors (n_chunks, Lw, K) for data, observed mask and conditioning mask; padding positions are unobserved."""
    n, d = len(groups), Z.shape[1]
    od, om, gm = np.zeros((n, Lw, d), np.float32), np.zeros((n, Lw, d), np.float32), np.zeros((n, Lw, d), np.float32)
    tp = np.zeros((n, Lw), np.float32)
    for i, (ix, t) in enumerate(groups):
        od[i, :len(ix)], om[i, :len(ix)], gm[i, :len(ix)] = Z[ix], M[ix], C[ix]
        tp[i, :len(ix)] = np.minimum(t, 63)
        if len(ix) < Lw:
            tp[i, len(ix):] = tp[i, len(ix) - 1] + 1 + np.arange(Lw - len(ix))
    return od, om, gm, tp


tr = np.load(inp / "train.npz")
Ztr, Mtr = np.where(tr["m"], tr["z"], 0.0).astype(np.float32), tr["m"].astype(np.float32)
d = Ztr.shape[1]
if MOD == "E1":
    e1 = np.load(proc / "e1_dataset.npz")
    inc_all, win_all = e1["inc"], e1["win"]
    rows = tr["rows"]
    n_sets = int(len(rows) // len(np.unique(rows)))
    set_id = np.repeat(np.arange(n_sets), len(rows) // n_sets)
    groups_tr = chunks_of(inc_all[rows] * 100 + set_id, win_all[rows], np.arange(len(rows)))   # chunks never cross pool sets
else:
    groups_tr = [(np.array([i]), np.zeros(1, np.float32)) for i in range(len(Ztr))]
od, om, _, tp = pack(Ztr, Mtr, Mtr, groups_tr)
model = CSDI_Evidence(config, "cpu", d)
n_params = int(sum(p.numel() for p in model.parameters()))
mfile = out / "model.pth"
if mfile.exists():
    model.load_state_dict(torch.load(mfile))
    train_s = json.loads((out / "train.json").read_text())["train_s"]
    log("model loaded")
else:
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(0.75 * ITERS), int(0.9 * ITERS)], gamma=0.1)
    rng = np.random.default_rng([SEED, 7])
    t0, avg = time.time(), 0.0
    model.train()
    for it in range(ITERS):
        b = rng.integers(0, len(od), 16)
        batch = {"observed_data": torch.from_numpy(od[b]), "observed_mask": torch.from_numpy(om[b]),
                 "timepoints": torch.from_numpy(tp[b]), "gt_mask": torch.from_numpy(om[b])}
        opt.zero_grad()
        loss = model(batch)
        loss.backward()
        opt.step()
        sched.step()                                   # iteration-based version of the epoch milestones
        avg += loss.item()
        if (it + 1) % 1000 == 0:
            log(f"it {it + 1}/{ITERS} loss {avg / 1000:.4f} ({time.time() - t0:.0f}s)")
            avg = 0.0
    train_s = time.time() - t0
    torch.save(model.state_dict(), mfile)
    (out / "train.json").write_text(json.dumps({"train_s": round(train_s, 1)}))
model.eval()
nat = np.load(inp / "scaling.npz")["nat_test"]
keys = sorted(q.stem for q in inp.glob("[0-9][0-9]_*.npz"))
if SEL != "all":
    keys = [k for k in keys if k in SEL.split(",")]
groups_te = None
imp_s = {}
for k in keys:
    if (out / f"{k}.npy").exists():
        continue
    s = np.load(inp / f"{k}.npz")
    C = (s["obs"] & nat).astype(np.float32)
    Mte = nat.astype(np.float32)
    Zte = np.where(C > 0, s["xz"], 0.0).astype(np.float32)
    if groups_te is None:
        if MOD == "E1":
            te = np.load(inp / "test_index.npz")
            groups_te = chunks_of(te["inc"], te["win"], np.arange(len(Zte)))
        else:
            groups_te = [(np.array([i]), np.zeros(1, np.float32)) for i in range(len(Zte))]
    t1 = time.time()
    d_, m_, c_, t_ = pack(Zte, Mte, C, groups_te)
    res = np.zeros((10,) + Zte.shape, np.float32)
    bs = 256 if MOD == "E2" else 64
    with torch.no_grad():
        for b in range(0, len(d_), bs):
            batch = {"observed_data": torch.from_numpy(d_[b:b + bs]), "observed_mask": torch.from_numpy(m_[b:b + bs]),
                     "timepoints": torch.from_numpy(t_[b:b + bs]), "gt_mask": torch.from_numpy(c_[b:b + bs])}
            smp, *_ = model.evaluate(batch, 10)                      # (B, n_samples, K, L)
            smp = smp.permute(1, 0, 3, 2).numpy()                    # (n_samples, B, L, K)
            for j, (ix, _) in enumerate(groups_te[b:b + bs]):
                res[:, ix] = smp[:, j, :len(ix)]
    np.save(out / f"{k}.npy", np.where(C[None] > 0, Zte[None], res).astype(np.float32))
    imp_s[k] = round(time.time() - t1, 1)
    log(k, f"imputed in {imp_s[k]}s")
info_f = out / "info.json"
old = json.loads(info_f.read_text()) if info_f.exists() else {}
old.update({"train_s": round(train_s, 1), "iterations": ITERS, "batch_size": 16, "channels": CH, "layers": LAY,
            "L_window_chunk": Lw, "n_params": n_params, "train_samples": int(len(od)), "target_strategy": "mix",
            "num_steps": 50, "n_samples": 10, "impute_s": {**old.get("impute_s", {}), **imp_s}})
info_f.write_text(json.dumps(old, indent=1))
log("done", len(keys), "settings")
