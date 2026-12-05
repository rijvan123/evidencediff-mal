# Project : EvidenceDiff-Mal: Diffusion-Based Generative Forensic Reconstruction for Incomplete and Anti-Forensic Malware Evidence
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/evidencediff-mal
# Archive : https://doi.org/10.5281/zenodo.24864945
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Fixed downstream detectors. They are trained once on complete training-period evidence and are identical for
every reconstruction method; only the native missing-value baseline (R0) is trained on degraded evidence.
E1: one-vs-rest tactic detectors on windows, incident score = mean window probability.
E2: benign versus malicious detector.  E3: closed-set family attribution (multinomial logistic regression)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve


def _lgbm(seed, n=200):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=n, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                              n_jobs=2, verbose=-1)


def tpr_at_fpr(y, s, fpr_max):
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= fpr_max
    return float(tpr[ok].max()) if ok.any() else 0.0


class E2Detector:
    def __init__(self, seed=0):
        self.m = _lgbm(seed)

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def proba(self, X):
        return self.m.predict_proba(X)[:, 1]

    @staticmethod
    def metrics(y, s):
        return {"roc_auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s)),
                "tpr_at_fpr_1pct": tpr_at_fpr(y, s, 0.01)}


class NativeNaN:
    """R0: gradient-boosted trees on degraded evidence with native NaN handling plus missing indicators."""

    def __init__(self, seed=0):
        self.m = _lgbm(seed)

    @staticmethod
    def _f(Xd):
        return np.concatenate([Xd, np.isnan(Xd).astype(np.float32)], 1)

    def fit(self, Xd, y):
        self.m.fit(self._f(Xd), y)
        return self

    def proba(self, Xd):
        return self.m.predict_proba(self._f(Xd))[:, 1]


class E1Detector:
    def __init__(self, tactics, seed=0):
        self.tactics = tactics
        self.ms = [_lgbm(seed, n=150) for _ in tactics]

    def fit(self, X, Y_rows):
        self.ok = []
        for j, m in enumerate(self.ms):
            y = Y_rows[:, j]
            self.ok.append(0 < y.sum() < len(y))
            if self.ok[-1]:
                m.fit(X, y)
        return self

    def proba(self, X):
        return np.stack([m.predict_proba(X)[:, 1] if ok else np.zeros(len(X)) for m, ok in zip(self.ms, self.ok)], 1)

    @staticmethod
    def incident_scores(P, inc):
        u = np.unique(inc)
        return u, np.stack([P[inc == k].mean(0) for k in u])

    @staticmethod
    def metrics(Y_inc, S_inc):
        aucs = [roc_auc_score(Y_inc[:, j], S_inc[:, j]) for j in range(Y_inc.shape[1]) if 0 < Y_inc[:, j].sum() < len(Y_inc)]
        return {"macro_roc_auc": float(np.mean(aucs)) if aucs else float("nan"), "n_tactics_scored": len(aucs)}


class E3Detector:
    def __init__(self, seed=0):
        self.m = LogisticRegression(max_iter=300, C=0.5)

    def fit(self, Z, fam):
        self.m.fit(Z, fam)
        return self

    def proba(self, Z):
        return self.m.predict_proba(Z)

    def metrics(self, fam, P):
        pred = self.m.classes_[P.argmax(1)]
        return {"accuracy": float((pred == fam).mean()), "macro_f1": float(f1_score(fam, pred, average="macro"))}
