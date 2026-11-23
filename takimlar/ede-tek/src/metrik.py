"""AUROC; yalnızca numpy (training/metrik.py ile aynı hesap)."""
import numpy as np


def auroc(etiket, skor):
    """ROC eğrisi altındaki alan (Mann-Whitney U, eşit skorlara ortalama sıra)."""
    etiket = np.asarray(etiket).astype(bool).ravel()
    skor = np.asarray(skor, dtype=np.float64).ravel()
    n_poz = int(etiket.sum())
    n_neg = etiket.size - n_poz
    if n_poz == 0 or n_neg == 0:
        return float('nan')
    sira = np.argsort(skor, kind='mergesort')
    s = skor[sira]
    rank = np.empty(s.size, dtype=np.float64)
    sinir = np.r_[0, np.flatnonzero(np.diff(s)) + 1, s.size]
    for bas, son in zip(sinir[:-1], sinir[1:]):
        rank[bas:son] = (bas + son + 1) / 2.0
    r = np.empty_like(rank)
    r[sira] = rank
    return float((r[etiket].sum() - n_poz * (n_poz + 1) / 2.0) / (n_poz * n_neg))
