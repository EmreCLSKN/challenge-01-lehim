"""İkili sınıflandırma metrikleri (pozitif sınıf: "supheli"). Yalnızca numpy kullanır."""
from __future__ import annotations

import numpy as np


def karisiklik(gercek: list[int], tahmin: list[int]) -> dict[str, int]:
    g, t = np.asarray(gercek), np.asarray(tahmin)
    return {"dp": int(((g == 1) & (t == 1)).sum()), "yp": int(((g == 0) & (t == 1)).sum()),
            "dn": int(((g == 0) & (t == 0)).sum()), "yn": int(((g == 1) & (t == 0)).sum())}


def _bol(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def f_beta(kesinlik: float, duyarlilik: float, beta: float) -> float:
    b2 = beta * beta
    return _bol((1 + b2) * kesinlik * duyarlilik, b2 * kesinlik + duyarlilik)


def roc_auc(gercek: list[int], skor: list[float]) -> float:
    """Mann-Whitney U ile ROC AUC (eşitlikler yarım sayılır)."""
    g, s = np.asarray(gercek), np.asarray(skor, dtype=float)
    poz, neg = s[g == 1], s[g == 0]
    if len(poz) == 0 or len(neg) == 0:
        return float("nan")
    buyuk = (poz[:, None] > neg[None, :]).sum() + 0.5 * (poz[:, None] == neg[None, :]).sum()
    return float(buyuk / (len(poz) * len(neg)))


def hesapla(gercek: list[int], tahmin: list[int], skor: list[float]) -> dict[str, float]:
    k = karisiklik(gercek, tahmin)
    kesinlik = _bol(k["dp"], k["dp"] + k["yp"])
    duyarlilik = _bol(k["dp"], k["dp"] + k["yn"])        # yakalama oranı (recall)
    ozgulluk = _bol(k["dn"], k["dn"] + k["yp"])
    n = sum(k.values())
    return {
        "f2": f_beta(kesinlik, duyarlilik, 2.0),
        "duyarlilik": duyarlilik,
        "kesinlik": kesinlik,
        "f1": f_beta(kesinlik, duyarlilik, 1.0),
        "dogruluk": _bol(k["dp"] + k["dn"], n),
        "dengeli_dogruluk": (duyarlilik + ozgulluk) / 2,
        "yanlis_ret_orani": _bol(k["yp"], k["yp"] + k["dn"]),
        "kacirma_orani": _bol(k["yn"], k["yn"] + k["dp"]),
        "roc_auc": roc_auc(gercek, skor),
        **{f"sayi_{ad}": float(deger) for ad, deger in k.items()},
    }
