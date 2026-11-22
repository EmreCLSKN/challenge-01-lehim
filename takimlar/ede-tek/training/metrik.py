"""Anomali tespiti metrikleri; yalnızca numpy (kartta da aynı kod çalışır)."""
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
    # eşit skorlu grupların ortalama sırası
    sinir = np.r_[0, np.flatnonzero(np.diff(s)) + 1, s.size]
    for bas, son in zip(sinir[:-1], sinir[1:]):
        rank[bas:son] = (bas + son + 1) / 2.0
    r = np.empty_like(rank)
    r[sira] = rank
    return float((r[etiket].sum() - n_poz * (n_poz + 1) / 2.0) / (n_poz * n_neg))


def haritayi_buyut(harita, boyut=256, dolgu=4):
    """56x56 haritayı EfficientAD gibi 4 piksel sıfır dolgu + bilinear (align_corners=False) ile büyütür.
    torch.nn.functional.interpolate(..., mode='bilinear') ile aynı sonucu verir; torch gerektirmez."""
    h = np.pad(np.asarray(harita, dtype=np.float32), dolgu)
    n = h.shape[0]
    olcek = n / boyut
    k = (np.arange(boyut) + 0.5) * olcek - 0.5
    k = np.clip(k, 0, n - 1)
    k0 = np.floor(k).astype(int)
    k1 = np.minimum(k0 + 1, n - 1)
    w = (k - k0).astype(np.float32)
    satir = h[k0] * (1 - w)[:, None] + h[k1] * w[:, None]
    return satir[:, k0] * (1 - w)[None, :] + satir[:, k1] * w[None, :]


def degerlendir(haritalar, maskeler):
    """haritalar, maskeler: (N, H, W). Görüntü skoru = haritanın en büyük değeri."""
    haritalar = np.asarray(haritalar, dtype=np.float32)
    maskeler = np.asarray(maskeler) > 0
    goruntu_etiket = maskeler.reshape(len(maskeler), -1).any(axis=1)
    goruntu_skor = haritalar.reshape(len(haritalar), -1).max(axis=1)
    return {
        'goruntu_auroc': auroc(goruntu_etiket, goruntu_skor),
        'piksel_auroc': auroc(maskeler, haritalar),
    }
