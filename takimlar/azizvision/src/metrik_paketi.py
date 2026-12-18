"""AzizVision durust metrik paketi: taban yontemler, bootstrap %95 guven araligi, rejim kirilimi.

Birincil metrigi (``degerlendir.py`` / ``sonuc.json``) DEGISTIRMEZ; ayni pencerelerde ek rapor uretir.

- Yontemler: son kare tutma (zero_vel), sabit hiz (CV), sabit ivme (CA), Singer Kalman,
  yalniz DCT-MLP (ml_only) ve AzizVision hibrit.
- Guven araligi: iz bazli kume bootstrap (ayni yayanin ortusen pencereleri bagimsiz sayilmaz).
- Eslesmis fark: hibrit - Kalman farkinin %95 araligi 0'i iceriyorsa "ayirt edilemez" yazilir.
- Rejimler (gercek kok hareketinden, govde boyu/sn): duran, yuruyen, donen, kalkan, duruyor (durma).

Kullanim (repo kokunden):
    python3 takimlar/azizvision/src/metrik_paketi.py --test-seti takimlar/azizvision/test-seti \\
        --model-dir takimlar/azizvision/model --cikti takimlar/azizvision/docs/METRIK_PAKETI
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from ongoru import PozOngorucu

UFUKLAR = {"0.5s": 9, "1.0s": 19, "2.0s": 39}
YONTEMLER = ("son_kare", "sabit_hiz", "sabit_ivme", "kalman", "ml_only", "hibrit")
YONTEM_AD = {
    "son_kare": "Son kare tutma",
    "sabit_hiz": "Sabit hiz (CV)",
    "sabit_ivme": "Sabit ivme (CA)",
    "kalman": "Singer Kalman",
    "ml_only": "Yalniz DCT-MLP",
    "hibrit": "AzizVision hibrit",
}
REJIMLER = ("duran", "yuruyen", "donen", "kalkan", "duruyor")
REJIM_AD = {
    "duran": "Duran (gecmis ve gelecek hareketsiz)",
    "yuruyen": "Yuruyen (yon sabit)",
    "donen": "Donen (yon degisimi > 30 derece)",
    "kalkan": "Kalkan (duruyordu, harekete geciyor)",
    "duruyor": "Durma (yuruyordu, duruyor)",
}


def _kok(p: np.ndarray) -> np.ndarray:
    return 0.5 * (p[..., 11, :] + p[..., 12, :])


def _olcek(gecmis: np.ndarray) -> float:
    kok = _kok(gecmis)
    omuz = 0.5 * (gecmis[:, 5, :] + gecmis[:, 6, :])
    return float(max(np.median(np.linalg.norm(omuz - kok, axis=-1)), 1e-6))


def sabit_hiz(gecmis: np.ndarray, N: int, k: int = 5) -> np.ndarray:
    """Son poz sabit; kok son k karenin ortalama hiziyla dogrusal ilerler."""
    kok = _kok(gecmis)
    v = (kok[-1] - kok[-1 - k]) / float(k)
    adim = np.arange(1, N + 1, dtype=np.float32)[:, None]
    return gecmis[-1][None] + (adim * v)[:, None, :]


def sabit_ivme(gecmis: np.ndarray, N: int, k: int = 10) -> np.ndarray:
    """Son poz sabit; kok son k kareye ikinci derece polinom uydurularak ilerler."""
    kok = _kok(gecmis)[-k:].astype(np.float64)
    t = np.arange(-k + 1, 1, dtype=np.float64)
    t_g = np.arange(1, N + 1, dtype=np.float64)
    kok_g = np.stack([np.polyval(np.polyfit(t, kok[:, e], 2), t_g) for e in range(2)], axis=1)
    return (gecmis[-1][None] + (kok_g - kok[-1])[:, None, :]).astype(np.float32)


def rejim(gecmis: np.ndarray, gelecek: np.ndarray, fps: float, olcek: float, esik: float = 0.5) -> str:
    """Gercek kok hareketinden rejim (govde boyu/sn). Gelecek icin ilk 1 sn kullanilir."""
    kg, kf = _kok(gecmis), _kok(gelecek[: int(round(fps))])
    v_g = (kg[-1] - kg[-10]) * fps / 9.0 / olcek
    v_f = (kf[-1] - kg[-1]) * fps / float(len(kf)) / olcek
    hg, hf = float(np.hypot(*v_g)), float(np.hypot(*v_f))
    if hg < esik and hf < esik:
        return "duran"
    if hg < esik <= hf:
        return "kalkan"
    if hf < esik <= hg:
        return "duruyor"
    cos = float(np.dot(v_g, v_f) / max(hg * hf, 1e-9))
    return "donen" if math.degrees(math.acos(max(-1.0, min(1.0, cos)))) > 30.0 else "yuruyen"


def pencereler(test_seti: Path, T: int = 20, N: int = 40, adim: int = 5):
    """degerlendir.py ile ayni pencereler: (kaynak, iz_anahtari, gecmis, gelecek)."""
    for d in sorted((test_seti / "diziler").glob("dizi_*")):
        veri = json.loads((d / "etiketler.json").read_text(encoding="utf-8"))
        kaynak = str(veri.get("kaynak", "sentetik"))
        izler: Dict[int, Dict[int, np.ndarray]] = {}
        for k_idx, k in enumerate(veri.get("kareler", [])):
            for y in k.get("yayalar", []):
                izler.setdefault(int(y["id"]), {})[k_idx] = np.asarray(y["eklemler"], dtype=np.float32)
        for yid, harita in izler.items():
            sk = sorted(harita)
            for bas in range(0, len(sk) - (T + N) + 1, adim):
                pk = sk[bas : bas + T + N]
                if pk[-1] - pk[0] != T + N - 1:
                    continue
                dizi = np.stack([harita[i] for i in pk])
                yield kaynak, f"{d.name}/{yid}", dizi[:T], dizi[T:]


def bootstrap(degerler: np.ndarray, kume: np.ndarray, B: int = 2000, tohum: int = 0) -> Tuple[float, float, float]:
    """Kume (iz) bazli bootstrap: (ortalama, %2.5, %97.5)."""
    if len(degerler) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(tohum)
    etiketler, ters = np.unique(kume, return_inverse=True)
    toplam = np.bincount(ters, weights=degerler)
    sayi = np.bincount(ters).astype(np.float64)
    secim = rng.integers(0, len(etiketler), size=(B, len(etiketler)))
    ort = toplam[secim].sum(axis=1) / sayi[secim].sum(axis=1)
    return float(degerler.mean()), float(np.percentile(ort, 2.5)), float(np.percentile(ort, 97.5))


def hesapla(test_seti: Path, ongorucu: PozOngorucu, B: int = 2000) -> Dict[str, object]:
    meta_yolu = test_seti / "meta.json"
    fps = float(json.loads(meta_yolu.read_text(encoding="utf-8")).get("fps", 20.0)) if meta_yolu.is_file() else 20.0
    N = ongorucu.N
    kayit: List[Dict[str, object]] = []
    for kaynak, iz, gecmis, gelecek in pencereler(test_seti, T=ongorucu.T, N=N):
        olcek = _olcek(gecmis)
        tahmin = {
            "son_kare": ongorucu.ongor(gecmis, mod="zero_vel", fps=fps)[0],
            "sabit_hiz": sabit_hiz(gecmis, N),
            "sabit_ivme": sabit_ivme(gecmis, N),
            "kalman": ongorucu.ongor(gecmis, mod="kalman", fps=fps)[0],
            "ml_only": ongorucu.ongor(gecmis, mod="ml_only", fps=fps)[0],
            "hibrit": ongorucu.ongor(gecmis, mod="hibrit", fps=fps)[0],
        }
        hata = {
            y: {u: float(np.linalg.norm(p[i] - gelecek[i], axis=-1).mean() / olcek) for u, i in UFUKLAR.items()}
            for y, p in tahmin.items()
        }
        kayit.append({"kaynak": kaynak, "iz": iz, "rejim": rejim(gecmis, gelecek, fps, olcek), "hata": hata})

    def _ozet(alt: List[Dict[str, object]]) -> Dict[str, object]:
        kume = np.array([r["iz"] for r in alt])
        out: Dict[str, object] = {"pencere": len(alt), "iz": int(len(set(kume.tolist())))}
        for u in UFUKLAR:
            out[u] = {}
            for y in YONTEMLER:
                v = np.array([r["hata"][y][u] for r in alt])
                out[u][y] = bootstrap(v, kume, B)
            fark = np.array([r["hata"]["hibrit"][u] - r["hata"]["kalman"][u] for r in alt])
            out[u]["hibrit_eksi_kalman"] = bootstrap(fark, kume, B)
        return out

    sonuc: Dict[str, object] = {"fps": fps, "B": B, "saglayici": ongorucu.aktif_saglayici, "tum": _ozet(kayit)}
    sonuc["kaynak"] = {k: _ozet([r for r in kayit if r["kaynak"] == k]) for k in sorted({r["kaynak"] for r in kayit})}
    sonuc["rejim"] = {g: _ozet([r for r in kayit if r["rejim"] == g]) for g in REJIMLER if any(r["rejim"] == g for r in kayit)}
    return sonuc


def _hucre(t: Tuple[float, float, float]) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def _fark_yorum(t: Tuple[float, float, float]) -> str:
    if t[2] < 0:
        return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}] hibrit daha iyi"
    if t[1] > 0:
        return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}] Kalman daha iyi"
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}] ayirt edilemez"


def markdown(s: Dict[str, object]) -> str:
    L: List[str] = []
    L.append("# AzizVision metrik paketi\n")
    L.append(
        f"Otomatik uretildi: `src/metrik_paketi.py` (saglayici `{s['saglayici']}`, {s['fps']:.0f} FPS, "
        f"iz bazli kume bootstrap B={s['B']}). Degerler N-MPJPE (govde boyuna gore normalize ortalama "
        "eklem hatasi, dusuk daha iyi); koseli parantez %95 guven araligi. Pencereler `degerlendir.py` "
        "ile aynidir (20 kare gecmis, 40 kare gelecek, 5 kare adim).\n"
    )
    t = s["tum"]
    L.append(f"## Tum test seti ({t['pencere']} pencere, {t['iz']} yaya izi)\n")
    L.append("| Yontem | @0.5 s | @1.0 s | @2.0 s |")
    L.append("|---|---:|---:|---:|")
    for y in YONTEMLER:
        L.append(f"| {YONTEM_AD[y]} | " + " | ".join(_hucre(t[u][y]) for u in UFUKLAR) + " |")
    L.append("| **Hibrit - Kalman (eslesmis)** | " + " | ".join(_fark_yorum(t[u]["hibrit_eksi_kalman"]) for u in UFUKLAR) + " |\n")
    L.append("## Kaynak kirilimi (@1.0 s)\n")
    L.append("| Kaynak | Pencere / iz | Son kare | Sabit hiz | Kalman | Hibrit | Hibrit - Kalman |")
    L.append("|---|---:|---:|---:|---:|---:|---|")
    for k, o in s["kaynak"].items():
        L.append(
            f"| {k} | {o['pencere']} / {o['iz']} | {_hucre(o['1.0s']['son_kare'])} | {_hucre(o['1.0s']['sabit_hiz'])} | "
            f"{_hucre(o['1.0s']['kalman'])} | {_hucre(o['1.0s']['hibrit'])} | {_fark_yorum(o['1.0s']['hibrit_eksi_kalman'])} |"
        )
    L.append("")
    for u in UFUKLAR:
        L.append(f"## Rejim kirilimi (@{u[:-1]} s)\n")
        L.append("| Rejim | Pencere / iz | Son kare | Sabit hiz | Sabit ivme | Kalman | Hibrit | Hibrit - Kalman |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for g, o in s["rejim"].items():
            uyari = " (az ornek)" if o["iz"] < 5 else ""
            L.append(
                f"| {REJIM_AD[g]}{uyari} | {o['pencere']} / {o['iz']} | " +
                " | ".join(_hucre(o[u][y]) for y in ("son_kare", "sabit_hiz", "sabit_ivme", "kalman", "hibrit")) +
                f" | {_fark_yorum(o[u]['hibrit_eksi_kalman'])} |"
            )
        L.append("")
    L.append(
        "Rejim tanimi (gercek kok hareketi, govde boyu/sn, esik 0.5): gecmis hiz = son 10 kare, gelecek hiz = "
        "ilk 1 sn. Iz sayisi 5'ten az olan satirlarda bootstrap yalniz birkac yayayi yeniden orneklediginden "
        "guven araligi guvenilir degildir; bu satirlar egilim gosterir, kanit sayilmaz.\n"
    )
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="AzizVision durust metrik paketi")
    ap.add_argument("--test-seti", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=Path("model"))
    ap.add_argument("--cikti", type=Path, required=True, help="Cikti yolu (uzantisiz): .json ve .md yazilir")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    m = args.model_dir
    ongorucu = PozOngorucu(
        onnx_yolu=m / "simlpe_2d.onnx" if (m / "simlpe_2d.onnx").is_file() else None,
        tidl_dizin=m / "simlpe_2d_tidl" if (m / "simlpe_2d_tidl").is_dir() else None,
        kalibrasyon_yolu=m / "kalibrasyon.json" if (m / "kalibrasyon.json").is_file() else None,
        cpu_only=args.cpu,
    )
    s = hesapla(args.test_seti, ongorucu, B=args.bootstrap)
    args.cikti.parent.mkdir(parents=True, exist_ok=True)
    args.cikti.with_suffix(".json").write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    md = markdown(s)
    args.cikti.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
