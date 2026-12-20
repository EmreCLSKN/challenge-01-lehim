"""JAAD gercek iskelet izlerini (jaad_poz_cikar.py ciktisi) 20 FPS DCT egitim pencerelerine cevirir.

Adimlar:
  1. Kalite filtresi: ortalama eklem guveni ve govde eklemleri (omuz/kalca) yeterli olmayan kareler atilir.
  2. En fazla `max_bosluk` karelik bosluklar zamanda dogrusal doldurulur; daha uzun bosluk izi boler.
  3. 30 FPS -> 20 FPS dogrusal yeniden ornekleme (projenin T=20, N=40 kare semasi).
  4. Dusuk guvenli tekil eklemler komsu karelerden zamanda doldurulur.
  5. 60 karelik (3 sn) pencereler: yerel poz DCT (X, Y) egitim/dogrulama parcalari ve
     piksel uzayinda ham pencereler (hibrit ongorucuyu kok dahil uc uca degerlendirmek icin).

Bolme JAAD'in resmi `split_ids/default` video listeleriyle yapilir (video-ayrik, sizinti yok).
Her ham pencere icin ego aracin tum pencere boyunca durup durmadigi (`sabit_kamera`) kaydedilir;
sabit kamera pencereleri projenin kavsak kamerasi senaryosuna karsilik gelir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from veri_hazirla import COCO_SOL_SAG_CIFTLER, dct_pencere_olustur

GOVDE = [5, 6, 11, 12]


def bolumleri_oku(jaad_dir: Path) -> Dict[str, str]:
    harita: Dict[str, str] = {}
    for ad in ("train", "val", "test"):
        yol = jaad_dir / "split_ids" / "default" / f"{ad}.txt"
        for v in yol.read_text(encoding="utf-8").split():
            harita[v.strip()] = ad
    return harita


def iz_segmentleri(kare: np.ndarray, xy: np.ndarray, guven: np.ndarray, kaynak_fps: float,
                   hedef_fps: float, min_ort_guven: float, min_govde_guven: float,
                   max_bosluk: int, min_uzunluk_sn: float) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Gecerli kareleri ardisik segmentlere boler ve hedef FPS'e yeniden ornekler.

    Donus: [(kaynak_kare_zamanlari(20fps, kare cinsinden), poz (F,17,2), guven (F,17))]
    """
    g = guven.astype(np.float32)
    iyi = (g.mean(axis=1) >= min_ort_guven) & (g[:, GOVDE].min(axis=1) >= min_govde_guven)
    kare, xy, g = kare[iyi], xy[iyi], g[iyi]
    if len(kare) < 2:
        return []
    parcalar: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    bas = 0
    for i in range(1, len(kare) + 1):
        if i == len(kare) or kare[i] - kare[i - 1] > max_bosluk + 1:
            k, p, c = kare[bas:i], xy[bas:i], g[bas:i]
            sure = (k[-1] - k[0]) / kaynak_fps
            if sure >= min_uzunluk_sn:
                # Dusuk guvenli eklemleri zamanda doldur (eklem basina)
                p = p.copy()
                for j in range(17):
                    gecerli = c[:, j] >= 0.3
                    if gecerli.sum() >= 2 and not gecerli.all():
                        for e in range(2):
                            p[~gecerli, j, e] = np.interp(k[~gecerli], k[gecerli], p[gecerli, j, e])
                adim = kaynak_fps / hedef_fps
                hedef_k = np.arange(k[0], k[-1] + 1e-6, adim)
                yeni = np.empty((len(hedef_k), 17, 2), dtype=np.float32)
                yeni_c = np.empty((len(hedef_k), 17), dtype=np.float32)
                for j in range(17):
                    yeni_c[:, j] = np.interp(hedef_k, k, c[:, j])
                    for e in range(2):
                        yeni[:, j, e] = np.interp(hedef_k, k, p[:, j, e])
                parcalar.append((hedef_k, yeni, yeni_c))
            bas = i
    return parcalar


def yerel_normalize(pencere: np.ndarray, T: int) -> np.ndarray:
    """Kare bazli kalca koku cikarilir; olcek yalniz gecmis T kareden (cikarimla ayni)."""
    kok = 0.5 * (pencere[:, 11] + pencere[:, 12])
    omuz = 0.5 * (pencere[:, 5] + pencere[:, 6])
    olcek = float(max(np.median(np.linalg.norm(omuz[:T] - kok[:T], axis=-1)), 1e-6))
    return ((pencere - kok[:, None]) / olcek).astype(np.float32)


def yatay_cevir(p: np.ndarray) -> np.ndarray:
    q = p.copy()
    q[..., 0] = -q[..., 0]
    for a, b in COCO_SOL_SAG_CIFTLER:
        q[:, [a, b]] = q[:, [b, a]]
    return q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--poz-dir", type=Path, required=True, help="jaad_poz_cikar.py cikti dizini")
    ap.add_argument("--jaad-dir", type=Path, required=True)
    ap.add_argument("--cikti-dir", type=Path, required=True)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--N", type=int, default=40)
    ap.add_argument("--K", type=int, default=24)
    ap.add_argument("--hedef-fps", type=float, default=20.0)
    ap.add_argument("--adim-train", type=int, default=4)
    ap.add_argument("--adim-deg", type=int, default=10)
    ap.add_argument("--min-ort-guven", type=float, default=0.45)
    ap.add_argument("--min-govde-guven", type=float, default=0.35)
    ap.add_argument("--max-bosluk", type=int, default=3)
    args = ap.parse_args()

    bolum = bolumleri_oku(args.jaad_dir)
    M = args.T + args.N
    X: Dict[str, List[np.ndarray]] = {b: [] for b in ("train", "val", "test")}
    Y: Dict[str, List[np.ndarray]] = {b: [] for b in ("train", "val", "test")}
    ham: Dict[str, List[np.ndarray]] = {b: [] for b in ("train", "val", "test")}
    ham_bilgi: Dict[str, List[Tuple[str, int, int, int]]] = {b: [] for b in ("train", "val", "test")}
    ist = {b: {"video": 0, "iz": 0, "segment": 0, "kare_20fps": 0} for b in ("train", "val", "test")}

    for npz in sorted(args.poz_dir.glob("video_*.npz")):
        vid = npz.stem
        b = bolum.get(vid, "train")
        d = np.load(npz, allow_pickle=False)
        fps = float(d["fps"])
        arac = d["arac_eylem"]
        ist[b]["video"] += 1
        for i, _ in enumerate(d["iz_adlari"]):
            on = f"iz{i}_"
            segler = iz_segmentleri(d[on + "kare"], d[on + "xy"], d[on + "guven"], fps, args.hedef_fps,
                                    args.min_ort_guven, args.min_govde_guven, args.max_bosluk,
                                    min_uzunluk_sn=M / args.hedef_fps)
            if segler:
                ist[b]["iz"] += 1
            for kz, poz, _ in segler:
                ist[b]["segment"] += 1
                ist[b]["kare_20fps"] += len(poz)
                adim = args.adim_train if b == "train" else args.adim_deg
                for s in range(0, len(poz) - M + 1, adim):
                    w = poz[s : s + M]
                    p = yerel_normalize(w, args.T)
                    x, y = dct_pencere_olustur(p, T=args.T, N=args.N, K=args.K)
                    X[b].append(x); Y[b].append(y)
                    if b == "train":
                        x2, y2 = dct_pencere_olustur(yatay_cevir(p), T=args.T, N=args.N, K=args.K)
                        X[b].append(x2); Y[b].append(y2)
                    if True:
                        k0, k1 = int(np.floor(kz[s])), int(np.ceil(kz[s + M - 1]))
                        ae = arac[k0 : k1 + 1] if k1 < len(arac) else arac[k0:]
                        sabit = int(len(ae) > 0 and bool((ae == 0).all()))
                        ham[b].append(w.astype(np.float32))
                        ham_bilgi[b].append((vid, i, k0, sabit))

    args.cikti_dir.mkdir(parents=True, exist_ok=True)
    for b in ("train", "val", "test"):
        if X[b]:
            np.savez_compressed(args.cikti_dir / f"jaad_{b}.npz", X=np.stack(X[b]), Y=np.stack(Y[b]))
    for b in ("train", "val", "test"):
        if ham[b]:
            np.savez_compressed(
                args.cikti_dir / f"jaad_{b}_ham.npz",
                poz=np.stack(ham[b]),
                video=np.array([h[0] for h in ham_bilgi[b]]),
                iz=np.array([h[1] for h in ham_bilgi[b]], dtype=np.int32),
                kare=np.array([h[2] for h in ham_bilgi[b]], dtype=np.int32),
                sabit_kamera=np.array([h[3] for h in ham_bilgi[b]], dtype=np.int8),
            )
    ozet = {b: {**ist[b], "pencere": len(X[b])} for b in ist}
    for b in ("train", "val", "test"):
        ozet[b]["sabit_kamera_pencere"] = int(sum(h[3] for h in ham_bilgi[b]))
    (args.cikti_dir / "jaad_pencere_ozet.json").write_text(json.dumps(ozet, indent=2), encoding="utf-8")
    print(json.dumps(ozet, indent=2))


if __name__ == "__main__":
    main()
