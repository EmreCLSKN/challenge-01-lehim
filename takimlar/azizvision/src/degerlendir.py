"""AzizVision cevrimdisi test-seti degerlendiricisi + 4'lu ablasyon + sonuc.json.

Desteklenen test-seti bicimi (AGENTS.md md. 4):
    test-seti/
      meta.json
      diziler/dizi_001/etiketler.json (+ 0001.jpg ... kareleri)

Kullanim:
    python3 src/degerlendir.py --test-seti test-seti --sonuc /tmp/sonuc.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from guvenlik import GuvenlikMotoru
from ongoru import (
    PozOngorucu,
    SingerKalman2D,
    kemik_uzunlugu_hatasi_yuzde,
    medyan_kemik_uzunluklari,
)

UFUK_INDEKSLERI = {"0.5s": 9, "1.0s": 19, "2.0s": 39}
ABLASYON_MODLARI = ("zero_vel", "kalman", "ml_only", "hibrit")


def _n_mpjpe(pred: np.ndarray, gt: np.ndarray, olcek: float) -> float:
    """Govde-olcekli ortalama eklem konum hatasi (N-MPJPE)."""
    return float(np.linalg.norm(pred - gt, axis=-1).mean() / max(olcek, 1e-6))


def _dizi_yukle(dizi_dir: Path) -> Dict[str, object]:
    etiket_yolu = dizi_dir / "etiketler.json"
    return json.loads(etiket_yolu.read_text(encoding="utf-8"))


def _degerlendir_diziler(
    test_seti: Path,
    ongorucu: PozOngorucu,
    T: int = 20,
    N: int = 40,
    adim: int = 5,
) -> Dict[str, object]:
    meta_yolu = test_seti / "meta.json"
    meta = json.loads(meta_yolu.read_text(encoding="utf-8")) if meta_yolu.is_file() else {}
    fps = float(meta.get("fps", 20.0))
    serit_poligonlari = meta.get("serit_poligonlari", [])

    dizi_klasorleri = sorted((test_seti / "diziler").glob("dizi_*"))
    if not dizi_klasorleri:
        raise FileNotFoundError(f"{test_seti}/diziler altinda dizi_* klasoru bulunamadi")

    hatalar: Dict[str, Dict[str, List[float]]] = {
        m: {u: [] for u in UFUK_INDEKSLERI} for m in ABLASYON_MODLARI
    }
    # Kaynak bazli (sentetik / jaad_gercek) ayrinti: {kaynak: {mod: {ufuk: [..]}}}
    kaynak_hatalari: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    kok_fde_1s: List[float] = []
    kemik_hatalari: List[float] = []
    hibrit_gecikme_ms: List[float] = []

    tp = fp = fn = 0
    lead_sureleri: List[float] = []
    toplam_kare = 0

    for d_dir in dizi_klasorleri:
        veri = _dizi_yukle(d_dir)
        kareler = veri.get("kareler", [])
        toplam_kare += len(kareler)
        dizi_serit = veri.get("serit_poligonlari", serit_poligonlari)
        kaynak = str(veri.get("kaynak", "sentetik"))
        k_hata = kaynak_hatalari.setdefault(
            kaynak, {m: {u: [] for u in UFUK_INDEKSLERI} for m in ABLASYON_MODLARI}
        )

        # Yaya izlerini kisi_id bazinda topla: {id: [(kare_idx, (17,2))]}
        yaya_izleri: Dict[int, Dict[int, np.ndarray]] = {}
        arac_izleri: Dict[int, Dict[int, Tuple[float, float, float, float]]] = {}
        gt_ttc_kareler: Dict[int, float] = {}

        for k_idx, k in enumerate(kareler):
            for y in k.get("yayalar", []):
                yid = int(y["id"])
                yaya_izleri.setdefault(yid, {})[k_idx] = np.asarray(y["eklemler"], dtype=np.float32)
            for a in k.get("araclar", []):
                aid = int(a["id"])
                arac_izleri.setdefault(aid, {})[k_idx] = tuple(float(v) for v in a["bbox"])
            if k.get("ttc_olayi", False):
                gt_ttc_kareler[k_idx] = float(k.get("gercek_ttc_s", 1.0))

        # 1. Poz ongorusu & 4'lu ablasyon
        for yid, poz_harita in yaya_izleri.items():
            sirali_k = sorted(poz_harita.keys())
            if len(sirali_k) < T + N:
                continue
            for bas in range(0, len(sirali_k) - (T + N) + 1, adim):
                pencere_k = sirali_k[bas : bas + T + N]
                if pencere_k[-1] - pencere_k[0] != T + N - 1:
                    continue
                dizi_poz = np.stack([poz_harita[i] for i in pencere_k], axis=0)
                gecmis = dizi_poz[:T]
                gelecek_gt = dizi_poz[T:]

                kok_g = 0.5 * (gecmis[:, 11, :] + gecmis[:, 12, :])
                omuz_g = 0.5 * (gecmis[:, 5, :] + gecmis[:, 6, :])
                olcek = float(max(np.median(np.linalg.norm(omuz_g - kok_g, axis=-1)), 1e-6))
                ref_kemikler = medyan_kemik_uzunluklari(gecmis)

                for mod in ABLASYON_MODLARI:
                    t0 = time.perf_counter()
                    pred, _ = ongorucu.ongor(gecmis, mod=mod, fps=fps)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if mod == "hibrit":
                        hibrit_gecikme_ms.append(dt_ms)
                        # Kok FDE @ 1.0s (govde olcekli)
                        kok_pred = 0.5 * (pred[19, 11] + pred[19, 12])
                        kok_gt = 0.5 * (gelecek_gt[19, 11] + gelecek_gt[19, 12])
                        kok_fde_1s.append(float(np.linalg.norm(kok_pred - kok_gt) / olcek))
                        # Agac kemik uzunlugu hatasi (%)
                        agac_ref = {k: v for k, v in ref_kemikler.items() if k != (5, 6)}
                        kemik_hatalari.append(kemik_uzunlugu_hatasi_yuzde(pred, agac_ref))
                    for u_ad, u_idx in UFUK_INDEKSLERI.items():
                        e = _n_mpjpe(pred[u_idx], gelecek_gt[u_idx], olcek)
                        hatalar[mod][u_ad].append(e)
                        k_hata[mod][u_ad].append(e)

        # 2. TTC erken uyari degerlendirmesi (arac ya da TTC olayi olmayan dizide uyari
        # uretilemez ve olay yoktur; TP/FP/FN degismez, bu yuzden atlanir)
        if not arac_izleri and not gt_ttc_kareler:
            continue
        guvenlik = GuvenlikMotoru(serit_poligonlari=dizi_serit, fps=fps)
        arac_filtreler: Dict[int, SingerKalman2D] = {}
        arac_son_kutu: Dict[int, Tuple[float, float, float, float]] = {}

        for k_idx in range(len(kareler)):
            t_sn = k_idx / fps
            for aid, harita in arac_izleri.items():
                if k_idx in harita:
                    bb = harita[k_idx]
                    arac_son_kutu[aid] = bb
                    kf = arac_filtreler.setdefault(aid, SingerKalman2D(alpha=1.5, sigma_a=6.0))
                    kf.guncelle(t_sn, 0.5 * (bb[0] + bb[2]), bb[3])

            if k_idx < T - 1:
                continue

            yaya_ong: Dict[int, Tuple[np.ndarray, Dict[str, float]]] = {}
            for yid, harita in yaya_izleri.items():
                if all((k_idx - T + 1 + j) in harita for j in range(T)):
                    gecmis = np.stack([harita[k_idx - T + 1 + j] for j in range(T)], axis=0)
                    yaya_ong[yid] = ongorucu.ongor(gecmis, mod="hibrit", fps=fps)

            arac_fn = {}
            for aid, kf in arac_filtreler.items():
                if aid not in arac_son_kutu:
                    continue
                bb = arac_son_kutu[aid]
                w, h = bb[2] - bb[0], bb[3] - bb[1]

                def _kutu_yap(dt_f: float, _kf=kf, _w=w, _h=h):
                    (px, py), (sx, sy) = _kf.ongor(dt_f)
                    return (px - 0.5 * _w, py - _h, px + 0.5 * _w, py), (sx, sy)

                arac_fn[aid] = _kutu_yap

            uyarilar = guvenlik.degerlendir(yaya_ong, arac_fn)
            tahmin_var = len(uyarilar) > 0
            gercek_var = k_idx in gt_ttc_kareler

            if tahmin_var and gercek_var:
                tp += 1
                lead_sureleri.append(uyarilar[0].ttc_s)
            elif tahmin_var and not gercek_var:
                fp += 1
            elif not tahmin_var and gercek_var:
                fn += 1

    def _ort(v: List[float]) -> float:
        return round(float(np.mean(v)), 5) if v else 0.0

    ort_ms = float(np.mean(hibrit_gecikme_ms)) if hibrit_gecikme_ms else 0.0
    p95_ms = float(np.percentile(hibrit_gecikme_ms, 95)) if hibrit_gecikme_ms else 0.0
    fps_deger = (1000.0 / ort_ms) if ort_ms > 0 else 0.0
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * prec * rec / max(prec + rec, 1e-9)) if (tp + fp + fn) > 0 else 1.0

    return {
        "metrik_adi": "N-MPJPE@1.0s",
        "metrik_degeri": _ort(hatalar["hibrit"]["1.0s"]),
        "fps": round(fps_deger, 2),
        "gecikme_ort_ms": round(ort_ms, 3),
        "gecikme_p95_ms": round(p95_ms, 3),
        "ornek_sayisi": int(toplam_kare),
        "ek_metrikler": {
            "n_mpjpe_0.5s": _ort(hatalar["hibrit"]["0.5s"]),
            "n_mpjpe_1.0s": _ort(hatalar["hibrit"]["1.0s"]),
            "n_mpjpe_2.0s": _ort(hatalar["hibrit"]["2.0s"]),
            "root_fde_1.0s": _ort(kok_fde_1s),
            "taban_zero_vel_0.5s": _ort(hatalar["zero_vel"]["0.5s"]),
            "taban_zero_vel_1.0s": _ort(hatalar["zero_vel"]["1.0s"]),
            "taban_zero_vel_2.0s": _ort(hatalar["zero_vel"]["2.0s"]),
            "taban_kalman_0.5s": _ort(hatalar["kalman"]["0.5s"]),
            "taban_kalman_1.0s": _ort(hatalar["kalman"]["1.0s"]),
            "taban_kalman_2.0s": _ort(hatalar["kalman"]["2.0s"]),
            "ml_only_0.5s": _ort(hatalar["ml_only"]["0.5s"]),
            "ml_only_1.0s": _ort(hatalar["ml_only"]["1.0s"]),
            "ml_only_2.0s": _ort(hatalar["ml_only"]["2.0s"]),
            "bone_len_err_pct": _ort(kemik_hatalari),
            "ttc_warning_f1": round(f1, 4),
            "ttc_lead_time_s": _ort(lead_sureleri),
            "tidl_c7x_aktif": 1 if "TIDL" in ongorucu.aktif_saglayici else 0,
            **{
                f"{kay}_{mod}_{u}": _ort(v)
                for kay, mh in sorted(kaynak_hatalari.items())
                for mod, uh in mh.items()
                for u, v in uh.items()
            },
            **{f"{kay}_pencere": len(mh["hibrit"]["1.0s"]) for kay, mh in sorted(kaynak_hatalari.items())},
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="AzizVision cevrimdisi test-seti degerlendirmesi")
    ap.add_argument("--test-seti", type=Path, required=True)
    ap.add_argument("--sonuc", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=Path("model"))
    ap.add_argument("--cpu", action="store_true", help="TIDLExecutionProvider yerine CPU kullan")
    args = ap.parse_args()

    onnx_yolu = args.model_dir / "simlpe_2d.onnx"
    tidl_dizin = args.model_dir / "simlpe_2d_tidl"
    kalib_yolu = args.model_dir / "kalibrasyon.json"

    ongorucu = PozOngorucu(
        onnx_yolu=onnx_yolu if onnx_yolu.is_file() else None,
        tidl_dizin=tidl_dizin if tidl_dizin.is_dir() else None,
        kalibrasyon_yolu=kalib_yolu if kalib_yolu.is_file() else None,
        cpu_only=args.cpu,
    )
    sonuc = _degerlendir_diziler(args.test_seti, ongorucu)
    args.sonuc.parent.mkdir(parents=True, exist_ok=True)
    args.sonuc.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
