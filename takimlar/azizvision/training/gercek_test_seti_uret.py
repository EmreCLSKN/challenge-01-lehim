"""JAAD resmi test bolumunden gercek-video test dizileri uretir (test-seti/diziler/dizi_1xx).

Secim kurallari (sonuca bakmadan, onceden sabitlendi):
  * Yalniz JAAD `split_ids/default/test.txt` videolari (egitim/dogrulama ile video-ayrik).
  * Ego arac tum dizi boyunca `stopped` (sabit kamera): kavsak kamerasi senaryosu.
  * Kalite filtresi jaad_poz_pencere.py ile ayni (ortalama eklem guveni, govde eklemleri).
  * Dizi uzunlugu 60..`max_kare` kare @20 FPS; video basina en fazla `video_basina` dizi.
  * Siralama: video adi, iz no, baslangic karesi (deterministik); toplam en fazla `max_dizi`.

Etiketler YOLOX-s-pose sozde etiketleridir (kirpilmis yuksek cozunurluklu kutu uzerinde);
kare goruntuleri ve yuzler test setine konmaz, yalniz sayisal eklem koordinatlari yazilir.
JAAD video klipleri CC BY 4.0 lisanslidir (Rasouli vd., 2017).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from jaad_poz_pencere import bolumleri_oku, iz_segmentleri


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--poz-dir", type=Path, required=True)
    ap.add_argument("--jaad-dir", type=Path, required=True)
    ap.add_argument("--test-seti", type=Path, required=True)
    ap.add_argument("--bolum", default="test")
    ap.add_argument("--ilk-no", type=int, default=101)
    ap.add_argument("--max-kare", type=int, default=100)
    ap.add_argument("--video-basina", type=int, default=2)
    ap.add_argument("--max-dizi", type=int, default=40)
    ap.add_argument("--min-ort-guven", type=float, default=0.45)
    ap.add_argument("--min-govde-guven", type=float, default=0.35)
    args = ap.parse_args()

    bolum = bolumleri_oku(args.jaad_dir)
    secilen = []
    for npz in sorted(args.poz_dir.glob("video_*.npz")):
        if bolum.get(npz.stem) != args.bolum:
            continue
        d = np.load(npz, allow_pickle=False)
        fps = float(d["fps"]); arac = d["arac_eylem"]
        W, H = (int(v) for v in d["boyut"])
        adet = 0
        for i, _ in enumerate(d["iz_adlari"]):
            if adet >= args.video_basina:
                break
            on = f"iz{i}_"
            for kz, poz, _ in iz_segmentleri(d[on + "kare"], d[on + "xy"], d[on + "guven"], fps, 20.0,
                                             args.min_ort_guven, args.min_govde_guven, 3, 3.0):
                kaynak = np.clip(np.round(kz).astype(int), 0, len(arac) - 1)
                durdu = arac[kaynak] == 0
                s = 0
                while s < len(poz) and adet < args.video_basina:
                    if not durdu[s]:
                        s += 1
                        continue
                    e = s
                    while e < len(poz) and durdu[e] and e - s < args.max_kare:
                        e += 1
                    if e - s >= 60:
                        secilen.append((npz.stem, i, int(kaynak[s]), poz[s:e], W, H))
                        adet += 1
                    s = e
                if adet >= args.video_basina:
                    break
    secilen = secilen[: args.max_dizi]

    for n, (vid, iz, k0, poz, W, H) in enumerate(secilen):
        klasor = args.test_seti / "diziler" / f"dizi_{args.ilk_no + n:03d}"
        klasor.mkdir(parents=True, exist_ok=True)
        kareler = [
            {"kare": t + 1, "t": round(t / 20.0, 3),
             "yayalar": [{"id": 1, "eklemler": np.round(poz[t], 1).tolist()}], "araclar": []}
            for t in range(len(poz))
        ]
        etiket = {
            "senaryo": f"Gercek video (JAAD {vid}, iz {iz}, kaynak kare {k0}); sabit kamera; YOLOX-s-pose sozde etiket",
            "kaynak": "jaad_gercek",
            "goruntu_boyutu": [W, H],
            "serit_poligonlari": [],
            "kareler": kareler,
        }
        (klasor / "etiketler.json").write_text(json.dumps(etiket, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"dizi": len(secilen), "kare": int(sum(len(s[3]) for s in secilen)),
                      "video": len({s[0] for s in secilen})}))


if __name__ == "__main__":
    main()
