#!/usr/bin/env python3
"""v8 SAM girdisi (2026-12-09): CM3W kayitlarindan durgun olmayan kareler -> veri/v8_kaynak/<kayit>/<kare>.jpg.
Durgun: 64x36 gri karede son tutulan kareye ortalama mutlak fark < BENZER_ESIK (v7 ile ayni, 3.0).
RB_TERS kayitlari 10:36 renk duzeltmesinden once (R<->B ters) -> kanal cevrilip yazilir; digerleri sembolik bag.
Kaynak klasorlere yazilmaz. Rapor: v8_kaynak/ozet.json"""
import json, os, sys
import cv2, numpy as np
K = os.path.expanduser("~/Masaüstü/mebSerit")
KAYNAKLAR = {
    "pi_20261129": f"{K}/etiketleme/veri/surus_20261129/kareler",
    "pi_20261129b": f"{K}/etiketleme/veri/surus_20261129b/kareler",
    "pi_20261129c": f"{K}/etiketleme/veri/surus_20261129c/kareler",
    "o1_20261209_102634": f"{K}/veri/o1/20261209_102634",
    "o1_20261209_103222": f"{K}/veri/o1/20261209_103222",
    "o1_20261209_104950": f"{K}/veri/o1/20261209_104950",
    "o1_20261209_111058": f"{K}/veri/o1/20261209_111058",
}
RB_TERS = {"o1_20261209_102634"}  # 2026-12-09 gozle: 10:26 kutu mavi (ters), 10:32 kutu turuncu (dogru; panel duzeltme sonrasi baslamis)
BENZER_ESIK = 3.0
cikti = f"{K}/etiketleme/veri/v8_kaynak"
ozet = {}
for ad, d in KAYNAKLAR.items():
    os.makedirs(os.path.join(cikti, ad), exist_ok=True)
    kareler = sorted(f for f in os.listdir(d) if f.endswith(".jpg"))
    son, tut = None, 0
    for f in kareler:
        im = cv2.imread(os.path.join(d, f))
        if im is None:
            continue
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        if son is not None and np.abs(g - son).mean() < BENZER_ESIK:
            continue
        son = g
        hedef = os.path.join(cikti, ad, f)
        if not os.path.exists(hedef):
            if ad in RB_TERS:
                cv2.imwrite(hedef, im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                os.symlink(os.path.join(d, f), hedef)
        tut += 1
    ozet[ad] = {"toplam": len(kareler), "tutulan": tut, "rb_cevrildi": ad in RB_TERS, "boyut": list(im.shape)}
    print(ad, ozet[ad], flush=True)
json.dump(ozet, open(os.path.join(cikti, "ozet.json"), "w"), indent=1)
