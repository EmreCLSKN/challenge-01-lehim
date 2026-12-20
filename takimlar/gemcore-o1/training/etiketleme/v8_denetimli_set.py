#!/usr/bin/env python3
"""v8 denetimli veri seti (2026-12-09): Haiku "kabul" kareleri -> sembolik bagli yeni set.

python v8_denetimli_set.py SET DENETIM HEDEF
SET/goruntu+maske (sam31_harita_v8), DENETIM/numaralar.json + haiku_*.json. Ret ve kararsiz kareler hic girmez
(dogrulamada da: dogrulama etiketi olcut oldugu icin bozuk etiket olcumu bozar). Rapor: HEDEF/secim.json
"""
import glob
import json
import os
import sys
from collections import Counter

kaynak, denetim, hedef = sys.argv[1:4]
numara = json.load(open(os.path.join(denetim, "numaralar.json")))
karar = {}
for f in sorted(glob.glob(os.path.join(denetim, "haiku_*.json"))):
    karar.update(json.load(open(f)))
if os.path.exists(hedef):
    sys.exit(f"{hedef} zaten var")
for d in ("goruntu", "maske"):
    os.makedirs(os.path.join(hedef, d))
secim = {"kabul": [], "ret": [], "karar_yok": []}
for no, ad in numara.items():
    k = karar.get(no, {}).get("karar")
    if k == "kabul":
        secim["kabul"].append(ad)
        for d in ("goruntu", "maske"):
            os.symlink(os.path.abspath(os.path.join(kaynak, d, ad + ".png")), os.path.join(hedef, d, ad + ".png"))
    elif k == "ret":
        secim["ret"].append({"ad": ad, "neden": karar[no].get("neden", "")})
    else:
        secim["karar_yok"].append(ad)
kayit = lambda ad: ad.rsplit("_", 1)[0]
ozet = {t: dict(Counter(kayit(a if isinstance(a, str) else a["ad"]) for a in secim[t])) for t in secim}
json.dump({"ozet": ozet, **secim}, open(os.path.join(hedef, "secim.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(ozet, ensure_ascii=False, indent=1))
print("kabul", len(secim["kabul"]), "ret", len(secim["ret"]), "karar yok", len(secim["karar_yok"]))
