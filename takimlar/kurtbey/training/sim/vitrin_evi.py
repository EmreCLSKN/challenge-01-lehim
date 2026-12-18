#!/usr/bin/env python3
"""Demo icin elle tasarlanmis, dokulu "vitrin evi" (Gazebo SDF dunyasi).

Egitim/test verisindeki rastgele odalardan farkli olarak burada tek, daha gercekci bir
salon + mutfak vardir: ahsap parke, boyali ve desenli duvarlar, mutfak tezgahi ve fayans,
dolaplar, koltuk, hali, TV unitesi, kitaplik, yemek masasi, saksi bitkisi. Dokular internetten
indirilmez; bu betik onlari numpy ile uretir (--doku-klasoru).

Algilanan nesneler (vana, lamba, pencere+perde) egitimdeki uretecilerle (ev_dunyasi.py) ayni
sekilde yapilir ve 6 sinifin hepsi ayni odada bulunur:
  mutfak duvarinda vana ACIK ve vana KAPALI, salonda lamba ACIK ve lamba KAPALI,
  kuzey penceresinde perde ACIK, bati penceresinde perde KAPALI.
Bu oda egitimde ve testte hic kullanilmamistir; modelin genelleme yetenegini gosterir.

Kullanim: python3 vitrin_evi.py --px4 --cikti ev.sdf --bilgi oda.json [--doku-klasoru dokular]
(px4_ev_ucus.sh icinde: DUNYA=vitrin_evi.py bash px4_ev_ucus.sh 0 <cikti>)
"""
import argparse
import json
import math
import os
import random

import ev_dunyasi as ed

EN, BOY, TAVAN = 8.0, 6.0, 2.8   # x (bati-dogu), y (guney-kuzey), yukseklik [m]


from dokular import Dokular, ahsap, boya, dkutu, fayans, hali, kumas, parke, tablo  # noqa: E402

K = ed.kutu
S = ed.silindir


# ---------------------------------------------------------------- dunya
def dunya_uret(tohum, cikti_sdf, bilgi_json=None, doku_klasoru=None, px4=True):
    rng = random.Random(tohum)
    dk = Dokular(doku_klasoru or os.path.join(os.path.dirname(os.path.abspath(cikti_sdf)), "dokular"), tohum)
    r = dk.rng
    d_zemin = dk.kaydet("parke", parke(r, EN, BOY))
    d_duvar = dk.kaydet("duvar", boya(r, EN, TAVAN, (0.93, 0.90, 0.84)))
    d_duvar_k = dk.kaydet("duvar_kisa", boya(r, BOY, TAVAN, (0.93, 0.90, 0.84)))
    d_vurgu = dk.kaydet("duvar_vurgu", boya(r, BOY, TAVAN, (0.62, 0.70, 0.62), desen=True))
    d_mutfak_zemin = dk.kaydet("mutfak_zemin", fayans(r, 1.6, BOY, (0.82, 0.80, 0.76), boyut=0.4, derz=(0.6, 0.6, 0.58)))
    d_fayans = dk.kaydet("fayans", fayans(r, 3.6, 0.7, (0.90, 0.93, 0.95), boyut=0.1))
    d_hali = dk.kaydet("hali", hali(r, 1.7, 2.5))
    d_ceviz = dk.kaydet("ceviz", ahsap(r, (0.42, 0.27, 0.16)))
    d_mese = dk.kaydet("mese", ahsap(r, (0.72, 0.55, 0.36)))
    d_dolap = dk.kaydet("dolap", ahsap(r, (0.93, 0.92, 0.88)))
    d_koltuk = dk.kaydet("koltuk", kumas(r, (0.32, 0.38, 0.48)))
    d_tablo = dk.kaydet("tablo", tablo(r))

    p = []          # SDF parcalari
    nesneler = []   # ucus hedefleri (ucus.py)

    # --- oda kabugu
    g = dkutu("zemin", (EN, BOY, 0.02), (0, 0, -0.01, 0, 0, 0), d_zemin, 0.55)
    g += dkutu("mutfak_zemin", (1.6, BOY, 0.004), (EN / 2 - 0.8, 0, 0.002, 0, 0, 0), d_mutfak_zemin, 0.4)
    g += K("tavan", (EN, BOY, 0.02), (0, 0, TAVAN + 0.01, 0, 0, 0), (0.97, 0.97, 0.96))
    g += dkutu("d_bati", (0.1, BOY, TAVAN), (-EN / 2 - 0.05, 0, TAVAN / 2, 0, 0, 0), d_vurgu)
    g += dkutu("d_dogu", (0.1, BOY, TAVAN), (EN / 2 + 0.05, 0, TAVAN / 2, 0, 0, 0), d_duvar_k)
    g += dkutu("d_guney", (EN, 0.1, TAVAN), (0, -BOY / 2 - 0.05, TAVAN / 2, 0, 0, 0), d_duvar)
    g += dkutu("d_kuzey", (EN, 0.1, TAVAN), (0, BOY / 2 + 0.05, TAVAN / 2, 0, 0, 0), d_duvar)
    beyaz = (0.96, 0.96, 0.95)
    for ad, boyut, poz in [("sup_b", (0.02, BOY, 0.08), (-EN / 2 + 0.01, 0, 0.04)),
                           ("sup_g", (EN, 0.02, 0.08), (0, -BOY / 2 + 0.01, 0.04)),
                           ("sup_k", (EN, 0.02, 0.08), (0, BOY / 2 - 0.01, 0.04))]:
        g += K(ad, boyut, (*poz, 0, 0, 0), beyaz)
    if px4:
        g += ed.carpisma("zemin_c", (EN + 1, BOY + 1, 0.1), (0, 0, -0.05, 0, 0, 0))
        g += ed.carpisma("tavan_c", (EN, BOY, 0.02), (0, 0, TAVAN + 0.01, 0, 0, 0))
        g += ed.carpisma("d0_c", (0.1, BOY, TAVAN), (-EN / 2 - 0.05, 0, TAVAN / 2, 0, 0, 0))
        g += ed.carpisma("d1_c", (0.1, BOY, TAVAN), (EN / 2 + 0.05, 0, TAVAN / 2, 0, 0, 0))
        g += ed.carpisma("d2_c", (EN, 0.1, TAVAN), (0, -BOY / 2 - 0.05, TAVAN / 2, 0, 0, 0))
        g += ed.carpisma("d3_c", (EN, 0.1, TAVAN), (0, BOY / 2 + 0.05, TAVAN / 2, 0, 0, 0))
    # tavan lambalari (gorsel)
    for i, (x, y) in enumerate([(-1.5, 0.0), (2.6, -0.5)]):
        g += S(f"avize{i}", 0.25, 0.04, (x, y, TAVAN - 0.03, 0, 0, 0), (1, 1, 0.95), emissive=(1, 0.97, 0.9, 1))
    p.append(ed.model("oda", (0, 0, 0, 0, 0, 0), g))

    # --- mutfak (dogu duvari, x = +4)
    xd = EN / 2
    g = ""
    y0, y1 = -2.7, 1.1                       # tezgah boyu
    yl, ym = y1 - y0, (y0 + y1) / 2
    g += dkutu("alt_dolap", (0.6, yl, 0.86), (xd - 0.3, ym, 0.43, 0, 0, 0), d_dolap, 0.5)
    g += K("tezgah", (0.64, yl + 0.02, 0.04), (xd - 0.32, ym, 0.88, 0, 0, 0), (0.22, 0.22, 0.24))
    g += K("baza", (0.55, yl, 0.08), (xd - 0.3, ym, 0.04, 0, 0, 0), (0.25, 0.25, 0.25))
    for i in range(int(yl / 0.6)):           # kapak cizgileri + kulplar
        yy = y0 + 0.6 * (i + 1)
        g += K(f"kapak{i}", (0.005, 0.006, 0.8), (xd - 0.602, yy, 0.45, 0, 0, 0), (0.6, 0.6, 0.6))
        g += K(f"kulp{i}", (0.02, 0.12, 0.015), (xd - 0.61, yy - 0.3, 0.78, 0, 0, 0), (0.7, 0.7, 0.72))
    g += dkutu("fayans", (0.01, yl, 0.68), (xd - 0.005, ym, 1.24, 0, 0, 0), d_fayans, 0.2)
    # ocak
    g += K("ocak", (0.5, 0.6, 0.01), (xd - 0.32, -1.0, 0.905, 0, 0, 0), (0.05, 0.05, 0.06))
    for i, (dx, dy) in enumerate([(-0.12, -0.14), (0.12, -0.14), (-0.12, 0.14), (0.12, 0.14)]):
        g += S(f"goz{i}", 0.07, 0.012, (xd - 0.32 + dx, -1.0 + dy, 0.912, 0, 0, 0), (0.3, 0.3, 0.32))
    # evye
    g += K("evye", (0.4, 0.55, 0.01), (xd - 0.32, 0.4, 0.903, 0, 0, 0), (0.75, 0.76, 0.78))
    g += S("musluk", 0.015, 0.3, (xd - 0.08, 0.4, 1.05, 0, 0, 0), (0.8, 0.8, 0.82))
    # ust dolaplar (vanalarin ustunde kalir)
    g += dkutu("ust_dolap", (0.35, yl, 0.7), (xd - 0.175, ym, 1.95, 0, 0, 0), d_dolap, 0.5)
    for i in range(int(yl / 0.6)):
        g += K(f"ukapak{i}", (0.005, 0.006, 0.66), (xd - 0.352, y0 + 0.6 * (i + 1), 1.95, 0, 0, 0), (0.6, 0.6, 0.6))
    # buzdolabi (kuzey-dogu kosesi)
    g += K("buzdolabi", (0.7, 0.75, 1.9), (xd - 0.36, 2.45, 0.95, 0, 0, 0), (0.86, 0.87, 0.88))
    g += K("buz_cizgi", (0.005, 0.7, 0.01), (xd - 0.712, 2.45, 1.25, 0, 0, 0), (0.4, 0.4, 0.4))
    g += K("buz_kulp", (0.03, 0.02, 0.5), (xd - 0.73, 2.15, 1.5, 0, 0, 0), (0.6, 0.6, 0.62))
    p.append(ed.model("mutfak", (0, 0, 0, 0, 0, 0), g))

    # vanalar: mutfak duvarinda, tezgahin ustunde (dogu duvari -> odaya bakis yaw = pi)
    for i, (y, acik) in enumerate([(-2.1, True), (0.0, False)]):
        z = 1.25
        p.append(ed.boru(f"boru{i}", (xd, y, z, 0, 0, math.pi), 0.6))
        sdf, sinif = ed.vana(rng, f"vana{i}", (xd, y, z, 0, 0, math.pi), acik)
        p.append(sdf)
        nesneler.append({"ad": f"vana{i}", "sinif": sinif, "xyz": [xd, y, z], "yaw": math.pi})

    # --- pencereler + perdeler
    # kuzey duvari (y = +3, odaya bakis yaw = -pi/2): perde ACIK
    sdf, sinif = ed.pencere_perde(rng, "pencere0", (-0.6, BOY / 2, 1.5, 0, 0, -math.pi / 2), True)
    p.append(sdf)
    nesneler.append({"ad": "pencere0", "sinif": sinif, "xyz": [-0.6, BOY / 2, 1.5], "yaw": -math.pi / 2})
    # bati duvari (x = -4, odaya bakis yaw = 0): perde KAPALI
    sdf, sinif = ed.pencere_perde(rng, "pencere1", (-EN / 2, 0.2, 1.55, 0, 0, 0), False)
    p.append(sdf)
    nesneler.append({"ad": "pencere1", "sinif": sinif, "xyz": [-EN / 2, 0.2, 1.55], "yaw": 0.0})

    # --- salon esyalari
    g = ""
    # koltuk (bati duvari onunde, pencerenin altinda)
    kx = -EN / 2 + 0.48
    g += dkutu("k_oturak", (0.9, 2.1, 0.42), (kx, 0.2, 0.21, 0, 0, 0), d_koltuk, 0.95)
    g += dkutu("k_sirt", (0.2, 2.1, 0.42), (kx - 0.35, 0.2, 0.63, 0, 0, 0), d_koltuk, 0.95)
    g += dkutu("k_kol1", (0.9, 0.18, 0.62), (kx, 0.2 - 1.14, 0.31, 0, 0, 0), d_koltuk, 0.95)
    g += dkutu("k_kol2", (0.9, 0.18, 0.62), (kx, 0.2 + 1.14, 0.31, 0, 0, 0), d_koltuk, 0.95)
    for i, (yy, rgb) in enumerate([(-0.45, (0.85, 0.62, 0.25)), (0.75, (0.9, 0.88, 0.8))]):
        g += K(f"yastik{i}", (0.15, 0.42, 0.4), (kx - 0.18, yy, 0.62, 0, -0.25, 0), rgb)
    # hali + sehpa
    g += dkutu("hali", (1.7, 2.5, 0.012), (-2.3, 0.2, 0.006, 0, 0, 0), d_hali, 0.95)
    g += dkutu("sehpa_ust", (0.6, 1.1, 0.04), (-2.45, 0.2, 0.42, 0, 0, 0), d_ceviz, 0.4)
    for i, (dx, dy) in enumerate([(-0.25, -0.5), (0.25, -0.5), (-0.25, 0.5), (0.25, 0.5)]):
        g += K(f"sehpa_ayak{i}", (0.04, 0.04, 0.4), (-2.45 + dx, 0.2 + dy, 0.2, 0, 0, 0), (0.2, 0.15, 0.1))
    g += S("kupa", 0.04, 0.1, (-2.4, 0.0, 0.49, 0, 0, 0), (0.85, 0.3, 0.25))
    g += K("kitap_sehpa", (0.2, 0.28, 0.04), (-2.5, 0.5, 0.46, 0, 0, 0.3), (0.2, 0.35, 0.6))
    # TV unitesi (guney duvari)
    g += dkutu("tv_unite", (1.9, 0.42, 0.48), (-1.1, -BOY / 2 + 0.22, 0.24, 0, 0, 0), d_ceviz, 0.4)
    g += K("tv", (1.3, 0.05, 0.75), (-1.1, -BOY / 2 + 0.12, 0.95, 0, 0, 0), (0.03, 0.03, 0.035))
    g += K("tv_ekran", (1.24, 0.005, 0.69), (-1.1, -BOY / 2 + 0.148, 0.95, 0, 0, 0), (0.06, 0.07, 0.09))
    # tablo (guney duvari)
    g += K("tablo_cerceve", (0.9, 0.03, 0.68), (1.3, -BOY / 2 + 0.016, 1.65, 0, 0, 0), (0.25, 0.18, 0.1))
    g += dkutu("tablo", (0.8, 0.005, 0.6), (1.3, -BOY / 2 + 0.034, 1.65, 0, 0, 0), d_tablo, 0.6)
    # kitaplik (kuzey duvari, bati koseye yakin)
    bx, by = -2.8, BOY / 2 - 0.18
    # acik kitaplik: arka pano, yan panolar, raflar (kitaplar onden gorunur)
    g += dkutu("kit_arka", (1.0, 0.02, 2.0), (bx, by + 0.16, 1.0, 0, 0, 0), d_mese, 0.5)
    g += dkutu("kit_sol", (0.03, 0.34, 2.0), (bx - 0.485, by, 1.0, 0, 0, 0), d_mese, 0.5)
    g += dkutu("kit_sag", (0.03, 0.34, 2.0), (bx + 0.485, by, 1.0, 0, 0, 0), d_mese, 0.5)
    for raf in range(5):
        g += dkutu(f"kit_raf{raf}", (0.94, 0.34, 0.03), (bx, by, 0.1 + raf * 0.48, 0, 0, 0), d_mese, 0.5)
    rr = random.Random(7)
    for raf in range(4):
        z = 0.115 + raf * 0.48
        x = bx - 0.45
        k = 0
        while x < bx + 0.42 - 0.05 * (raf % 2) * 4:
            kw = rr.uniform(0.025, 0.05)
            kh = rr.uniform(0.24, 0.36)
            renk = rr.choice([(0.6, 0.15, 0.12), (0.15, 0.3, 0.55), (0.2, 0.45, 0.3), (0.85, 0.75, 0.5),
                              (0.3, 0.3, 0.32), (0.7, 0.5, 0.2)])
            g += K(f"kitap{raf}_{k}", (kw, 0.22, kh), (x + kw / 2, by - 0.06, z + kh / 2, 0, 0, 0), renk)
            x += kw + 0.004
            k += 1
    # yemek masasi + sandalyeler (mutfak tarafi)
    mx, my = 1.7, 1.4
    g += dkutu("masa_ust", (1.4, 0.85, 0.04), (mx, my, 0.75, 0, 0, 0), d_mese, 0.4)
    for i, (dx, dy) in enumerate([(-0.62, -0.36), (0.62, -0.36), (-0.62, 0.36), (0.62, 0.36)]):
        g += K(f"masa_ayak{i}", (0.05, 0.05, 0.73), (mx + dx, my + dy, 0.365, 0, 0, 0), (0.35, 0.25, 0.15))
    for i, (dx, dy, yon) in enumerate([(-0.35, -0.65, 1), (0.35, -0.65, 1), (-0.35, 0.65, -1), (0.35, 0.65, -1)]):
        cx, cy = mx + dx, my + dy
        g += K(f"s_oturak{i}", (0.42, 0.42, 0.04), (cx, cy, 0.45, 0, 0, 0), (0.3, 0.22, 0.14))
        g += K(f"s_sirt{i}", (0.42, 0.03, 0.45), (cx, cy - yon * 0.2, 0.7, 0, 0, 0), (0.3, 0.22, 0.14))
        for j, (ax, ay) in enumerate([(-0.18, -0.18), (0.18, -0.18), (-0.18, 0.18), (0.18, 0.18)]):
            g += K(f"s_ayak{i}{j}", (0.03, 0.03, 0.44), (cx + ax, cy + ay, 0.22, 0, 0, 0), (0.25, 0.18, 0.1))
    g += S("vazo", 0.06, 0.22, (mx, my, 0.88, 0, 0, 0), (0.9, 0.9, 0.95))
    for i in range(5):
        a = i * 1.256
        g += ed.kure(f"cicek{i}", 0.045, (mx + 0.05 * math.cos(a), my + 0.05 * math.sin(a), 1.02, 0, 0, 0),
                     (0.9, 0.35 + 0.1 * i, 0.4))
    # saksi bitkileri
    for i, (x, y) in enumerate([(0.9, BOY / 2 - 0.35), (-EN / 2 + 0.35, -1.6)]):
        g += S(f"saksi{i}", 0.17, 0.38, (x, y, 0.19, 0, 0, 0), (0.75, 0.42, 0.28))
        for j in range(6):
            a = j * 1.05
            g += ed.kure(f"yaprak{i}{j}", 0.17, (x + 0.12 * math.cos(a), y + 0.12 * math.sin(a), 0.6 + 0.08 * (j % 3), 0, 0, 0),
                         (0.18, 0.45 + 0.04 * (j % 3), 0.2))
    p.append(ed.model("salon", (0, 0, 0, 0, 0, 0), g))

    # --- lambalar: koltugun yaninda YANIK, guney-bati kosesinde SONUK
    for i, (x, y, acik) in enumerate([(-EN / 2 + 0.45, 1.75, True), (-EN / 2 + 0.5, -2.5, False)]):
        sdf, sinif = ed.lamba(rng, f"lamba{i}", (x, y, 0, 0, 0, 0), acik)
        p.append(sdf)
        nesneler.append({"ad": f"lamba{i}", "sinif": sinif, "xyz": [x, y, 1.2], "yaw": 0.0})

    if px4:
        p.append(ed.sarj_istasyonu("sarj_istasyonu", (0, 0, 0, 0, 0, 0)))

    # ed.dunya_uret'in PX4 basligini (fizik, eklentiler, takip kamerasi) kullanmak icin
    # gecici bir oda uretilir ve yalnizca nesne/oda parcalari bizimkilerle degistirilir.
    gecici = cikti_sdf + ".tmp"
    ed.dunya_uret(0, gecici, None, px4=px4)
    sablon = open(gecici).read()
    os.remove(gecici)
    bas = sablon.index("<scene>")
    son = sablon.index('<model name="takip_kamera">' if px4 else '<model name="kamera">')
    isiklar = f"""<scene>
      <ambient>0.42 0.41 0.40 1</ambient>
      <background>0.2 0.2 0.2 1</background>
      <shadows>false</shadows>
      <grid>false</grid>
    </scene>
    <light name="salon_isigi" type="point">
      <pose>-1.5 0 {TAVAN - 0.15:.2f} 0 0 0</pose>
      <diffuse>1 0.97 0.92 1</diffuse><specular>0.1 0.1 0.1 1</specular>
      <attenuation><range>12</range><constant>0.45</constant><linear>0.05</linear><quadratic>0.01</quadratic></attenuation>
      <intensity>1.0</intensity><cast_shadows>false</cast_shadows>
    </light>
    <light name="mutfak_isigi" type="point">
      <pose>2.6 -0.5 {TAVAN - 0.15:.2f} 0 0 0</pose>
      <diffuse>0.97 0.97 1 1</diffuse><specular>0.1 0.1 0.1 1</specular>
      <attenuation><range>12</range><constant>0.45</constant><linear>0.05</linear><quadratic>0.01</quadratic></attenuation>
      <intensity>0.9</intensity><cast_shadows>false</cast_shadows>
    </light>
    {''.join(p)}
    """
    sdf = sablon[:bas] + isiklar + sablon[son:]
    with open(cikti_sdf, "w") as f:
        f.write(sdf)
    bilgi = {"tohum": tohum, "en": EN, "boy": BOY, "tavan": TAVAN, "nesneler": nesneler,
             "kamera": {"w": 640, "h": 480, "hfov": 1.2}, "dunya": "vitrin_evi"}
    if bilgi_json:
        with open(bilgi_json, "w") as f:
            json.dump(bilgi, f, indent=1)
    return bilgi


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--cikti", default="ev.sdf")
    ap.add_argument("--bilgi", default="ev.json")
    ap.add_argument("--doku-klasoru", default=None)
    ap.add_argument("--px4", action="store_true")
    a = ap.parse_args()
    b = dunya_uret(a.tohum, a.cikti, a.bilgi, a.doku_klasoru, px4=a.px4)
    print(json.dumps(b, indent=1))
