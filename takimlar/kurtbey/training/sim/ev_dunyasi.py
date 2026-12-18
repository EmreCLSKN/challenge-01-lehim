#!/usr/bin/env python3
"""Rastgele bir ev odasi (Gazebo SDF dunyasi) uretir.

Odada uc tur nesne bulunur ve her birinin iki durumu vardir:
  vana_acik / vana_kapali    : duvardaki dogalgaz vanasi (kol boruya paralel = acik, dik = kapali)
  isik_acik / isik_kapali    : ayakli lamba (acik = yanan ampul + isik kaynagi)
  perde_acik / perde_kapali  : pencere ve perde (acik = perdeler kenarda, pencere gorunur)

Her nesne modeli Gazebo "Label" eklentisiyle etiketlenir; boundingbox kamerasi bu etiketlerden
2B kutulari kendiligi uretir. Etiket degeri = sinif_no + 1 (0 arka plan).
"""
import argparse
import json
import math
import random

SINIFLAR = ["vana_acik", "vana_kapali", "isik_acik", "isik_kapali", "perde_acik", "perde_kapali"]


def renk(r, g, b, a=1.0):
    return f"{r:.3f} {g:.3f} {b:.3f} {a:.3f}"


def malzeme(rgb, emissive=None):
    r, g, b = rgb
    em = f"<emissive>{renk(*emissive)}</emissive>" if emissive else ""
    return (f"<material><ambient>{renk(r, g, b)}</ambient><diffuse>{renk(r, g, b)}</diffuse>"
            f"<specular>0.1 0.1 0.1 1</specular>{em}</material>")


def kutu(ad, boyut, poz, rgb, emissive=None):
    sx, sy, sz = boyut
    return f"""
      <visual name="{ad}">
        <pose>{' '.join(f'{v:.4f}' for v in poz)}</pose>
        <geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>
        {malzeme(rgb, emissive)}
      </visual>"""


def silindir(ad, r, l, poz, rgb, emissive=None):
    return f"""
      <visual name="{ad}">
        <pose>{' '.join(f'{v:.4f}' for v in poz)}</pose>
        <geometry><cylinder><radius>{r:.4f}</radius><length>{l:.4f}</length></cylinder></geometry>
        {malzeme(rgb, emissive)}
      </visual>"""


def kure(ad, r, poz, rgb, emissive=None):
    return f"""
      <visual name="{ad}">
        <pose>{' '.join(f'{v:.4f}' for v in poz)}</pose>
        <geometry><sphere><radius>{r:.4f}</radius></sphere></geometry>
        {malzeme(rgb, emissive)}
      </visual>"""


def carpisma(ad, boyut, poz):
    sx, sy, sz = boyut
    return f"""
      <collision name="{ad}">
        <pose>{' '.join(f'{v:.4f}' for v in poz)}</pose>
        <geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>
      </collision>"""


def sarj_istasyonu(ad, poz):
    """Drone'un kalkip indigi sarj istasyonu: koyu platform, sari H isareti, kenarda sarj kontaklari."""
    g = kutu("taban", (0.8, 0.8, 0.04), (0, 0, 0.02, 0, 0, 0), (0.12, 0.12, 0.14))
    g += kutu("cerceve", (0.84, 0.84, 0.035), (0, 0, 0.0175, 0, 0, 0), (0.95, 0.75, 0.05))
    sari = (1.0, 0.8, 0.05)
    g += kutu("h_sol", (0.06, 0.4, 0.004), (0, -0.14, 0.042, 0, 0, 0), sari)
    g += kutu("h_sag", (0.06, 0.4, 0.004), (0, 0.14, 0.042, 0, 0, 0), sari)
    g += kutu("h_orta", (0.28, 0.06, 0.004), (0, 0, 0.042, 0, 0, math.pi / 2), sari)
    for i, (x, y) in enumerate([(0.3, 0.3), (-0.3, 0.3), (0.3, -0.3), (-0.3, -0.3)]):
        g += kutu(f"kontak{i}", (0.08, 0.08, 0.006), (x, y, 0.043, 0, 0, 0), (0.75, 0.6, 0.3))
    g += carpisma("taban_c", (0.8, 0.8, 0.04), (0, 0, 0.02, 0, 0, 0))
    return model(ad, poz, g)


def model(ad, poz, gorseller, etiket=None, ek=""):
    eklenti = ""
    if etiket is not None:
        eklenti = (f'<plugin filename="gz-sim-label-system" name="gz::sim::systems::Label">'
                   f'<label>{etiket}</label></plugin>')
    return f"""
    <model name="{ad}">
      <static>true</static>
      <pose>{' '.join(f'{v:.4f}' for v in poz)}</pose>
      <link name="link">{gorseller}
      {ek}
      </link>
      {eklenti}
    </model>"""


def rastgele_renk(rng, acik=0.4, koyu=0.95):
    return tuple(rng.uniform(acik, koyu) for _ in range(3))


# ---------------------------------------------------------------- nesneler
def vana(rng, ad, poz, acik):
    """Duvara monte vana. Model cercevesi: +x duvardan odaya dogru, boru y ekseninde."""
    sari = (rng.uniform(0.85, 1.0), rng.uniform(0.65, 0.85), rng.uniform(0.0, 0.15))
    if rng.random() < 0.25:  # bazi vanalarin kolu kirmizi
        sari = (rng.uniform(0.75, 0.95), 0.08, 0.05)
    metal = (0.65, 0.62, 0.55)
    kol_l = rng.uniform(0.10, 0.16)
    g = ""
    g += kutu("govde", (0.07, 0.07, 0.07), (0.05, 0, 0, 0, 0, 0), metal)
    g += silindir("mil", 0.008, 0.05, (0.10, 0, 0, 0, math.pi / 2, 0), metal)
    if acik:   # kol boruya (y eksenine) paralel
        g += kutu("kol", (0.018, kol_l, 0.025), (0.125, kol_l * 0.35, 0, 0, 0, 0), sari)
    else:      # kol boruya dik (z ekseni)
        g += kutu("kol", (0.018, 0.025, kol_l), (0.125, 0, -kol_l * 0.35, 0, 0, 0), sari)
    sinif = 0 if acik else 1
    return model(ad, poz, g, etiket=sinif + 1), sinif


def boru(ad, poz, uzunluk):
    g = silindir("boru", 0.014, uzunluk, (0.05, 0, 0, math.pi / 2, 0, 0), (0.75, 0.72, 0.6))
    return model(ad, poz, g)


def lamba(rng, ad, poz, acik):
    """Ayakli lamba: taban, govde, abajur, ampul."""
    boy = rng.uniform(1.3, 1.7)
    abajur_r = rng.uniform(0.15, 0.24)
    abajur_rgb = rastgele_renk(rng, 0.55, 0.98)
    metal = (0.2, 0.2, 0.22) if rng.random() < 0.5 else (0.7, 0.6, 0.4)
    g = ""
    g += silindir("taban", 0.15, 0.03, (0, 0, 0.015, 0, 0, 0), metal)
    g += silindir("govde", 0.015, boy, (0, 0, boy / 2, 0, 0, 0), metal)
    ek = ""
    if acik:
        sicak = (1.0, rng.uniform(0.85, 0.97), rng.uniform(0.55, 0.8))
        g += silindir("abajur", abajur_r, 0.25, (0, 0, boy, 0, 0, 0),
                      tuple(min(1.0, c * 1.05) for c in abajur_rgb), emissive=(*sicak, 1))
        g += kure("ampul", 0.05, (0, 0, boy - 0.15, 0, 0, 0), (1, 1, 0.9), emissive=(1, 1, 0.85, 1))
        ek = f"""<light name="isik" type="point">
          <pose>0 0 {boy - 0.2:.3f} 0 0 0</pose>
          <diffuse>{renk(*sicak)}</diffuse><specular>0.2 0.2 0.2 1</specular>
          <attenuation><range>6</range><constant>0.4</constant><linear>0.15</linear><quadratic>0.05</quadratic></attenuation>
          <intensity>{rng.uniform(1.2, 2.5):.2f}</intensity><cast_shadows>false</cast_shadows>
        </light>"""
    else:
        g += silindir("abajur", abajur_r, 0.25, (0, 0, boy, 0, 0, 0), tuple(c * 0.75 for c in abajur_rgb))
        g += kure("ampul", 0.05, (0, 0, boy - 0.15, 0, 0, 0), (0.55, 0.55, 0.5))
    sinif = 2 if acik else 3
    return model(ad, poz, g, etiket=sinif + 1, ek=ek), sinif


def pencere_perde(rng, ad, poz, acik):
    """Duvardaki pencere + iki perde paneli. Model cercevesi: +x odaya dogru, pencere y-z duzleminde."""
    w = rng.uniform(1.0, 1.6)
    h = rng.uniform(1.1, 1.5)
    cerceve = (0.95, 0.95, 0.95) if rng.random() < 0.7 else (0.45, 0.3, 0.2)
    gok = (rng.uniform(0.45, 0.7), rng.uniform(0.65, 0.85), rng.uniform(0.85, 1.0))
    if rng.random() < 0.25:  # aksam / gece
        gok = (rng.uniform(0.05, 0.2), rng.uniform(0.05, 0.2), rng.uniform(0.15, 0.35))
    perde_rgb = rastgele_renk(rng, 0.25, 0.95)
    g = ""
    g += kutu("cam", (0.01, w, h), (0.005, 0, 0, 0, 0, 0), gok, emissive=(*gok, 1))
    t = 0.05
    g += kutu("c_ust", (0.04, w + 2 * t, t), (0.02, 0, h / 2 + t / 2, 0, 0, 0), cerceve)
    g += kutu("c_alt", (0.06, w + 2 * t, t), (0.03, 0, -h / 2 - t / 2, 0, 0, 0), cerceve)
    g += kutu("c_sol", (0.04, t, h), (0.02, -w / 2 - t / 2, 0, 0, 0, 0), cerceve)
    g += kutu("c_sag", (0.04, t, h), (0.02, w / 2 + t / 2, 0, 0, 0, 0), cerceve)
    g += kutu("c_orta", (0.03, 0.03, h), (0.02, 0, 0, 0, 0, 0), cerceve)
    perde_h = h + 0.35
    z = 0.1
    g += silindir("korniz", 0.015, w + 0.6, (0.12, 0, h / 2 + 0.22, math.pi / 2, 0, 0), (0.3, 0.3, 0.3))
    if acik:
        pw = rng.uniform(0.15, 0.25)
        for i, s in enumerate((-1, 1)):
            y = s * (w / 2 + 0.3 - pw / 2)
            g += kutu(f"perde{i}", (0.05, pw, perde_h), (0.1, y, z, 0, 0, 0), perde_rgb)
    else:
        aralik = rng.uniform(0.0, 0.06)
        pw = (w + 0.6) / 2 - aralik / 2
        for i, s in enumerate((-1, 1)):
            y = s * (aralik / 2 + pw / 2)
            g += kutu(f"perde{i}", (0.03, pw, perde_h), (0.1, y, z, 0, 0, 0), perde_rgb)
            # kivrim hissi icin ince seritler
            for k in range(4):
                yy = y - pw / 2 + (k + 0.5) * pw / 4
                g += kutu(f"kivrim{i}{k}", (0.012, 0.03, perde_h), (0.12, yy, z, 0, 0, 0),
                          tuple(c * 0.85 for c in perde_rgb))
    sinif = 4 if acik else 5
    return model(ad, poz, g, etiket=sinif + 1), sinif


def mobilya(rng, ad, poz):
    """Etiketsiz dikkat dagitici esyalar (masa, koltuk, dolap, kutu)."""
    tur = rng.choice(["masa", "koltuk", "dolap", "kutu", "sehpa"])
    rgb = rastgele_renk(rng, 0.2, 0.9)
    g = ""
    if tur == "masa":
        g += kutu("ust", (1.0, 0.6, 0.04), (0, 0, 0.74, 0, 0, 0), rgb)
        for i, (x, y) in enumerate([(-0.45, -0.25), (0.45, -0.25), (-0.45, 0.25), (0.45, 0.25)]):
            g += kutu(f"ayak{i}", (0.04, 0.04, 0.72), (x, y, 0.36, 0, 0, 0), rgb)
    elif tur == "koltuk":
        g += kutu("oturak", (0.8, 1.6, 0.42), (0, 0, 0.21, 0, 0, 0), rgb)
        g += kutu("sirt", (0.2, 1.6, 0.45), (-0.3, 0, 0.62, 0, 0, 0), rgb)
    elif tur == "dolap":
        g += kutu("govde", (0.5, 1.0, 1.9), (0, 0, 0.95, 0, 0, 0), rgb)
        g += kutu("kapak_cizgi", (0.01, 0.01, 1.8), (0.255, 0, 0.95, 0, 0, 0), (0.1, 0.1, 0.1))
    elif tur == "kutu":
        s = rng.uniform(0.25, 0.6)
        g += kutu("kutu", (s, s * 1.2, s), (0, 0, s / 2, 0, 0, 0), rgb)
    else:
        g += silindir("sehpa", 0.35, 0.45, (0, 0, 0.225, 0, 0, 0), rgb)
    return model(ad, poz, g)


# ---------------------------------------------------------------- dokulu odalar (2. veri turu)
# Ilk modelin dokulu vitrin evinde yaptigi hatalardan: dikey cizgili duvar kagidi ve fayans
# "perde kapali", saksi bitkisi "lamba" sanildi. Bu yuzden ikinci veri turunda odalara
# gercekci dokular ve etiketsiz "yaniltici" esyalar (kitaplik, tezgah+fayans, radyator,
# tablo, cizgili hali, bitki, TV) eklenir; model bunlarin nesne olmadigini ogrenir.
def _duvar_dokusu(rng, dk, ad, w_m, h_m):
    from dokular import boya, desenli_kagit, fayans
    r = dk.rng
    taban = rastgele_renk(rng, 0.45, 0.97)
    secim = rng.random()
    if secim < 0.3:
        img = boya(r, w_m, h_m, taban)
    elif secim < 0.6:   # tek renkli cizgili (perdeye en cok benzeyen desen)
        img = boya(r, w_m, h_m, taban, desen=True, serit_aralik=rng.uniform(0.04, 0.3),
                   serit_en=rng.uniform(0.008, 0.12), serit_kontrast=rng.uniform(0.05, 0.3))
    elif secim < 0.75:  # iki renkli cizgili
        a = rng.uniform(0.05, 0.3)
        img = boya(r, w_m, h_m, taban, desen=True, serit_aralik=a, serit_en=a * rng.uniform(0.2, 0.5),
                   serit_rgb=rastgele_renk(rng, 0.3, 0.95))
    elif secim < 0.9:
        img = desenli_kagit(r, w_m, h_m, taban, rastgele_renk(rng, 0.2, 0.9), aralik=rng.uniform(0.12, 0.4))
    else:
        img = fayans(r, w_m, h_m, rastgele_renk(rng, 0.6, 0.98), boyut=rng.uniform(0.1, 0.3), ppm=128)
    return dk.kaydet(ad, img)


def _zemin_dokusu(rng, dk, en, boy):
    from dokular import fayans, hali, parke
    r = dk.rng
    secim = rng.random()
    if secim < 0.55:
        img = parke(r, en, boy, ppm=128, taban=rastgele_renk(rng, 0.3, 0.8),
                    genislik=rng.uniform(0.08, 0.25), boy=rng.uniform(0.6, 1.6), fark=(0.85, 1.1))
    elif secim < 0.8:
        img = fayans(r, en, boy, rastgele_renk(rng, 0.4, 0.95), boyut=rng.uniform(0.3, 0.6), ppm=64)
    else:
        img = hali(r, en, boy, ppm=48, zemin=rastgele_renk(rng, 0.2, 0.7), bordur=rastgele_renk(rng),
                   serit=rastgele_renk(rng, 0.1, 0.6), motif=rastgele_renk(rng), cizgili=rng.random() < 0.5)
    return dk.kaydet("zemin", img)


def _bos_duvar_yeri(rng, en, boy, nesneler, genislik, min_uzak=1.1):
    """Etiketli nesnelerden en az min_uzak uzakta, genislik kadar bos duvar parcasi."""
    for _ in range(20):
        k = rng.randrange(4)
        x, y, yaw = duvar_noktasi(rng, en, boy, k, pay=genislik / 2 + 0.15)
        ux, uy = -math.sin(yaw), math.cos(yaw)
        uclar = [(x + s * ux * genislik / 2, y + s * uy * genislik / 2) for s in (-1, 0, 1)]
        if all(math.hypot(px - n["xyz"][0], py - n["xyz"][1]) >= min_uzak
               for px, py in uclar for n in nesneler):
            return x, y, yaw
    return None


def bitki(rng, ad, poz, uzun=None):
    """Saksi bitkisi: govdesiz calimsi (kureler) ya da uzun govdeli agacimsi (lambaya benzeyen)."""
    uzun = rng.random() < 0.45 if uzun is None else uzun
    saksi_r = rng.uniform(0.1, 0.22)
    g = silindir("saksi", saksi_r, rng.uniform(0.25, 0.45), (0, 0, 0.18, 0, 0, 0), rastgele_renk(rng, 0.2, 0.9))
    yesil = lambda: (rng.uniform(0.08, 0.35), rng.uniform(0.3, 0.65), rng.uniform(0.08, 0.3))  # noqa: E731
    if uzun:   # ince govde + tepede yaprak kumesi (ayakli lamba siluetine benzer)
        h = rng.uniform(1.0, 1.7)
        g += silindir("govde", rng.uniform(0.012, 0.03), h, (0, 0, h / 2 + 0.2, 0, 0, 0), (0.35, 0.25, 0.15))
        for j in range(rng.randint(5, 10)):
            a = rng.uniform(0, 6.28)
            rr = rng.uniform(0.0, 0.18)
            g += kure(f"yaprak{j}", rng.uniform(0.08, 0.18),
                      (rr * math.cos(a), rr * math.sin(a), h + rng.uniform(-0.15, 0.2), 0, 0, 0), yesil())
    else:
        yb = rng.uniform(0.4, 1.0)
        for j in range(rng.randint(4, 9)):
            a = j * 1.1
            g += kure(f"yaprak{j}", rng.uniform(0.1, 0.22),
                      (0.14 * math.cos(a), 0.14 * math.sin(a), yb + rng.uniform(-0.15, 0.3), 0, 0, 0), yesil())
    return model(ad, poz, g)


def lamba_yani_esyalar(rng, en, boy, nesneler):
    """3. veri turu: lambalarin hemen yanina bitki ve lambaya benzeyen etiketsiz esyalar
    (portmanto, uzun vazo, top seklinde susler). Ilk iki model bu durumda bitkiyi lamba sanabiliyordu."""
    parcalar = []
    lambalar = [n for n in nesneler if n["sinif"] in (2, 3)]
    for i, n in enumerate(lambalar):
        for k in range(rng.choice([1, 1, 2])):
            for _ in range(10):
                a, d = rng.uniform(0, 6.28), rng.uniform(0.35, 0.8)
                x, y = n["xyz"][0] + d * math.cos(a), n["xyz"][1] + d * math.sin(a)
                if abs(x) < en / 2 - 0.25 and abs(y) < boy / 2 - 0.25:
                    parcalar.append(bitki(rng, f"lbitki{i}_{k}", (x, y, 0, 0, 0, rng.uniform(0, 6.28))))
                    break
    for i in range(rng.choice([1, 2, 3])):   # odada serbest bitkiler
        x, y = rng.uniform(-en / 2 + 0.4, en / 2 - 0.4), rng.uniform(-boy / 2 + 0.4, boy / 2 - 0.4)
        parcalar.append(bitki(rng, f"sbitki{i}", (x, y, 0, 0, 0, rng.uniform(0, 6.28))))
    for i in range(rng.choice([0, 1, 2])):   # lambaya benzeyen etiketsiz esyalar
        x, y = rng.uniform(-en / 2 + 0.4, en / 2 - 0.4), rng.uniform(-boy / 2 + 0.4, boy / 2 - 0.4)
        tur = rng.choice(["portmanto", "vazo", "sus"])
        rgb = rastgele_renk(rng, 0.15, 0.9)
        if tur == "portmanto":
            h = rng.uniform(1.6, 1.85)
            g = silindir("ayak", 0.18, 0.03, (0, 0, 0.015, 0, 0, 0), rgb)
            g += silindir("direk", 0.02, h, (0, 0, h / 2, 0, 0, 0), rgb)
            for j in range(4):
                a = j * 1.57
                g += kure(f"askI{j}", 0.03, (0.12 * math.cos(a), 0.12 * math.sin(a), h - 0.1, 0, 0, 0), rgb)
                g += kutu(f"palto{j}", (0.08, 0.3, 0.6), (0.18 * math.cos(a), 0.18 * math.sin(a), h - 0.45, 0, 0, a),
                          rastgele_renk(rng, 0.1, 0.8)) if rng.random() < 0.4 else ""
        elif tur == "vazo":
            g = silindir("vazo", rng.uniform(0.08, 0.15), rng.uniform(0.5, 0.9), (0, 0, 0.35, 0, 0, 0), rgb)
            for j in range(rng.randint(3, 7)):
                h = rng.uniform(0.6, 1.1)
                g += silindir(f"dal{j}", 0.008, h, (rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0.5 + h / 2,
                                                    rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), 0), (0.45, 0.35, 0.2))
        else:   # sehpa ustunde top/kure seklinde susler
            g = silindir("sehpa", 0.25, 0.5, (0, 0, 0.25, 0, 0, 0), rgb)
            for j in range(rng.randint(1, 3)):
                g += kure(f"top{j}", rng.uniform(0.07, 0.15), (rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), 0.6, 0, 0, 0),
                          rastgele_renk(rng, 0.3, 1.0))
        parcalar.append(model(f"benzer{i}", (x, y, 0, 0, 0, rng.uniform(0, 6.28)), g))
    return parcalar


def yaniltici_esyalar(rng, dk, en, boy, tavan, nesneler):
    """Etiketsiz, dokulu, gercekci ev esyalari (model frame: +x odaya dogru, y duvar boyunca)."""
    from dokular import ahsap, dkutu, fayans, hali, kumas, tablo
    r = dk.rng
    parcalar = []
    if rng.random() < 0.55:   # acik kitaplik
        yer = _bos_duvar_yeri(rng, en, boy, nesneler, 1.0)
        if yer:
            d = dk.kaydet("kitaplik", ahsap(r, rastgele_renk(rng, 0.3, 0.85)))
            g = dkutu("arka", (0.02, 1.0, 2.0), (0.01, 0, 1.0, 0, 0, 0), d)
            g += dkutu("sol", (0.34, 0.03, 2.0), (0.17, -0.485, 1.0, 0, 0, 0), d)
            g += dkutu("sag", (0.34, 0.03, 2.0), (0.17, 0.485, 1.0, 0, 0, 0), d)
            for i in range(5):
                g += dkutu(f"raf{i}", (0.34, 0.94, 0.03), (0.17, 0, 0.1 + i * 0.48, 0, 0, 0), d)
            for i in range(4):
                yk = -0.45
                k = 0
                while yk < 0.4 - rng.random() * 0.3:
                    kw, kh = rng.uniform(0.025, 0.05), rng.uniform(0.22, 0.38)
                    g += kutu(f"kitap{i}_{k}", (0.22, kw, kh), (0.13, yk + kw / 2, 0.115 + i * 0.48 + kh / 2, 0, 0, 0),
                              rastgele_renk(rng, 0.1, 0.9))
                    yk += kw + 0.004
                    k += 1
            parcalar.append(model("kitaplik", (*yer[:2], 0, 0, 0, yer[2]), g))
    if rng.random() < 0.35:   # mutfak tezgahi + fayans
        L = rng.uniform(1.2, 2.4)
        yer = _bos_duvar_yeri(rng, en, boy, nesneler, L)
        if yer:
            dd = dk.kaydet("tezgah_dolap", ahsap(r, rastgele_renk(rng, 0.5, 0.97)))
            df = dk.kaydet("tezgah_fayans", fayans(r, L, 0.65, rastgele_renk(rng, 0.6, 0.98),
                                                   boyut=rng.uniform(0.07, 0.2)))
            g = dkutu("dolap", (0.6, L, 0.86), (0.3, 0, 0.43, 0, 0, 0), dd)
            g += kutu("ust", (0.63, L + 0.02, 0.04), (0.315, 0, 0.88, 0, 0, 0), rastgele_renk(rng, 0.1, 0.8))
            g += dkutu("fayans", (0.01, L, 0.65), (0.005, 0, 1.225, 0, 0, 0), df)
            if rng.random() < 0.6:
                g += dkutu("ust_dolap", (0.35, L, 0.7), (0.175, 0, 1.95, 0, 0, 0), dd)
            parcalar.append(model("tezgah", (*yer[:2], 0, 0, 0, yer[2]), g))
    if rng.random() < 0.35:   # radyator (dikey dilimli)
        L = rng.uniform(0.6, 1.4)
        yer = _bos_duvar_yeri(rng, en, boy, nesneler, L)
        if yer:
            rgb = (0.93, 0.93, 0.92) if rng.random() < 0.8 else rastgele_renk(rng)
            g = kutu("govde", (0.05, L, 0.55), (0.05, 0, 0.45, 0, 0, 0), tuple(c * 0.9 for c in rgb))
            n = int(L / 0.06)
            for i in range(n):
                g += kutu(f"dilim{i}", (0.09, 0.035, 0.6), (0.07, -L / 2 + (i + 0.5) * L / n, 0.45, 0, 0, 0), rgb)
            parcalar.append(model("radyator", (*yer[:2], 0, 0, 0, yer[2]), g))
    for i in range(rng.choice([0, 1, 1, 2])):   # tablo
        w = rng.uniform(0.4, 1.0)
        yer = _bos_duvar_yeri(rng, en, boy, nesneler, w, min_uzak=0.9)
        if yer:
            d = dk.kaydet(f"tablo{i}", tablo(r))
            h = w * rng.uniform(0.6, 0.9)
            z = rng.uniform(1.3, 1.9)
            g = kutu("cerceve", (0.03, w + 0.06, h + 0.06), (0.015, 0, z, 0, 0, 0), rastgele_renk(rng, 0.1, 0.9))
            g += dkutu("resim", (0.005, w, h), (0.033, 0, z, 0, 0, 0), d)
            parcalar.append(model(f"tablo{i}", (*yer[:2], 0, 0, 0, yer[2]), g))
    for i in range(rng.choice([0, 1, 1, 2])):   # saksi bitkisi
        yer = _bos_duvar_yeri(rng, en, boy, nesneler, 0.6, min_uzak=0.9)
        if yer:
            g = silindir("saksi", rng.uniform(0.12, 0.2), 0.38, (0.3, 0, 0.19, 0, 0, 0), rastgele_renk(rng, 0.3, 0.9))
            yb = rng.uniform(0.45, 1.1)
            for j in range(rng.randint(4, 8)):
                a = j * 1.1
                g += kure(f"yaprak{j}", rng.uniform(0.1, 0.2),
                          (0.3 + 0.13 * math.cos(a), 0.13 * math.sin(a), yb + rng.uniform(-0.1, 0.25), 0, 0, 0),
                          (rng.uniform(0.1, 0.3), rng.uniform(0.35, 0.6), rng.uniform(0.1, 0.25)))
            parcalar.append(model(f"bitki{i}", (*yer[:2], 0, 0, 0, yer[2]), g))
    if rng.random() < 0.3:   # TV unitesi
        yer = _bos_duvar_yeri(rng, en, boy, nesneler, 1.8)
        if yer:
            d = dk.kaydet("tv_unite", ahsap(r, rastgele_renk(rng, 0.2, 0.7)))
            g = dkutu("unite", (0.42, 1.8, 0.48), (0.21, 0, 0.24, 0, 0, 0), d)
            g += kutu("tv", (0.05, 1.2, 0.7), (0.12, 0, 0.9, 0, 0, 0), (0.03, 0.03, 0.035))
            parcalar.append(model("tv", (*yer[:2], 0, 0, 0, yer[2]), g))
    if rng.random() < 0.5:   # hali
        w, h = rng.uniform(1.2, 2.2), rng.uniform(1.6, 3.0)
        d = dk.kaydet("hali", hali(r, w, h, ppm=64, zemin=rastgele_renk(rng, 0.2, 0.8), bordur=rastgele_renk(rng),
                                   serit=rastgele_renk(rng, 0.1, 0.6), motif=rastgele_renk(rng),
                                   cizgili=rng.random() < 0.5))
        g = dkutu("hali", (w, h, 0.012), (0, 0, 0.006, 0, 0, 0), d)
        parcalar.append(model("hali", (rng.uniform(-en / 4, en / 4), rng.uniform(-boy / 4, boy / 4), 0, 0, 0,
                                       rng.uniform(0, 3.14)), g))
    if rng.random() < 0.4:   # kumas kaplama koltuk (mobilya() duz renklisine ek olarak)
        yer = _bos_duvar_yeri(rng, en, boy, nesneler, 2.0)
        if yer:
            d = dk.kaydet("koltuk", kumas(r, rastgele_renk(rng, 0.15, 0.8)))
            g = dkutu("oturak", (0.9, 2.0, 0.42), (0.45, 0, 0.21, 0, 0, 0), d, 0.95)
            g += dkutu("sirt", (0.2, 2.0, 0.42), (0.1, 0, 0.63, 0, 0, 0), d, 0.95)
            parcalar.append(model("koltuk2", (*yer[:2], 0, 0, 0, yer[2]), g))
    return parcalar


def zor_esyalar(rng, dk, en, boy, nesneler):
    """4. veri turu: modelin karistirdigi etiketsiz seyler, etiketli nesnelerin hemen yaninda.
    (1) vananin arkasinda/cevresinde fayans paneli ve tezgah (fayans 'perde kapali' sanilmisti),
    (2) yastikli kumas koltuklar, perde kumasina benzeyen acik renkli yastiklar ('perde acik' sanilmisti).
    Bitkiler lamba_yani_esyalar() ile eklenir."""
    from dokular import dkutu, fayans, kumas
    r = dk.rng
    parcalar = []
    for i, n in enumerate(nesneler):
        if n["sinif"] in (0, 1) and rng.random() < 0.7:
            x, y, z = n["xyz"]
            L, h = rng.uniform(1.0, 2.6), rng.uniform(0.5, 1.1)
            df = dk.kaydet(f"vfayans{i}", fayans(r, L, h, rastgele_renk(rng, 0.65, 0.98), boyut=rng.uniform(0.06, 0.2)))
            zc = min(max(z + rng.uniform(-0.25, 0.25), h / 2 + 0.3), 2.3)
            g = dkutu("fayans", (0.008, L, h), (0.004, rng.uniform(-0.3, 0.3), zc, 0, 0, 0), df)
            if rng.random() < 0.5 and zc - h / 2 > 0.6:   # altinda tezgah
                tz = zc - h / 2
                g += kutu("tezgah", (0.6, L, 0.04), (0.3, 0, tz, 0, 0, 0), rastgele_renk(rng, 0.2, 0.8))
                g += kutu("dolap", (0.58, L, tz - 0.04), (0.29, 0, (tz - 0.04) / 2, 0, 0, 0), rastgele_renk(rng, 0.5, 0.95))
            parcalar.append(model(f"vfayans{i}", (x, y, 0, 0, 0, n["yaw"]), g))
    for i in range(rng.choice([1, 1, 2])):
        yer = _bos_duvar_yeri(rng, en, boy, nesneler, 2.0, min_uzak=0.6)
        if not yer:
            continue
        d = dk.kaydet(f"ykoltuk{i}", kumas(r, rastgele_renk(rng, 0.15, 0.7)))
        g = dkutu("oturak", (0.9, 2.0, 0.42), (0.45, 0, 0.21, 0, 0, 0), d, 0.95)
        g += dkutu("sirt", (0.2, 2.0, 0.45), (0.1, 0, 0.64, 0, 0, 0), d, 0.95)
        for j in range(rng.randint(2, 4)):
            renk = (rng.uniform(0.8, 1.0), rng.uniform(0.75, 0.95), rng.uniform(0.5, 0.9)) if rng.random() < 0.6 \
                else rastgele_renk(rng, 0.3, 1.0)
            s = rng.uniform(0.35, 0.5)
            g += kutu(f"yastik{j}", (0.12, s, s), (0.28, -0.7 + j * 0.47 + rng.uniform(-0.05, 0.05), 0.42 + s / 2, 0,
                                                    rng.uniform(-0.25, -0.05), rng.uniform(-0.2, 0.2)), renk)
        parcalar.append(model(f"ykoltuk{i}", (*yer[:2], 0, 0, 0, yer[2]), g))
    return parcalar


# ---------------------------------------------------------------- dunya
def duvar_noktasi(rng, en, boy, kenar, pay=0.6):
    """Odanin duvarlarindan birinde (kenar: 0..3) bir nokta ve odaya bakan yaw dondurur."""
    if kenar == 0:   # x = -en/2 duvari, oda +x yonunde
        return -en / 2, rng.uniform(-boy / 2 + pay, boy / 2 - pay), 0.0
    if kenar == 1:   # x = +en/2
        return en / 2, rng.uniform(-boy / 2 + pay, boy / 2 - pay), math.pi
    if kenar == 2:   # y = -boy/2
        return rng.uniform(-en / 2 + pay, en / 2 - pay), -boy / 2, math.pi / 2
    return rng.uniform(-en / 2 + pay, en / 2 - pay), boy / 2, -math.pi / 2


def dunya_uret(tohum, cikti_sdf, bilgi_json=None, kamera_w=640, kamera_h=480, hfov=1.2, px4=False,
               dokulu=False, bitkili=False, zor=False):
    """px4=True: PX4 SITL drone'unun ucabilecegi dunya (fizik, sensor eklentileri, sarj istasyonu,
    disaridan takip kamerasi). px4=False: yalnizca veri uretimi icin hafif dunya.
    dokulu=True: duvar/zemin dokulari ve etiketsiz yaniltici esyalar eklenir (2. veri turu)."""
    rng = random.Random(tohum)
    en = rng.uniform(4.0, 7.0)
    boy = rng.uniform(3.5, 6.0)
    tavan = rng.uniform(2.5, 3.0)
    duvar_rgb = rastgele_renk(rng, 0.55, 0.97)
    zemin_rgb = rastgele_renk(rng, 0.25, 0.8)
    ortam = rng.uniform(0.25, 0.6)

    parcalar = []
    nesneler = []  # kamera hedefleri icin

    # zemin, tavan, duvarlar
    g = kutu("tavan", (en, boy, 0.02), (0, 0, tavan + 0.01, 0, 0, 0), (0.95, 0.95, 0.95))
    duvarlar = [("d0", (0.1, boy, tavan), (-en / 2 - 0.05, 0, tavan / 2, 0, 0, 0), boy),
                ("d1", (0.1, boy, tavan), (en / 2 + 0.05, 0, tavan / 2, 0, 0, 0), boy),
                ("d2", (en, 0.1, tavan), (0, -boy / 2 - 0.05, tavan / 2, 0, 0, 0), en),
                ("d3", (en, 0.1, tavan), (0, boy / 2 + 0.05, tavan / 2, 0, 0, 0), en)]
    if dokulu:
        from dokular import Dokular, dkutu
        import os
        drng = random.Random(tohum * 104729 + 3)   # nesne yerlesimini degistirmeyen ayri uretec
        dk = Dokular(os.path.join(os.path.dirname(os.path.abspath(cikti_sdf)), "dokular"), tohum)
        g += dkutu("zemin", (en, boy, 0.02), (0, 0, -0.01, 0, 0, 0), _zemin_dokusu(drng, dk, en, boy), 0.6)
        ortak = _duvar_dokusu(drng, dk, "duvar", max(en, boy), tavan)
        for ad, boyut, poz, uz in duvarlar:   # duvarlarin cogu ayni, bazen biri farkli (vurgu duvari)
            d = _duvar_dokusu(drng, dk, ad, uz, tavan) if drng.random() < 0.3 else ortak
            g += dkutu(ad, boyut, poz, d)
    else:
        g += kutu("zemin", (en, boy, 0.02), (0, 0, -0.01, 0, 0, 0), zemin_rgb)
        for ad, boyut, poz, _ in duvarlar:
            g += kutu(ad, boyut, poz, duvar_rgb)
    if px4:  # gercek drone icin zemin, tavan ve duvarlar fiziksel olmali
        g += carpisma("zemin_c", (en + 1, boy + 1, 0.1), (0, 0, -0.05, 0, 0, 0))
        g += carpisma("tavan_c", (en, boy, 0.02), (0, 0, tavan + 0.01, 0, 0, 0))
        g += carpisma("d0_c", (0.1, boy, tavan), (-en / 2 - 0.05, 0, tavan / 2, 0, 0, 0))
        g += carpisma("d1_c", (0.1, boy, tavan), (en / 2 + 0.05, 0, tavan / 2, 0, 0, 0))
        g += carpisma("d2_c", (en, 0.1, tavan), (0, -boy / 2 - 0.05, tavan / 2, 0, 0, 0))
        g += carpisma("d3_c", (en, 0.1, tavan), (0, boy / 2 + 0.05, tavan / 2, 0, 0, 0))
    parcalar.append(model("oda", (0, 0, 0, 0, 0, 0), g))

    kenarlar = [0, 1, 2, 3]
    rng.shuffle(kenarlar)

    # vanalar (1-2 adet)
    for i in range(rng.choice([1, 1, 2])):
        k = kenarlar[i % 4]
        x, y, yaw = duvar_noktasi(rng, en, boy, k)
        z = rng.uniform(0.5, 1.4)
        acik = rng.random() < 0.5
        boru_l = rng.uniform(0.4, 1.0)
        parcalar.append(boru(f"boru{i}", (x, y, z, 0, 0, yaw), boru_l))
        sdf, sinif = vana(rng, f"vana{i}", (x, y, z, 0, 0, yaw), acik)
        parcalar.append(sdf)
        nesneler.append({"ad": f"vana{i}", "sinif": sinif, "xyz": [x, y, z], "yaw": yaw})

    # pencere + perde (1-2 adet)
    for i in range(rng.choice([1, 1, 2])):
        k = kenarlar[(i + 1) % 4]
        x, y, yaw = duvar_noktasi(rng, en, boy, k, pay=1.0)
        z = rng.uniform(1.3, 1.6)
        acik = rng.random() < 0.5
        sdf, sinif = pencere_perde(rng, f"pencere{i}", (x, y, z, 0, 0, yaw), acik)
        parcalar.append(sdf)
        nesneler.append({"ad": f"pencere{i}", "sinif": sinif, "xyz": [x, y, z], "yaw": yaw})

    # lambalar (1-2 adet), kosele yakin
    for i in range(rng.choice([1, 1, 2])):
        x = rng.choice([-1, 1]) * (en / 2 - rng.uniform(0.35, 0.9))
        y = rng.choice([-1, 1]) * (boy / 2 - rng.uniform(0.35, 0.9))
        acik = rng.random() < 0.5
        sdf, sinif = lamba(rng, f"lamba{i}", (x, y, 0, 0, 0, rng.uniform(0, 6.28)), acik)
        parcalar.append(sdf)
        nesneler.append({"ad": f"lamba{i}", "sinif": sinif, "xyz": [x, y, 1.2], "yaw": 0.0})

    # mobilyalar
    for i in range(rng.randint(2, 5)):
        x = rng.uniform(-en / 2 + 0.8, en / 2 - 0.8)
        y = rng.uniform(-boy / 2 + 0.8, boy / 2 - 0.8)
        if px4:  # sarj istasyonunun (oda ortasi) cevresini bos birak
            for _ in range(20):
                if math.hypot(x, y) > 1.4:
                    break
                x = rng.uniform(-en / 2 + 0.8, en / 2 - 0.8)
                y = rng.uniform(-boy / 2 + 0.8, boy / 2 - 0.8)
            else:
                continue
        parcalar.append(mobilya(rng, f"esya{i}", (x, y, 0, 0, 0, rng.uniform(0, 6.28))))

    if dokulu:
        parcalar += yaniltici_esyalar(drng, dk, en, boy, tavan, nesneler)
        if bitkili:
            parcalar += lamba_yani_esyalar(drng, en, boy, nesneler)
        if zor:
            parcalar += zor_esyalar(drng, dk, en, boy, nesneler)

    if px4:
        parcalar.append(sarj_istasyonu("sarj_istasyonu", (0, 0, 0, 0, 0, 0)))

    # tavan isigi (her zaman var; odanin genel aydinlatmasi)
    tavan_isik = rng.uniform(0.5, 1.3)

    kamera = f"""
    <model name="kamera">
      <static>true</static>
      <pose>0 0 1.5 0 0 0</pose>
      <link name="link">
        <sensor name="bbox_kamera" type="boundingbox_camera">
          <topic>kamera/kutular</topic>
          <update_rate>15</update_rate>
          <always_on>true</always_on>
          <camera>
            <box_type>2d</box_type>
            <horizontal_fov>{hfov}</horizontal_fov>
            <image><width>{kamera_w}</width><height>{kamera_h}</height></image>
            <clip><near>0.05</near><far>30</far></clip>
          </camera>
        </sensor>
        <!-- boundingbox_camera yayinladigi goruntunun uzerine yesil kutu cizer; egitim icin
             ayni konum/lens ile temiz goruntu veren ikinci (normal) kamera -->
        <sensor name="rgb_kamera" type="camera">
          <topic>kamera/goruntu</topic>
          <update_rate>15</update_rate>
          <always_on>true</always_on>
          <camera>
            <horizontal_fov>{hfov}</horizontal_fov>
            <image><width>{kamera_w}</width><height>{kamera_h}</height></image>
            <clip><near>0.05</near><far>30</far></clip>
          </camera>
        </sensor>
      </link>
    </model>"""

    if px4:
        # veri kamerasi yerine drone'u disaridan izleyen takip kamerasi (konumu ucus sirasinda guncellenir)
        kamera = """
    <model name="takip_kamera">
      <static>true</static>
      <pose>-2 -2 2 0 0.5 0.78</pose>
      <link name="link">
        <sensor name="takip" type="camera">
          <topic>takip/kamera</topic>
          <update_rate>12</update_rate>
          <always_on>true</always_on>
          <camera>
            <horizontal_fov>1.4</horizontal_fov>
            <image><width>960</width><height>540</height></image>
            <clip><near>0.05</near><far>30</far></clip>
          </camera>
        </sensor>
      </link>
    </model>"""
        fizik = ("<physics type=\"ode\"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor>"
                 "<real_time_update_rate>250</real_time_update_rate></physics>")
        ek_eklenti = """
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-air-pressure-system" name="gz::sim::systems::AirPressure"/>
    <plugin filename="gz-sim-magnetometer-system" name="gz::sim::systems::Magnetometer"/>
    <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>
    <plugin filename="gz-sim-apply-link-wrench-system" name="gz::sim::systems::ApplyLinkWrench"/>
    <gravity>0 0 -9.8</gravity>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic"/>
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model><world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>41.0257</latitude_deg><longitude_deg>28.8897</longitude_deg><elevation>40</elevation>
    </spherical_coordinates>"""
    else:
        fizik = ("<physics type=\"ode\"><max_step_size>0.01</max_step_size>"
                 "<real_time_factor>1.0</real_time_factor></physics>")
        ek_eklenti = ""

    sdf = f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="ev">
    {fizik}
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>{ek_eklenti}
    <scene>
      <ambient>{ortam:.2f} {ortam:.2f} {ortam:.2f} 1</ambient>
      <background>0.2 0.2 0.2 1</background>
      <shadows>false</shadows>
      <grid>false</grid>
    </scene>
    <light name="tavan_isigi" type="point">
      <pose>0 0 {tavan - 0.1:.2f} 0 0 0</pose>
      <diffuse>0.95 0.95 0.9 1</diffuse><specular>0.1 0.1 0.1 1</specular>
      <attenuation><range>15</range><constant>0.5</constant><linear>0.05</linear><quadratic>0.01</quadratic></attenuation>
      <intensity>{tavan_isik:.2f}</intensity><cast_shadows>false</cast_shadows>
    </light>
    {''.join(parcalar)}
    {kamera}
  </world>
</sdf>
"""
    with open(cikti_sdf, "w") as f:
        f.write(sdf)
    bilgi = {"tohum": tohum, "en": en, "boy": boy, "tavan": tavan, "nesneler": nesneler,
             "kamera": {"w": kamera_w, "h": kamera_h, "hfov": hfov}}
    if bilgi_json:
        with open(bilgi_json, "w") as f:
            json.dump(bilgi, f, indent=1)
    return bilgi


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--cikti", default="ev.sdf")
    ap.add_argument("--bilgi", default="ev.json")
    ap.add_argument("--px4", action="store_true")
    ap.add_argument("--dokulu", action="store_true")
    a = ap.parse_args()
    b = dunya_uret(a.tohum, a.cikti, a.bilgi, px4=a.px4, dokulu=a.dokulu)
    print(json.dumps(b, indent=1))
