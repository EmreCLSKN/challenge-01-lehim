"""OLED (128x64, üst 16 satır sarı / alt 48 satır mavi) için minimal taş ikonları ve ekran düzeni.

Üç ikon seti (konsept): "piksel" (16x16 çizim, 2 kat), "siluet" (web panelindeki RhosGFX taşlarının
30x30 siluetleri) ve "harf" (yuvarlak içinde Türkçe harf). Siyah taş dolu, beyaz taş yalnızca çerçeve.

    python3 src/oled_taslar.py --onizleme cikti/   # üç konseptin ekran görüntülerini PNG olarak yazar
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

G, Y, SARI = 128, 64, 16   # ekran boyu; üstteki sarı şerit yüksekliği

# --------------------------------------------------------------- A: piksel (16x16)
PIKSEL = {
    "P": """
................
................
................
......####......
.....######.....
.....######.....
......####......
.....######.....
......####......
......####......
.....######.....
....########....
...##########...
...##########...
................
................""",
    "R": """
................
................
...##..##..##...
...##########...
....########....
....########....
.....######.....
.....######.....
.....######.....
.....######.....
....########....
...##########...
..############..
..############..
................
................""",
    "N": """
................
.......##.......
......####......
.....#######....
....###.#####...
...###########..
...###########..
....###..#####..
.........#####..
........######..
.......######...
......#######...
.....########...
....##########..
....##########..
................""",
    "B": """
................
.......##.......
......####......
.....###.##.....
.....##.###.....
.....######.....
......####......
.......##.......
......####......
.....######.....
....########....
...##########...
...##########...
................
................
................""",
    "Q": """
................
..#....##....#..
..#...#..#...#..
..##..####..##..
..###.####.###..
..############..
...##########...
...##########...
....########....
.....######.....
.....######.....
....########....
...##########...
..############..
..############..
................""",
    "K": """
.......##.......
......####......
.......##.......
....##.##.##....
...##########...
...##########...
....########....
....########....
.....######.....
.....######.....
....########....
...##########...
..############..
..############..
................
................""",
}

# --------------------------------------------------------------- B: RhosGFX siluetleri (30x30, tarayıcıda rasterleştirildi)
SILUET = json.loads((Path(__file__).resolve().parent / "oled_siluet.json").read_text())

HARF = {"K": "Ş", "Q": "V", "R": "K", "B": "F", "N": "A", "P": "P"}

_FT = {}


def _ft(kalin=True):
    if kalin not in _FT:
        try:
            f = cv2.freetype.createFreeType2()
            f.loadFontData("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if kalin else ""), 0)
            _FT[kalin] = f
        except Exception:
            _FT[kalin] = None
    return _FT[kalin]


def yaz(img, metin, x, taban, boy, kalin=True, hiza="orta"):
    f = _ft(kalin)
    if f is not None:
        g = f.getTextSize(metin, boy, -1)[0][0]
        x0 = x - g // 2 if hiza == "orta" else x
        f.putText(img, metin, (int(x0), taban), boy, (255, 255, 255), -1, cv2.LINE_8, True)
    else:
        o = boy / 30
        g = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, o, 1)[0][0]
        x0 = x - g // 2 if hiza == "orta" else x
        cv2.putText(img, metin, (int(x0), taban), cv2.FONT_HERSHEY_SIMPLEX, o, (255, 255, 255), 1)


def sigdir(metin, en, boy, kalin=True):
    f = _ft(kalin)
    while boy > 10 and f is not None and f.getTextSize(metin, boy, -1)[0][0] > en:
        boy -= 1
    return boy


def _maske_metin(s: str, n: int) -> np.ndarray:
    s = "".join(s.split())
    return (np.array([c == "#" for c in s[:n * n]], bool)).reshape(n, n)


def _cerceve(m: np.ndarray) -> np.ndarray:
    ic = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return m & ~ic


def ikon(tas: str, set_adi: str, boy: int = 32) -> np.ndarray:
    """tas: python-chess sembolü (büyük harf beyaz). Dönüş: boy x boy bool maske."""
    beyaz, t = tas.isupper(), tas.upper()
    if set_adi == "harf":
        img = np.zeros((boy, boy, 3), np.uint8)
        r = boy // 2 - 1
        if beyaz:
            cv2.circle(img, (boy // 2, boy // 2), r, (255, 255, 255), 2, cv2.LINE_AA)
            yaz(img, HARF[t], boy // 2, int(boy * 0.74), int(boy * 0.62))
        else:
            cv2.circle(img, (boy // 2, boy // 2), r, (255, 255, 255), -1, cv2.LINE_AA)
            yazi = np.zeros_like(img)
            yaz(yazi, HARF[t], boy // 2, int(boy * 0.74), int(boy * 0.62))
            img[yazi[:, :, 0] > 127] = 0
        return img[:, :, 0] > 127
    if set_adi == "piksel":
        m = _maske_metin(PIKSEL[t], 16)
    else:
        m = _maske_metin(SILUET[t], 30)
    m = cv2.resize(m.astype(np.uint8), (boy, boy), interpolation=cv2.INTER_NEAREST).astype(bool)
    if beyaz:
        k = max(1, boy // 16)
        ic = cv2.erode(m.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)
        m = m & ~ic
    return m


def _koy(img, m, x, y):
    h, w = m.shape
    img[y:y + h, x:x + w][m] = 255


def cember(img, m, r, aci):
    cv2.circle(img, m, r, (70, 70, 70), 1)
    cv2.ellipse(img, m, (r, r), 0, aci, aci + 110, (255, 255, 255), 3)


def tik(img, m, r):
    cv2.circle(img, m, r, (255, 255, 255), -1)
    x, y = m
    k = r / 12
    pts = np.int32([[x - 6 * k, y], [x - 2 * k, y + 5 * k], [x + 7 * k, y - 5 * k]])
    cv2.polylines(img, [pts], False, (0, 0, 0), max(2, int(3 * k)))


def ekran(durum: str, set_adi: str = "piksel", tas: str = "", hamle: str = "", kucuk: str = "",
          zaman: float | None = None) -> np.ndarray:
    """Üst sarı şerit: durum yazısı (+ dönen çember). Alt mavi alan: ikon + hamle.

    durum: bekle | sira | dusun | hamle | tik | bitti
    """
    img = np.zeros((Y, G, 3), np.uint8)
    aci = int(((zaman if zaman is not None else time.time()) * 400) % 360)
    ust = {"bekle": "TAŞLARI DİZ", "sira": "SIRA SENDE", "dusun": "DÜŞÜNÜYOR", "hamle": "BİLGİSAYAR",
           "tik": "TAMAM", "bitti": "OYUN BİTTİ", "okunuyor": "OKUNUYOR"}[durum]
    yaz(img, ust, 2, 13, 12, hiza="sol")
    if durum in ("dusun", "hamle", "okunuyor"):
        cember(img, (G - 8, 7), 5, aci)
    if durum == "hamle":           # ikon + büyük notasyon (bilgisayarın hamlesi) + altta son hamle
        _koy(img, ikon(tas, set_adi, 40), 1, SARI + 4)
        yaz(img, hamle, 86, SARI + 27, sigdir(hamle, 84, 26))
        yaz(img, kucuk, 86, Y - 1, sigdir(kucuk, 84, 12, False), kalin=False)
    elif durum == "sira":          # tik + bilgisayarın son hamlesi (ikon + notasyon)
        tik(img, (18, SARI + 24), 15)
        if tas:
            _koy(img, ikon(tas, set_adi, 26), 38, SARI + 11)
            yaz(img, hamle, 98, SARI + 30, sigdir(hamle, 58, 20))
        else:
            yaz(img, "hamleni yap", 82, SARI + 30, 13, kalin=False)
    elif durum == "tik":
        tik(img, (G // 2, SARI + 24), 18)
    elif durum in ("dusun", "okunuyor"):
        if tas:
            _koy(img, ikon(tas, set_adi, 32), 14, SARI + 8)
            yaz(img, hamle, 86, SARI + 30, sigdir(hamle, 76, 22))
        else:
            cember(img, (G // 2, SARI + 24), 16, aci)
    elif durum == "bitti":
        yaz(img, hamle or "MAT", G // 2, SARI + 28, 24)
        yaz(img, kucuk, G // 2, Y - 2, 12, kalin=False)
    else:                          # bekle
        yaz(img, kucuk or "başlangıç dizilişi", G // 2, SARI + 28, 13, kalin=False)
    return img[:, :, 0]


def acilis_ekrani(yazi: str = "başlıyor…") -> np.ndarray:
    img = np.zeros((Y, G, 3), np.uint8)
    yaz(img, "GAMBIT-EDGE", G // 2, 13, 12)
    g = img[:, :, 0]
    for i, t in enumerate("nbk"):
        _koy(g, ikon(t, "piksel", 24), 26 + i * 26, SARI + 3)
    yaz(img, yazi, G // 2, Y - 2, 12, kalin=False)
    return g


def taslar_ekrani(set_adi: str) -> np.ndarray:
    img = np.zeros((Y, G, 3), np.uint8)
    yaz(img, f"SET: {set_adi.upper()}", 2, 13, 12, hiza="sol")
    g = img[:, :, 0]
    for i, t in enumerate("KQRBNP"):
        _koy(g, ikon(t, set_adi, 20), 1 + i * 21, SARI + 2)
        _koy(g, ikon(t.lower(), set_adi, 20), 1 + i * 21, SARI + 25)
    return g


def oled_renkli(g: np.ndarray, olcek: int = 4) -> np.ndarray:
    """Önizleme: üst şerit sarı, alt alan mavi, piksel ızgarası belirgin."""
    renk = np.zeros((Y, G, 3), np.uint8)
    renk[:SARI][g[:SARI] > 127] = (0, 214, 255)
    renk[SARI:][g[SARI:] > 127] = (255, 180, 40)
    b = cv2.resize(renk, (G * olcek, Y * olcek), interpolation=cv2.INTER_NEAREST)
    b[::olcek, :] //= 3
    b[:, ::olcek] //= 3
    return cv2.copyMakeBorder(b, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(30, 30, 30))


def onizleme(klasor: Path):
    klasor.mkdir(parents=True, exist_ok=True)
    for s in ("piksel", "siluet", "harf"):
        ekranlar = [taslar_ekrani(s), ekran("hamle", s, "n", "Nf6", "son: e4", 0.3),
                    ekran("sira", s, "n", "Nf6"), ekran("hamle", s, "q", "Qxf2#", "son: Nc3", 0.7)]
        satir = [oled_renkli(e, 3) for e in ekranlar]
        ust = np.hstack(satir[:2])
        alt = np.hstack(satir[2:])
        tam = np.vstack([ust, alt])
        baslik = np.full((44, tam.shape[1], 3), 20, np.uint8)
        cv2.putText(baslik, {"piksel": "A - PIKSEL", "siluet": "B - SILUET (web taslari)", "harf": "C - HARF ROZETI"}[s],
                    (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imwrite(str(klasor / f"konsept-{s}.png"), np.vstack([baslik, tam]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onizleme", type=Path)
    ap.add_argument("--acilis", nargs="?", const="başlıyor…", help="OLED'e açılış ekranını bas")
    a = ap.parse_args()
    if a.acilis:
        import oled
        o = oled.Oled()
        o.goster(acilis_ekrani(a.acilis))
        o.birak()
    if a.onizleme:
        onizleme(a.onizleme)
