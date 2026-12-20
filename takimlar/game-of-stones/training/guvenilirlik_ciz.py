#!/usr/bin/env python3
"""docs/kalibrasyon_raporu.json verisinden docs/guvenilirlik_egrisi.png üretir (G-34 / K-30).

Saf Pillow (2x süperörnekleme + LANCZOS) kullanır; matplotlib veya ek paket gerektirmez.
Sol panel: Kalibrasyon öncesi (T=1.0) vs. sonrası (T_kalibre) güvenilirlik diyagramı ve kutu
örnek yoğunluğu.
Sağ panel: Risk-kapsam eğrisi, eşiksiz taban riski, seçilen çalışma noktası ve AURC/AUROC özeti.

Komut satırı yolları çalışma dizini içinde olmalıdır (S8707).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

_RESAMPLING = getattr(Image, "Resampling", Image)
_LANCZOS = _RESAMPLING.LANCZOS

OLCEK = 2
GENISLIK = 1600
YUKSEKLIK = 740

RENK_ARKA = (255, 255, 255)
RENK_PANEL = (250, 251, 253)
RENK_IZGARA = (226, 232, 240)
RENK_EKSEN = (71, 85, 105)
RENK_METIN = (15, 23, 42)
RENK_ALT_METIN = (71, 85, 105)
RENK_ONCE = (217, 119, 6)
RENK_SONRA = (29, 78, 216)
RENK_RISK = (15, 118, 110)
RENK_RISK_DOLGU = (204, 251, 241)
RENK_TABAN = (220, 38, 38)
RENK_IDEAL = (148, 163, 184)
RENK_HIST = (219, 234, 254)
RENK_HIST_KENAR = (147, 197, 253)
RENK_KUTU = (255, 255, 255)
RENK_KUTU_KENAR = (203, 213, 225)

F_ETIKET = "etiket"
F_KUCUK = "kucuk"

FONT_ADAY_NORMAL = (
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
FONT_ADAY_KALIN = (
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def guvenli_yol_coz(yol: Path | str, kok: Path | None = None) -> Path:
    """CLI yolunu çalışma kökü içinde kanonikleştirir (path traversal engeli)."""
    taban = os.path.realpath(str(kok if kok is not None else Path.cwd()))
    aday = os.path.realpath(os.path.join(taban, str(yol)))
    if aday != taban and not aday.startswith(taban + os.sep):
        raise ValueError(f"Güvenlik: çalışma dizini dışındaki yola erişim reddedildi: {yol}")
    return Path(aday)


def _s(deger: float) -> int:
    return int(round(deger * OLCEK))


def _font_yukle(boyut: int, kalin: bool = False) -> ImageFont.ImageFont:
    adaylar = FONT_ADAY_KALIN if kalin else FONT_ADAY_NORMAL
    for yol in adaylar:
        if Path(yol).is_file():
            try:
                return ImageFont.truetype(yol, _s(boyut))
            except OSError:
                continue
    return ImageFont.load_default()


def _metin_boyutu(ciz: ImageDraw.ImageDraw, metin: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    x0, y0, x1, y1 = ciz.textbbox((0, 0), metin, font=font)
    return x1 - x0, y1 - y0


def _kesikli_cizgi(
    ciz: ImageDraw.ImageDraw,
    p0: tuple[int, int],
    p1: tuple[int, int],
    renk: tuple[int, int, int],
    kalinlik: int = 2,
    desen: tuple[int, int] = (12, 8),
) -> None:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    uzunluk = math.hypot(dx, dy)
    if uzunluk <= 0:
        return
    parca, bosluk = desen
    adim = parca + bosluk
    mesafe = 0.0
    while mesafe < uzunluk:
        t0 = mesafe / uzunluk
        t1 = min((mesafe + parca) / uzunluk, 1.0)
        q0 = (int(round(p0[0] + dx * t0)), int(round(p0[1] + dy * t0)))
        q1 = (int(round(p0[0] + dx * t1)), int(round(p0[1] + dy * t1)))
        ciz.line([q0, q1], fill=renk, width=kalinlik)
        mesafe += adim


def _esle(val: float, v_min: float, v_max: float, p_min: int, p_max: int) -> int:
    oran = (val - v_min) / max(v_max - v_min, 1e-12)
    return int(round(p_min + oran * (p_max - p_min)))


def _panel_cerceve_ciz(
    ciz: ImageDraw.ImageDraw,
    kutu: tuple[int, int, int, int],
    baslik: str,
    x_etiket: str,
    y_etiket: str,
    fontlar: dict[str, ImageFont.ImageFont],
) -> None:
    x0, y0, x1, y1 = kutu
    ciz.rectangle([x0, y0, x1, y1], fill=RENK_PANEL, outline=RENK_EKSEN, width=_s(1.5))

    bw, _ = _metin_boyutu(ciz, baslik, fontlar["panel"])
    ciz.text(((x0 + x1 - bw) // 2, y0 - _s(34)), baslik, fill=RENK_METIN, font=fontlar["panel"])

    xw, _ = _metin_boyutu(ciz, x_etiket, fontlar["eksen"])
    ciz.text(((x0 + x1 - xw) // 2, y1 + _s(38)), x_etiket, fill=RENK_METIN, font=fontlar["eksen"])

    ciz.text((x0, y0 - _s(17)), y_etiket, fill=RENK_ALT_METIN, font=fontlar[F_KUCUK])


def _guvenilirlik_serisi_ciz(
    ciz: ImageDraw.ImageDraw,
    kutular: list[dict],
    alan: tuple[int, int, int, int],
    renk: tuple[int, int, int],
    kare: bool,
) -> None:
    x0, y0, x1, y1 = alan
    noktalar: list[tuple[int, int]] = []
    for k in kutular:
        if k.get("adet", 0) > 0 and k.get("ort_guven") is not None and k.get("dogruluk") is not None:
            px = _esle(float(k["ort_guven"]), 0.0, 1.0, x0, x1)
            py = _esle(float(k["dogruluk"]), 0.0, 1.0, y1, y0)
            noktalar.append((px, py))

    if len(noktalar) >= 2:
        ciz.line(noktalar, fill=renk, width=_s(3.0), joint="curve")
    r = _s(5.5)
    for px, py in noktalar:
        if kare:
            ciz.rectangle([px - r, py - r, px + r, py + r], fill=renk, outline=RENK_KUTU, width=_s(1.5))
        else:
            ciz.ellipse([px - r, py - r, px + r, py + r], fill=renk, outline=RENK_KUTU, width=_s(1.5))


def _lejant_sembol_ciz(
    ciz: ImageDraw.ImageDraw,
    sx0: int,
    sx1: int,
    cy: int,
    renk: tuple[int, int, int],
    sekil: str,
) -> None:
    if sekil == "kesikli":
        _kesikli_cizgi(ciz, (sx0, cy), (sx1, cy), renk, kalinlik=_s(2), desen=(_s(5), _s(4)))
        return
    if sekil == "kutu":
        ciz.rectangle([sx0, cy - _s(6), sx1, cy + _s(6)], fill=RENK_HIST, outline=renk, width=_s(1.2))
        return
    ciz.line([(sx0, cy), (sx1, cy)], fill=renk, width=_s(2.8))
    mx = (sx0 + sx1) // 2
    r = _s(4.5)
    if sekil == "kare":
        ciz.rectangle([mx - r, cy - r, mx + r, cy + r], fill=renk)
    else:
        ciz.ellipse([mx - r, cy - r, mx + r, cy + r], fill=renk)


def _sol_lejant_ciz(
    ciz: ImageDraw.ImageDraw,
    sic: dict,
    konum: tuple[int, int],
    fontlar: dict[str, ImageFont.ImageFont],
) -> None:
    lejant = [
        (RENK_IDEAL, "İdeal kalibrasyon (y = x)", "kesikli"),
        (RENK_ONCE, f"Önce  (T={sic['T_once']:.2f}, ECE=%{sic['ece_once'] * 100:.2f})", "kare"),
        (RENK_SONRA, f"Sonra (T={sic['T_kalibre']:.3f}, ECE=%{sic['ece_sonra'] * 100:.2f})", "daire"),
        (RENK_HIST_KENAR, "Kutu örnek yoğunluğu (kalibre)", "kutu"),
    ]
    lx0, ly0 = konum
    satir_yuk = _s(24)
    gen = max(_metin_boyutu(ciz, m, fontlar[F_ETIKET])[0] for _, m, _ in lejant) + _s(56)
    yuk = len(lejant) * satir_yuk + _s(18)
    ciz.rounded_rectangle(
        [lx0, ly0, lx0 + gen, ly0 + yuk],
        radius=_s(8),
        fill=RENK_KUTU,
        outline=RENK_KUTU_KENAR,
        width=_s(1.2),
    )
    for i, (renk, metin, sekil) in enumerate(lejant):
        cy = ly0 + _s(10) + i * satir_yuk + satir_yuk // 2
        _lejant_sembol_ciz(ciz, lx0 + _s(12), lx0 + _s(34), cy, renk, sekil)
        _, mh = _metin_boyutu(ciz, metin, fontlar[F_ETIKET])
        ciz.text((lx0 + _s(42), cy - mh // 2), metin, fill=RENK_METIN, font=fontlar[F_ETIKET])


def _kutu_histogrami_ciz(
    ciz: ImageDraw.ImageDraw,
    kutular: list[dict],
    toplam: int,
    alan: tuple[int, int, int, int],
    font_kucuk: ImageFont.ImageFont,
) -> None:
    x0, y0, x1, y1 = alan
    payda = max(toplam, 1)
    for k in kutular:
        adet = int(k.get("adet", 0))
        if adet <= 0:
            continue
        bx0 = _esle(float(k["alt"]), 0.0, 1.0, x0, x1) + _s(3)
        bx1 = _esle(float(k["ust"]), 0.0, 1.0, x0, x1) - _s(3)
        yukseklik_orani = min((adet / payda) * 0.45, 0.40)
        # Çok az örnekli kutuda yükseklik 1 pikselin altına düşüp y0 > y1 olmasın.
        by0 = min(_esle(yukseklik_orani, 0.0, 1.0, y1, y0), y1 - _s(2))
        ciz.rectangle([bx0, by0, bx1, y1 - _s(1)], fill=RENK_HIST, outline=RENK_HIST_KENAR, width=_s(1))
        if adet >= 10:
            etiket = f"n={adet}"
            ew, eh = _metin_boyutu(ciz, etiket, font_kucuk)
            ciz.text(((bx0 + bx1 - ew) // 2, by0 - eh - _s(4)), etiket, fill=RENK_ALT_METIN, font=font_kucuk)


def _sol_panel_ciz(
    ciz: ImageDraw.ImageDraw,
    rapor: dict,
    alan: tuple[int, int, int, int],
    fontlar: dict[str, ImageFont.ImageFont],
) -> None:
    x0, y0, x1, y1 = alan
    _panel_cerceve_ciz(
        ciz,
        alan,
        "1. Güvenilirlik Diyagramı (Kalibrasyon Öncesi vs. Sonrası)",
        "Ortalama Tahmin Güveni",
        "Gözlenen Doğruluk",
        fontlar,
    )

    for adim in range(0, 11, 2):
        val = adim / 10.0
        px = _esle(val, 0.0, 1.0, x0, x1)
        py = _esle(val, 0.0, 1.0, y1, y0)
        if 0 < adim < 10:
            ciz.line([(px, y0), (px, y1)], fill=RENK_IZGARA, width=_s(1))
            ciz.line([(x0, py), (x1, py)], fill=RENK_IZGARA, width=_s(1))
        xt = f"{val:.1f}"
        tw, _ = _metin_boyutu(ciz, xt, fontlar[F_ETIKET])
        ciz.text((px - tw // 2, y1 + _s(10)), xt, fill=RENK_ALT_METIN, font=fontlar[F_ETIKET])
        yt = f"%{int(round(val * 100))}"
        yw, yh = _metin_boyutu(ciz, yt, fontlar[F_ETIKET])
        ciz.text((x0 - yw - _s(10), py - yh // 2), yt, fill=RENK_ALT_METIN, font=fontlar[F_ETIKET])

    _kutu_histogrami_ciz(
        ciz, rapor["guvenilirlik_kutulari_sonra"], int(rapor.get("val_ornek_sayisi", 1)), alan, fontlar[F_KUCUK]
    )
    _kesikli_cizgi(ciz, (x0, y1), (x1, y0), RENK_IDEAL, kalinlik=_s(2), desen=(_s(8), _s(6)))
    _guvenilirlik_serisi_ciz(ciz, rapor["guvenilirlik_kutulari_once"], alan, RENK_ONCE, kare=True)
    _guvenilirlik_serisi_ciz(ciz, rapor["guvenilirlik_kutulari_sonra"], alan, RENK_SONRA, kare=False)
    _sol_lejant_ciz(ciz, rapor["sicaklik_olcekleme"], (x0 + _s(16), y0 + _s(16)), fontlar)


def _sag_panel_ciz(
    ciz: ImageDraw.ImageDraw,
    rapor: dict,
    alan: tuple[int, int, int, int],
    fontlar: dict[str, ImageFont.ImageFont],
) -> None:
    x0, y0, x1, y1 = alan
    egri = rapor["risk_kapsam_egrisi"]
    ene = rapor["enerji_esigi"]

    _panel_cerceve_ciz(
        ciz,
        alan,
        "2. Risk–Kapsam Eğrisi (Seçici Hata Riski)",
        "Kapsam — Kabul Edilen Oran (%)",
        "Seçici Hata Riski (%)",
        fontlar,
    )

    maks_risk = max(max(float(n["risk"]) for n in egri), 1.0 - float(ene["val_tum_dogruluk"]))
    y_ust = max(0.08, math.ceil(maks_risk * 125.0 / 2.0) * 2.0 / 100.0)

    for kap in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        px = _esle(kap, 0.5, 1.0, x0, x1)
        if 0.5 < kap < 1.0:
            ciz.line([(px, y0), (px, y1)], fill=RENK_IZGARA, width=_s(1))
        xt = f"%{int(round(kap * 100))}"
        tw, _ = _metin_boyutu(ciz, xt, fontlar[F_ETIKET])
        ciz.text((px - tw // 2, y1 + _s(10)), xt, fill=RENK_ALT_METIN, font=fontlar[F_ETIKET])

    adim_sayisi = 4
    for i in range(adim_sayisi + 1):
        rv = y_ust * i / adim_sayisi
        py = _esle(rv, 0.0, y_ust, y1, y0)
        if 0 < i < adim_sayisi:
            ciz.line([(x0, py), (x1, py)], fill=RENK_IZGARA, width=_s(1))
        yt = f"%{rv * 100:.1f}"
        yw, yh = _metin_boyutu(ciz, yt, fontlar[F_ETIKET])
        ciz.text((x0 - yw - _s(10), py - yh // 2), yt, fill=RENK_ALT_METIN, font=fontlar[F_ETIKET])

    noktalar = [
        (_esle(float(n["gercek_kapsam"]), 0.5, 1.0, x0, x1), _esle(float(n["risk"]), 0.0, y_ust, y1, y0))
        for n in egri
    ]
    if len(noktalar) >= 2:
        poligon = [(noktalar[0][0], y1 - _s(1))] + noktalar + [(noktalar[-1][0], y1 - _s(1))]
        ciz.polygon(poligon, fill=RENK_RISK_DOLGU)
        ciz.line(noktalar, fill=RENK_RISK, width=_s(3.2), joint="curve")

    r = _s(4.8)
    for px, py in noktalar:
        ciz.ellipse([px - r, py - r, px + r, py + r], fill=RENK_RISK, outline=RENK_KUTU, width=_s(1.5))

    taban_risk = 1.0 - float(ene["val_tum_dogruluk"])
    py_taban = _esle(taban_risk, 0.0, y_ust, y1, y0)
    _kesikli_cizgi(ciz, (x0, py_taban), (x1, py_taban), RENK_TABAN, kalinlik=_s(2), desen=(_s(8), _s(6)))
    taban_metin = f"Eşiksiz risk: %{taban_risk * 100:.2f} (doğruluk %{ene['val_tum_dogruluk'] * 100:.2f})"
    tw, th = _metin_boyutu(ciz, taban_metin, fontlar[F_KUCUK])
    ciz.text((x1 - tw - _s(8), py_taban - th - _s(6)), taban_metin, fill=RENK_TABAN, font=fontlar[F_KUCUK])

    sec_kap = float(ene["val_kapsam"])
    sec_risk = 1.0 - float(ene["val_secici_dogruluk"])
    px_sec = _esle(sec_kap, 0.5, 1.0, x0, x1)
    py_sec = _esle(sec_risk, 0.0, y_ust, y1, y0)
    _kesikli_cizgi(ciz, (px_sec, y1), (px_sec, py_sec), RENK_SONRA, kalinlik=_s(2), desen=(_s(6), _s(5)))
    rs = _s(8)
    ciz.ellipse([px_sec - rs, py_sec - rs, px_sec + rs, py_sec + rs], fill=RENK_SONRA, outline=RENK_KUTU, width=_s(2.5))

    ozet_satirlar = [
        (f"Seçilen Çalışma Noktası (eşik = {ene['esik']:.4f})", fontlar["etiket_kalin"], RENK_SONRA),
        (f"Kapsam: %{sec_kap * 100:.2f}  |  Red: %{ene['val_emin_degilim_orani'] * 100:.2f}", fontlar[F_ETIKET], RENK_METIN),
        (f"Kabul Doğruluğu: %{ene['val_secici_dogruluk'] * 100:.2f}  |  Risk: %{sec_risk * 100:.2f}", fontlar[F_ETIKET], RENK_METIN),
        (f"AURC: {ene['aurc']:.4f}  |  Hata AUROC: {ene['hata_ayirma_auroc']:.4f}", fontlar[F_ETIKET], RENK_METIN),
    ]
    kx0, ky0 = x0 + _s(16), y0 + _s(16)
    satir_yuk = _s(23)
    k_gen = max(_metin_boyutu(ciz, m, fnt)[0] for m, fnt, _ in ozet_satirlar) + _s(30)
    k_yuk = len(ozet_satirlar) * satir_yuk + _s(18)
    ciz.rounded_rectangle(
        [kx0, ky0, kx0 + k_gen, ky0 + k_yuk],
        radius=_s(8),
        fill=RENK_KUTU,
        outline=RENK_SONRA,
        width=_s(1.5),
    )
    for i, (satir, fnt, renk) in enumerate(ozet_satirlar):
        ciz.text((kx0 + _s(15), ky0 + _s(10) + i * satir_yuk), satir, fill=renk, font=fnt)


def _dipnot_sec(rapor: dict) -> str:
    """Rapor kaynağına ve G-34 O1 TIDL doğrulama durumuna göre grafik dipnotunu üretir."""
    # G-34 güncellemesi: O1 TIDL 16-bit val logitleriyle doğrulama bloğu eklendiyse
    # grafikteki eski "ön paket / yenilenir" ifadesi yerine doğrulanmış O1 metrikleri yazılır.
    o1_dogrulama = rapor.get("o1_tidl_val_dogrulama")
    if isinstance(o1_dogrulama, dict):
        kp = o1_dogrulama.get("kilitli_esik_performansi", {})
        kap = float(kp.get("val_kapsam", 0.0)) * 100.0
        sec = float(kp.get("val_secici_dogruluk", 0.0)) * 100.0
        ece = float(kp.get("ece_sonra", 0.0)) * 100.0
        return (
            f"K-12 uyumlu: Kilitli test-seti/ hariç K2 val (n=393) üzerinde kalibre edilmiş ve O1 TIDL 16-bit "
            f"val logitleriyle doğrulanmıştır (kapsam %{kap:.2f}, kabul doğruluğu %{sec:.2f}, ECE %{ece:.2f})."
        )
    if str(rapor.get("kaynak", "")) == "val_logit_npz":
        return "K-12 uyumlu: Yalnızca O1 TIDL doğrulama (val) logitleriyle üretilmiştir; kilitli test-seti/ dahil değildir."
    return (
        "K-12 uyumlu: Kilitli test-seti/ hariç yalnızca FP32 val logitleriyle (G-27/G-34 ön paketi) üretilmiştir; "
        "#31 O1 TIDL val logitleriyle aynı betikle yenilenir."
    )


def guvenilirlik_grafigi_ciz(rapor: dict, cikti_yolu: Path) -> Path:
    """Kalibrasyon raporundan 2 panelli yüksek çözünürlüklü PNG grafik üretir."""
    gerekli = (
        "sicaklik_olcekleme",
        "enerji_esigi",
        "guvenilirlik_kutulari_once",
        "guvenilirlik_kutulari_sonra",
        "risk_kapsam_egrisi",
    )
    for anahtar in gerekli:
        if anahtar not in rapor:
            raise ValueError(f"kalibrasyon_raporu.json içinde beklenen anahtar eksik: {anahtar}")

    tuval = Image.new("RGB", (_s(GENISLIK), _s(YUKSEKLIK)), RENK_ARKA)
    ciz = ImageDraw.Draw(tuval)
    fontlar = {
        "baslik": _font_yukle(22, kalin=True),
        "alt_baslik": _font_yukle(13, kalin=False),
        "panel": _font_yukle(15, kalin=True),
        "eksen": _font_yukle(13, kalin=True),
        F_ETIKET: _font_yukle(12, kalin=False),
        "etiket_kalin": _font_yukle(12, kalin=True),
        F_KUCUK: _font_yukle(11, kalin=False),
    }

    sic = rapor["sicaklik_olcekleme"]
    ene = rapor["enerji_esigi"]
    kaynak = str(rapor.get("kaynak", "bilinmiyor"))
    if isinstance(rapor.get("o1_tidl_val_dogrulama"), dict) and "TIDL" not in kaynak.upper():
        kaynak = f"{kaynak} + O1 TIDL"
    val_n = int(rapor.get("val_ornek_sayisi", 0))

    ust_baslik = f"{rapor.get('model_adi', 'Model B')} — Sıcaklık Kalibrasyonu ve Risk–Kapsam Eğrisi (K2 val, n = {val_n})"
    alt_baslik = (
        f"Kaynak: {kaynak}  |  T: {sic['T_once']:.2f} → {sic['T_kalibre']:.3f}  |  "
        f"ECE: %{sic['ece_once'] * 100:.2f} → %{sic['ece_sonra'] * 100:.2f}  |  "
        f"NLL: {sic['nll_once']:.4f} → {sic['nll_sonra']:.4f}  |  "
        f"Kabul Doğruluğu (@%{float(ene.get('kapsam_hedefi', 0.90)) * 100:.0f} kapsam): %{ene['val_secici_dogruluk'] * 100:.2f}"
    )
    bw, _ = _metin_boyutu(ciz, ust_baslik, fontlar["baslik"])
    ciz.text(((_s(GENISLIK) - bw) // 2, _s(18)), ust_baslik, fill=RENK_METIN, font=fontlar["baslik"])
    aw, _ = _metin_boyutu(ciz, alt_baslik, fontlar["alt_baslik"])
    ciz.text(((_s(GENISLIK) - aw) // 2, _s(50)), alt_baslik, fill=RENK_ALT_METIN, font=fontlar["alt_baslik"])
    ciz.line([(_s(40), _s(78)), (_s(GENISLIK - 40), _s(78))], fill=RENK_IZGARA, width=_s(1.5))

    sol_alan = (_s(96), _s(132), _s(748), _s(622))
    sag_alan = (_s(872), _s(132), _s(1544), _s(622))
    _sol_panel_ciz(ciz, rapor, sol_alan, fontlar)
    _sag_panel_ciz(ciz, rapor, sag_alan, fontlar)

    dipnot = _dipnot_sec(rapor)
    dw, _ = _metin_boyutu(ciz, dipnot, fontlar[F_KUCUK])
    ciz.text(((_s(GENISLIK) - dw) // 2, _s(704)), dipnot, fill=RENK_ALT_METIN, font=fontlar[F_KUCUK])

    son_gorsel = tuval.resize((GENISLIK, YUKSEKLIK), _LANCZOS)
    cikti_yolu.parent.mkdir(parents=True, exist_ok=True)
    son_gorsel.save(cikti_yolu, format="PNG", optimize=True)
    return cikti_yolu


def main() -> int:
    ap = argparse.ArgumentParser(description="kalibrasyon_raporu.json dosyasından guvenilirlik_egrisi.png çizer.")
    ap.add_argument("--rapor", type=Path, default=Path("docs/kalibrasyon_raporu.json"))
    ap.add_argument("--cikti", type=Path, default=Path("docs/guvenilirlik_egrisi.png"))
    a = ap.parse_args()

    kok = Path.cwd()
    rapor_yolu = guvenli_yol_coz(a.rapor, kok)
    cikti_yolu = guvenli_yol_coz(a.cikti, kok)
    if not rapor_yolu.is_file():
        raise FileNotFoundError(f"Kalibrasyon raporu bulunamadı: {rapor_yolu}")
    rapor = json.loads(rapor_yolu.read_text(encoding="utf-8"))
    guvenilirlik_grafigi_ciz(rapor, cikti_yolu)
    print(f"Grafik kaydedildi: {cikti_yolu.name} ({GENISLIK}x{YUKSEKLIK})")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as hata:
        print(f"HATA: {type(hata).__name__}: {hata}", file=sys.stderr)
        sys.exit(1)
