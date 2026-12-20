#!/usr/bin/env python3
"""O1 kartı güç ve çıkarım başına enerji ölçüm raporlayıcısı (G-35 / K-30).

USB-C güç ölçer veya multimetre watt (W) okumaları ile ortalama çıkarım gecikmesini (ms)
birleştirerek makine-okunur JSON ve README'ye hazır Türkçe Markdown tablo üretir.

Birim dönüşümleri:
  - 1 W × 1 ms = 1 mJ  (çıkarım başına enerji)
  - 1.000 çıkarım enerjisi (mWh) = toplam_mj / 3.6  (1 mWh = 3.6 J)
  - FPS = 1000 / gecikme_ort_ms

Yalnızca Python 3.10+ standart kütüphanesini kullanır (ek paket gerektirmez).
Komut satırı yolları çalışma dizini içinde olmalıdır (S8707).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path

MJ_BOLU_MWH = 3.6
K_ORT_HAM = "ort_ham"
K_GUC_ORT = "guc_ort_w"
K_GUC_STD = "guc_std_w"
K_GECIKME = "gecikme_ort_ms"
K_TOPLAM_MJ = "toplam_enerji_mj"
K_NET_MJ = "net_enerji_mj"
K_BIN_MWH = "bin_cikarim_mwh"
K_FPS = "fps"
K_FPS_W = "fps_bolu_watt"
K_UYARI = "uyari"


def guvenli_yol_coz(yol: Path | str, kok: Path | None = None) -> Path:
    """CLI yolunu çalışma kökü içinde kanonikleştirir (path traversal engeli)."""
    taban = os.path.realpath(str(kok if kok is not None else Path.cwd()))
    aday = os.path.realpath(os.path.join(taban, str(yol)))
    if aday != taban and not aday.startswith(taban + os.sep):
        raise ValueError(f"Güvenlik: çalışma dizini dışındaki yola erişim reddedildi: {yol}")
    return Path(aday)


def _opsiyonel_yol(yol: Path | None, kok: Path) -> Path | None:
    return guvenli_yol_coz(yol, kok) if yol is not None else None


def _goreli_yol(yol: Path, kok: Path | None = None) -> str:
    taban = (kok if kok is not None else Path.cwd()).resolve()
    try:
        return yol.resolve().relative_to(taban).as_posix()
    except ValueError:
        return yol.name


def _sonlu_sayi_dogrula(deger: object, ad: str, pozitif_zorunlu: bool = False) -> float:
    if isinstance(deger, bool) or not isinstance(deger, (int, float)):
        raise ValueError(f"{ad} sayısal olmalıdır: {deger!r}")
    sayi = float(deger)
    if not math.isfinite(sayi):
        raise ValueError(f"{ad} sonlu bir sayı olmalıdır: {deger!r}")
    if pozitif_zorunlu and sayi <= 0.0:
        raise ValueError(f"{ad} sıfırdan büyük olmalıdır: {sayi}")
    if not pozitif_zorunlu and sayi < 0.0:
        raise ValueError(f"{ad} negatif olamaz: {sayi}")
    return sayi


def _watt_ozetle(okumalar: list[float], ad: str) -> dict[str, object]:
    if not okumalar:
        raise ValueError(f"{ad} için en az bir watt okuması gerekir")
    temiz = [_sonlu_sayi_dogrula(v, f"{ad}[{i}]") for i, v in enumerate(okumalar)]
    ort = statistics.fmean(temiz)
    std = statistics.stdev(temiz) if len(temiz) > 1 else 0.0
    return {
        "okuma_sayisi": len(temiz),
        "okumalar_w": temiz,
        K_ORT_HAM: ort,
        K_GUC_ORT: round(ort, 4),
        K_GUC_STD: round(std, 4),
        "guc_min_w": round(min(temiz), 4),
        "guc_maks_w": round(max(temiz), 4),
    }


def _watt_disa_aktar(ozet: dict[str, object]) -> dict[str, object]:
    return {k: v for k, v in ozet.items() if k != K_ORT_HAM}


def o1_rapor_gecikme_oku(rapor_yolu: Path) -> tuple[float | None, float | None]:
    """training/o1_dogrula.py JSON çıktısından (cpu_ms, tidl_ms) okur."""
    if not rapor_yolu.is_file():
        raise FileNotFoundError(f"O1 doğrulama raporu bulunamadı: {rapor_yolu}")
    veri = json.loads(rapor_yolu.read_text(encoding="utf-8"))
    if not isinstance(veri, dict):
        raise ValueError("Geçersiz O1 raporu: kök JSON nesnesi olmalı")
    cpu_ms = _alt_gecikme_al(veri.get("cpu"), "o1_rapor.cpu.gecikme_ort_ms")
    tidl_ms = _alt_gecikme_al(veri.get("tidl"), "o1_rapor.tidl.gecikme_ort_ms")
    return cpu_ms, tidl_ms


def _alt_gecikme_al(blok: object, ad: str) -> float | None:
    if not isinstance(blok, dict) or blok.get(K_GECIKME) is None:
        return None
    return _sonlu_sayi_dogrula(blok[K_GECIKME], ad, pozitif_zorunlu=True)


def sonuc_json_gecikme_oku(sonuc_yolu: Path) -> tuple[float | None, float | None]:
    """olcum/calistir.py sonuc.json dosyasından (cpu_ms, tidl_ms) okur."""
    if not sonuc_yolu.is_file():
        raise FileNotFoundError(f"sonuc.json bulunamadı: {sonuc_yolu}")
    veri = json.loads(sonuc_yolu.read_text(encoding="utf-8"))
    if not isinstance(veri, dict) or K_GECIKME not in veri:
        raise ValueError("Geçersiz sonuc.json: gecikme_ort_ms alanı eksik")
    ms = _sonlu_sayi_dogrula(veri[K_GECIKME], "sonuc_json.gecikme_ort_ms", pozitif_zorunlu=True)
    ek = veri.get("ek_metrikler")
    tk = ek.get("tidl_kullanildi") if isinstance(ek, dict) else None
    tidl_aktif = isinstance(tk, (int, float)) and not isinstance(tk, bool) and math.isclose(float(tk), 1.0, abs_tol=1e-9)
    return (None, ms) if tidl_aktif else (ms, None)


def _mod_ham_hesapla(
    okumalar_w: list[float],
    gecikme_ms: float,
    bosta_ort_w: float,
    ad: str,
) -> tuple[dict[str, object], dict[str, float]]:
    guc = _watt_ozetle(okumalar_w, f"{ad}_watt")
    ms = _sonlu_sayi_dogrula(gecikme_ms, f"{ad}_ms", pozitif_zorunlu=True)
    yuk_w = float(guc[K_ORT_HAM])
    ham_net_w = yuk_w - bosta_ort_w
    net_w = max(0.0, ham_net_w)
    fps = 1000.0 / ms
    toplam_mj = yuk_w * ms
    net_mj = net_w * ms
    bin_mwh = toplam_mj / MJ_BOLU_MWH
    fps_w = (fps / yuk_w) if yuk_w > 0.0 else 0.0

    uyari: str | None = None
    if ham_net_w < 0.0:
        uyari = (
            f"Ortalama yük gücü ({yuk_w:.3f} W) boşta güçten ({bosta_ort_w:.3f} W) düşük; "
            "net güç 0.0 W olarak kırpıldı (ölçüm gürültüsünü kontrol edin)."
        )

    cikti = _watt_disa_aktar(guc)
    cikti.update(
        {
            "net_guc_w": round(net_w, 4),
            "ham_net_guc_w": round(ham_net_w, 4),
            K_GECIKME: round(ms, 4),
            K_FPS: round(fps, 3),
            K_TOPLAM_MJ: round(toplam_mj, 4),
            K_NET_MJ: round(net_mj, 4),
            K_BIN_MWH: round(bin_mwh, 4),
            K_FPS_W: round(fps_w, 3),
            K_UYARI: uyari,
        }
    )
    ham = {K_TOPLAM_MJ: toplam_mj, K_NET_MJ: net_mj, K_FPS_W: fps_w, K_GUC_ORT: yuk_w}
    return cikti, ham


def _karsilastirma_hesapla(cpu_ham: dict[str, float], tidl_ham: dict[str, float]) -> dict[str, float]:
    c_mj = cpu_ham[K_TOPLAM_MJ]
    t_mj = tidl_ham[K_TOPLAM_MJ]
    c_fw = cpu_ham[K_FPS_W]
    t_fw = tidl_ham[K_FPS_W]
    tasarruf = ((c_mj - t_mj) / c_mj) if c_mj > 0.0 else 0.0
    verim_kati = (c_mj / t_mj) if t_mj > 0.0 else 0.0
    fps_w_kati = (t_fw / c_fw) if c_fw > 0.0 else 0.0
    return {
        "enerji_farki_mj": round(c_mj - t_mj, 4),
        "enerji_tasarruf_orani": round(tasarruf, 6),
        "enerji_verimlilik_kati": round(verim_kati, 3),
        "fps_watt_kati": round(fps_w_kati, 3),
    }


def _mod_hazirla(
    wattlar: list[float] | None,
    ms: float | None,
    bosta_ort_w: float,
    ad: str,
) -> tuple[dict[str, object] | None, dict[str, float] | None]:
    if not wattlar:
        return None, None
    if ms is None:
        raise ValueError(f"--{ad}-watt verildi ancak {ad} gecikmesi (--{ad}-ms / --o1-rapor / --sonuc-json) eksik")
    return _mod_ham_hesapla(wattlar, ms, bosta_ort_w, ad)


def enerji_raporu_olustur(
    bosta_watt: list[float],
    cpu_watt: list[float] | None = None,
    cpu_ms: float | None = None,
    tidl_watt: list[float] | None = None,
    tidl_ms: float | None = None,
    olcer: str | None = None,
    besleme: str | None = None,
    not_metni: str | None = None,
) -> dict[str, object]:
    """Boşta ve CPU/TIDL yük ölçümlerinden enerji özet raporu üretir."""
    if not cpu_watt and not tidl_watt:
        raise ValueError("En az bir yük ölçümü (--cpu-watt veya --tidl-watt) verilmelidir")

    bosta_ozet = _watt_ozetle(bosta_watt, "bosta_watt")
    bosta_ort = float(bosta_ozet[K_ORT_HAM])

    cpu_blok, cpu_ham = _mod_hazirla(cpu_watt, cpu_ms, bosta_ort, "cpu")
    tidl_blok, tidl_ham = _mod_hazirla(tidl_watt, tidl_ms, bosta_ort, "tidl")
    karsilastirma = _karsilastirma_hesapla(cpu_ham, tidl_ham) if (cpu_ham and tidl_ham) else None

    return {
        "gorev": "G-35",
        "duzenek": {
            "olcer": olcer or "belirtilmedi",
            "besleme": besleme or "belirtilmedi",
            "not": not_metni or "",
        },
        "bosta": _watt_disa_aktar(bosta_ozet),
        "cpu": cpu_blok,
        "tidl": tidl_blok,
        "karsilastirma": karsilastirma,
    }


def _mod_satiri(etiket: str, blok: dict[str, object]) -> str:
    return (
        f"| {etiket} | {blok[K_GUC_ORT]:.2f} ± {blok[K_GUC_STD]:.2f} | "
        f"{blok['net_guc_w']:.2f} | {blok[K_GECIKME]:.2f} | {blok[K_FPS]:.2f} | "
        f"**{blok[K_TOPLAM_MJ]:.2f}** | {blok[K_NET_MJ]:.2f} | "
        f"{blok[K_BIN_MWH]:.2f} | {blok[K_FPS_W]:.2f} |"
    )


def markdown_rapor_olustur(rapor: dict[str, object]) -> str:
    """Enerji raporundan README uyumlu Türkçe Markdown tablosu üretir."""
    bosta = rapor["bosta"]
    duzenek = rapor["duzenek"]
    satirlar = [
        "# Enerji Ölçüm Raporu (`G-35` / `K-30`)",
        "",
        (
            f"- **Ölçer:** `{duzenek['olcer']}` | **Besleme:** `{duzenek['besleme']}` | "
            f"**Boşta (idle):** `{bosta[K_GUC_ORT]:.2f} ± {bosta[K_GUC_STD]:.2f} W` "
            f"(`n = {bosta['okuma_sayisi']}`)"
        ),
    ]
    if duzenek.get("not"):
        satirlar.append(f"- **Not:** {duzenek['not']}")
    satirlar.extend(
        [
            "",
            "| Mod | Ort. Güç (W) | Net Güç (W) | Ort. Gecikme (ms) | FPS | Toplam (mJ/çıkarım) | Net (mJ/çıkarım) | 1.000 Çıkarım (mWh) | FPS/W |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    uyarilar: list[str] = []
    for anahtar, etiket in (("cpu", "CPU (`CPUExecutionProvider`)"), ("tidl", "TIDL (`TIDLExecutionProvider`)")):
        blok = rapor.get(anahtar)
        if isinstance(blok, dict):
            satirlar.append(_mod_satiri(etiket, blok))
            if blok.get(K_UYARI):
                uyarilar.append(f"- **Uyarı ({anahtar.upper()}):** {blok[K_UYARI]}")

    kars = rapor.get("karsilastirma")
    if isinstance(kars, dict):
        satirlar.extend(
            [
                "",
                (
                    f"- **TIDL enerji kazancı (CPU'ya göre):** `%{kars['enerji_tasarruf_orani'] * 100:.2f}` "
                    f"(`{kars['enerji_verimlilik_kati']}x` daha az mJ/çıkarım, "
                    f"`{kars['fps_watt_kati']}x` FPS/W)"
                ),
            ]
        )
    if uyarilar:
        satirlar.extend([""] + uyarilar)
    return "\n".join(satirlar) + "\n"


def _arguman_ayristirici() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="O1 güç okumalarından çıkarım başına enerji (mJ) raporu üretir.")
    ap.add_argument("--bosta-watt", type=float, nargs="+", required=True, help="Boşta (idle) watt okumaları")
    ap.add_argument("--cpu-watt", type=float, nargs="+", default=None, help="CPU çıkarım yükü watt okumaları")
    ap.add_argument("--tidl-watt", type=float, nargs="+", default=None, help="TIDL çıkarım yükü watt okumaları")
    ap.add_argument("--cpu-ms", type=float, default=None, help="CPU ortalama çıkarım gecikmesi (ms)")
    ap.add_argument("--tidl-ms", type=float, default=None, help="TIDL ortalama çıkarım gecikmesi (ms)")
    ap.add_argument("--o1-rapor", type=Path, default=None, help="o1_dogrula.py JSON raporu")
    ap.add_argument("--sonuc-json", type=Path, default=None, help="calistir.py sonuc.json dosyası")
    ap.add_argument("--olcer", type=str, default=None, help="Ölçüm cihazı (ör. USB-C güç ölçer)")
    ap.add_argument("--besleme", type=str, default=None, help="Güç kaynağı (ör. 5V 5A)")
    ap.add_argument("--not", dest="not_metni", type=str, default=None, help="Ek düzenek/ölçüm notu")
    ap.add_argument("--cikti-json", type=Path, default=None, help="JSON rapor çıkış yolu")
    ap.add_argument("--cikti-md", type=Path, default=None, help="Markdown rapor çıkış yolu")
    return ap


def _gecikmeleri_birlestir(
    cpu_ms: float | None,
    tidl_ms: float | None,
    o1_yolu: Path | None,
    sonuc_yolu: Path | None,
) -> tuple[float | None, float | None]:
    c_ms, t_ms = cpu_ms, tidl_ms
    if o1_yolu is not None:
        o_cpu, o_tidl = o1_rapor_gecikme_oku(o1_yolu)
        c_ms = o_cpu if c_ms is None else c_ms
        t_ms = o_tidl if t_ms is None else t_ms
    if sonuc_yolu is not None:
        s_cpu, s_tidl = sonuc_json_gecikme_oku(sonuc_yolu)
        c_ms = s_cpu if c_ms is None else c_ms
        t_ms = s_tidl if t_ms is None else t_ms
    return c_ms, t_ms


def _dosya_yaz(yol: Path | None, icerik: str) -> None:
    if yol is None:
        return
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(icerik, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    a = _arguman_ayristirici().parse_args(argv)
    kok = Path.cwd()
    o1_yolu = _opsiyonel_yol(a.o1_rapor, kok)
    sonuc_yolu = _opsiyonel_yol(a.sonuc_json, kok)
    cikti_json = _opsiyonel_yol(a.cikti_json, kok)
    cikti_md = _opsiyonel_yol(a.cikti_md, kok)

    cpu_ms, tidl_ms = _gecikmeleri_birlestir(a.cpu_ms, a.tidl_ms, o1_yolu, sonuc_yolu)
    rapor = enerji_raporu_olustur(
        bosta_watt=a.bosta_watt,
        cpu_watt=a.cpu_watt,
        cpu_ms=cpu_ms,
        tidl_watt=a.tidl_watt,
        tidl_ms=tidl_ms,
        olcer=a.olcer,
        besleme=a.besleme,
        not_metni=a.not_metni,
    )
    if o1_yolu is not None:
        rapor["o1_rapor_kaynagi"] = _goreli_yol(o1_yolu, kok)
    if sonuc_yolu is not None:
        rapor["sonuc_json_kaynagi"] = _goreli_yol(sonuc_yolu, kok)

    md = markdown_rapor_olustur(rapor)
    _dosya_yaz(cikti_json, json.dumps(rapor, ensure_ascii=False, indent=2) + "\n")
    _dosya_yaz(cikti_md, md)
    print(json.dumps(rapor, ensure_ascii=False, indent=2))
    print("\n" + md)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as hata:
        print(f"HATA: {type(hata).__name__}: {hata}", file=sys.stderr)
        sys.exit(1)
