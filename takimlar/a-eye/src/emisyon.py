"""Artan yemeğin sera gazı etkisi (kg CO2e).

Ham ürün katsayıları: Poore & Nemecek (2018), Science 360:987, "Reducing food's environmental
impacts through producers and consumers"; Our World in Data işlemesi (CC BY 4.0),
https://ourworldindata.org/grapher/ghg-per-kg-poore  (kg CO2e / kg ürün, küresel ortalama).

Pişmiş yemek katsayıları, tipik okul yemekhanesi tariflerindeki ham ürün oranlarından
(pişmiş yemeğin 1 kg'ındaki ham ürün kg'ı) hesaplanan YAKLAŞIK değerlerdir. Tarife göre
değişir; mutfak kendi tarif oranlarını TARIFLER'e girerek düzeltebilir.
"""
from __future__ import annotations

# kg CO2e / kg ham ürün (Poore & Nemecek 2018, OWID)
HAM = {
    "dana_eti": 99.48, "kuzu_eti": 39.72, "peynir": 23.88, "tavuk_eti": 9.87, "balik": 13.63,
    "yumurta": 4.67, "pirinc": 4.45, "sut": 3.15, "domates": 2.09, "baklagil": 1.79,
    "bugday": 1.57, "bezelye": 0.98, "sebze": 0.53, "patates": 0.46, "kok_sebze": 0.43,
    "sogan": 0.50, "aycicek_yagi": 3.60, "zeytinyagi": 5.42, "meyve": 1.05, "seker": 1.81,
}
# Ayçiçek yağı OWID'de ayrı yok: "Rapeseed/Sunflower Oil" değeri (3.60) kullanıldı.

# Pişmiş yemeğin 1 kg'ında ham ürün (kg). Su ve pişirme kaybı hesaba katılmıştır (yaklaşık).
TARIFLER = {
    "Pirinç pilavı": {"pirinc": 0.40, "aycicek_yagi": 0.03},
    "Bulgur pilavı": {"bugday": 0.40, "aycicek_yagi": 0.03, "domates": 0.03},
    "Makarna": {"bugday": 0.45, "aycicek_yagi": 0.02, "domates": 0.05},
    "Mercimek çorbası": {"baklagil": 0.12, "sebze": 0.06, "aycicek_yagi": 0.02},
    "Ezogelin çorbası": {"baklagil": 0.09, "bugday": 0.03, "domates": 0.04, "aycicek_yagi": 0.02},
    "Domates çorbası": {"domates": 0.25, "bugday": 0.02, "sut": 0.05, "aycicek_yagi": 0.02},
    "Yoğurt çorbası": {"sut": 0.35, "pirinc": 0.04, "bugday": 0.02, "yumurta": 0.02, "aycicek_yagi": 0.01},
    "Cacık / yoğurt": {"sut": 0.85, "sebze": 0.10},
    "Etli türlü": {"dana_eti": 0.12, "sebze": 0.45, "patates": 0.15, "domates": 0.08, "aycicek_yagi": 0.03},
    "Etli nohut": {"dana_eti": 0.08, "baklagil": 0.30, "domates": 0.05, "aycicek_yagi": 0.03},
    "Kuru fasulye": {"baklagil": 0.32, "domates": 0.05, "aycicek_yagi": 0.03},
    "Tavuk sote": {"tavuk_eti": 0.45, "sebze": 0.25, "aycicek_yagi": 0.03},
    "Köfte": {"dana_eti": 0.70, "bugday": 0.10, "sogan": 0.08},
    "Sebze yemeği (etsiz)": {"sebze": 0.70, "domates": 0.10, "aycicek_yagi": 0.04},
    "Ispanak": {"sebze": 0.75, "baklagil": 0.03, "aycicek_yagi": 0.03},
    "Patates yemeği": {"patates": 0.70, "domates": 0.08, "aycicek_yagi": 0.04},
    "Börek / poğaça": {"bugday": 0.45, "peynir": 0.10, "aycicek_yagi": 0.10, "yumurta": 0.05},
    "Ekmek": {"bugday": 0.70},
    "Meyve": {"meyve": 1.0},
    "Tatlı (sütlü)": {"sut": 0.70, "seker": 0.12, "pirinc": 0.05},
    "Boş göz": {},
}


def katsayi(yemek: str) -> float:
    """Pişmiş yemeğin kg CO2e / kg değeri."""
    return sum(HAM[h] * m for h, m in TARIFLER.get(yemek, {}).items())


def artik_hesabi(oran: float, yemek: str, porsiyon_g: float, dolu_kaplama: float = 0.85):
    """Gözdeki yemek kaplama oranından artan yemeğin gram ve CO2e karşılığı.

    oran: gözde yemek görünen alan / göz alanı. Tam porsiyonda göz tamamen dolmaz; dolu_kaplama,
    tam porsiyonun göz alanında kapladığı oran (mutfakta birkaç tepsiyle ölçülerek ayarlanır).
    """
    kalan = max(0.0, min(1.0, oran / dolu_kaplama))
    gram = kalan * porsiyon_g
    return {"kalan_yuzde": kalan * 100, "gram": gram, "co2e_g": gram * katsayi(yemek)}
