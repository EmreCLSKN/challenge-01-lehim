# dosya: 24_canli_paketle.py — v1: canlı kamera sürümünün parçalarını kart\canli altına toplar (yalnız TIDL dosyaları; ONNX gerekmez)
#
# Girişten bağımsız parçalar (pencereli katmanlar, ileri besleme, bas, dNi) kart\canli\ortak'ta tek kopyadır; iki giriş de kullanır.
# Çalıştırma: python 24_canli_paketle.py 24 24     |     python 24_canli_paketle.py 24 48
import json
import os
import shutil
import sys

# ==== AYARLAR (buradan değiştir) ====
GRID = (int(sys.argv[1]), int(sys.argv[2]))
DATA = r"D:\sam3-gemstone-veri"
BUILDS = r"D:\sam3-tidl"
STAMP = bytes.fromhex("29042520")            # kartın kabul ettiği tek TIDL sürümü (0x20250429)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kart", "canli")
GLOBAL_LAYERS, LAYERS, DETR_LAYERS = (5, 13, 19), 22, 5


def collect(group, name, target):
    source = os.path.join(BUILDS, f"{group}_hizli_11_00_00_00", name)
    if not os.path.exists(os.path.join(source, "tamam")):
        raise SystemExit(f"{group}/{name} derlenmemiş")
    if os.path.exists(os.path.join(target, name, "subgraph_0_tidl_net.bin")):
        return                                               # ortak parça zaten var (kurulum verisi gömülü olabilir: üstüne yazılmaz)
    os.makedirs(os.path.join(target, name), exist_ok=True)
    for item in ("subgraph_0_tidl_net.bin", "subgraph_0_tidl_io_1.bin"):
        shutil.copyfile(os.path.join(source, item), os.path.join(target, name, item))
    with open(os.path.join(target, name, "subgraph_0_tidl_net.bin"), "rb") as file:
        if file.read(4) != STAMP:
            raise SystemExit(f"{name}: TIDL sürüm damgası karta uymuyor")


def main():
    own, size = "canli_%dx%d" % GRID, "%dx%d" % (GRID[1] * 14, GRID[0] * 14)
    windows, target, shared = GRID[0] * GRID[1] // 576, os.path.join(ROOT, size), os.path.join(ROOT, "ortak")
    if os.path.exists(target):
        raise SystemExit(f"{target} zaten var. Üzerine yazmıyorum: önce başka yere taşıyın.")
    os.makedirs(target)
    steps = [{"ad": "bas", "tur": "bas", "ortak_klasor": True}]
    collect("parca_bas_son", "bas", shared)
    for number in range(LAYERS):
        name = f"k{number:02d}"
        if number not in GLOBAL_LAYERS:
            collect("bolunmus_672i", name, shared)                # 37_evrisim_bol.py: evrişimleri dörde bölünmüş, daha hızlı
            steps.append({"ad": name, "tur": "pencereli", "ortak_klasor": True})
            continue
        collect("bolunmus_%dx%d" % GRID, name, target)
        steps.append({"ad": name, "tur": "pencereli" if windows == 1 else "genel", "ortak_klasor": False})
        if windows > 1:                                       # tek pencerede ileri besleme genel katmanın kendi parçasındadır
            shutil.copyfile(os.path.join(DATA, own, name + "_konum.npz"), os.path.join(target, name + "_konum.npz"))
            collect("parca_672i", name + "i", shared)
            steps.append({"ad": name + "i", "tur": "pencereli", "ortak_klasor": True})
    collect(own, "son", target)
    steps.append({"ad": "son", "tur": "son", "ortak_klasor": False})
    for number in range(DETR_LAYERS):
        collect(own, f"d{number}", target), collect("parca_detr", f"d{number}i", shared)
        steps += [{"ad": f"d{number}", "tur": "detr_oz", "ortak_klasor": False, "istem_ortak": number == 0}, {"ad": f"d{number}i", "tur": "detr_capraz", "ortak_klasor": True}]
        for part in (f"d{number}", f"d{number}i"):
            shutil.copyfile(os.path.join(DATA, own, part + "_sabit.npz"), os.path.join(target, part + "_sabit.npz"))
    decoder = "cozucu_%dx%d" % GRID                              # 34_cozucu_parcalari.py
    for number in range(4):
        for letter, kind in (("o", "coz_oz"), ("m", "coz_metin"), ("g", "coz_goruntu")):
            if number or letter == "g":                         # ilk katmanın iki dikkati sabittir (cozucu_sabit.npz)
                collect(decoder, f"c{number}{letter}", target)
                steps.append({"ad": f"c{number}{letter}", "tur": kind, "ortak_klasor": False})
        if number:
            shutil.copyfile(os.path.join(DATA, decoder, f"c{number}m_sabit.npz"), os.path.join(target, f"c{number}m_sabit.npz"))
        steps.append({"ad": f"a{number}", "tur": "coz_ara", "ortak_klasor": False})
    shutil.copyfile(os.path.join(DATA, decoder, "cozucu_sabit.npz"), os.path.join(target, "cozucu_sabit.npz"))
    margin = json.load(open(os.path.join(DATA, "canli_paylar.json")))[size]
    json.dump({"genislik": GRID[1] * 14, "yukseklik": GRID[0] * 14, "izgara": GRID, "siniflar": ["insan", "arac"], "esik": 0.5, "sorgu": 288, "kutu_payi": margin, "adimlar": steps},
              open(os.path.join(target, "zincir.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    total = sum(os.path.getsize(os.path.join(folder, name)) for base in (target, shared) for folder, _, names in os.walk(base) for name in names)
    print(f"tamam: {target}  {len(steps)} adım, ortakla birlikte {total / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
