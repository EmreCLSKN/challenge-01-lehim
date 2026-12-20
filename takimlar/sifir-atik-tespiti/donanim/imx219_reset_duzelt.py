#!/usr/bin/env python3
"""IMX219 overlay'inde reset-gpios bayrağını (son hücre) active-high(0) -> active-low(1) yapar.
dtc gerektirmez; .dtbo ikili dosyasını doğrudan yamalar. Orijinali değiştirmez, yeni dosya yazar.
Kullanım: python3 imx219_reset_duzelt.py GIRIS.dtbo CIKIS.dtbo"""
import struct
import sys

FDT_MAGIC, FDT_BEGIN_NODE, FDT_END_NODE, FDT_PROP, FDT_NOP, FDT_END = 0xD00DFEED, 1, 2, 3, 4, 9


def yamala(veri: bytearray):
    magic, _toplam, off_struct, off_strings, _r, _v, _lc, _boot, size_strings, size_struct = struct.unpack(">10I", veri[:40])
    if magic != FDT_MAGIC:
        raise SystemExit("Geçerli bir DTB/DTBO dosyası değil")
    dizgiler = bytes(veri[off_strings:off_strings + size_strings])
    ad = b"reset-gpios\0"
    if ad not in dizgiler:
        raise SystemExit("reset-gpios dizgisi yok")
    ad_off = dizgiler.index(ad)
    # 'reset-gpios' başka bir dizginin sonu olabilir (ör. 'xyz-reset-gpios'); isim ofsetini yapıdan doğrula
    i, son, sayac, bulunan = off_struct, off_struct + size_struct, 0, []
    while i < son:
        tag = struct.unpack(">I", veri[i:i + 4])[0]
        i += 4
        if tag == FDT_BEGIN_NODE:
            n = veri.index(b"\0", i) - i + 1
            i += (n + 3) & ~3
        elif tag == FDT_PROP:
            uzun, nameoff = struct.unpack(">II", veri[i:i + 8])
            deger = i + 8
            if nameoff == ad_off and uzun >= 12 and uzun % 4 == 0:
                bulunan.append((deger, uzun))
            i = deger + ((uzun + 3) & ~3)
        elif tag in (FDT_END_NODE, FDT_NOP):
            pass
        elif tag == FDT_END:
            break
    if not bulunan:
        raise SystemExit("reset-gpios özelliği bulunamadı")
    for deger, uzun in bulunan:
        bayrak_yeri = deger + uzun - 4
        eski = struct.unpack(">I", veri[bayrak_yeri:bayrak_yeri + 4])[0]
        print(f"reset-gpios @0x{deger:x}: hücreler =", [hex(x) for x in struct.unpack(f">{uzun // 4}I", veri[deger:deger + uzun])])
        if eski == 0:
            veri[bayrak_yeri:bayrak_yeri + 4] = struct.pack(">I", 1)
            print("  son hücre 0 -> 1 (active-low) yapıldı")
        else:
            print(f"  son hücre zaten {eski}, değiştirilmedi")
    return veri


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    giris, cikis = sys.argv[1:]
    sonuc = yamala(bytearray(open(giris, "rb").read()))
    open(cikis, "wb").write(sonuc)
    print("yazıldı:", cikis)
