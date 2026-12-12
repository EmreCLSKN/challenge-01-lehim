# model/

Kartta çalışan model paketi. Beyaz Studio'nun "Cihaza hazırla -> T3 Gemstone" çıktısından şu komutla alınır (ayrıntı: [training/README.md](../training/README.md)):

```
python training/beyaz_paket_al.py --paket "<Beyaz>/modeller/<ad>/cihaz_t3gemstone" --hedef model
```

| Dosya | İçerik |
|---|---|
| `model.onnx` | Ham çıktılı ağ (P3/P4/P5); kutu çözümü ve NMS `src/cikarim.py`'de |
| `model_bilgisi.json` | Giriş boyu (ör. 640×384), sınıf adları, adımlar, `reg_max` |
| `artifacts/` | TIDL derleme çıktısı (hızlandırıcıda çalışan ağ) |
| `derleme.json` | Derleme özeti: TIDL araç sürümü, bit, C7x/CPU düğüm sayısı, GMAC, benzetici süresi |

GitHub 100 MB'tan büyük dosyayı kabul etmez; `beyaz_paket_al.py` bunu denetler. Model repo dışında tutulacaksa `indir.txt.ornek`'e bakın.
