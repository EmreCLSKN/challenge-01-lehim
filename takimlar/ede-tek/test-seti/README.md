# test-seti/

VisA veri setinin **pcb1** kategorisinin resmî test bölümü (`split_csv/1cls.csv`, `split == test`):
100 sağlam + 100 hatalı, toplam 200 görüntü. Biçim: anomali tespiti / segmentasyon
([Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)).

```
goruntuler/<ad>.png   256x256 RGB (özgün görüntü bilinear ile küçültüldü)
maskeler/<ad>.png     256x256, 0 = sağlam piksel, 1 = hatalı piksel (en yakın komşu ile küçültüldü)
```

- Dosya adları: `saglam_XXXX` (maskesi tamamen 0) ve `hata_XXX`.
- Eğitimde bu görüntülerin hiçbiri kullanılmadı: model yalnızca aynı bölünmenin `train` kısmındaki
  sağlam görüntülerle eğitildi (denetimsiz), eşik/kalibrasyon da yalnızca sağlam eğitim görüntüleriyle yapıldı.
- Hazırlayan betik: `training/visa_hazirla.py`.
- Kaynak ve lisans: VisA (Visual Anomaly), Amazon — Zou ve ark., "SPot-the-Difference Self-Supervised
  Pre-training for Anomaly Detection and Segmentation", ECCV 2022. Lisans: CC BY 4.0. Görüntüler
  küçültülmüştür; başka değişiklik yapılmamıştır.
- Kişisel veri içermez (yalnızca baskılı devre kartı görüntüleri).
