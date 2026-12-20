# test_hcsr04/

Kendi topladığımız HC-SR04 veri setinin test bölümü: **kart 8, 9 ve 10**'un görüntüleri. Bu üç kartın
hiçbir görüntüsü eğitimde, doğrulamada ya da eşik seçiminde kullanılmadı (eğitim kart 1–6, doğrulama ve
eşik kart 7). Biçim `test-seti/` ile aynıdır (anomali tespiti / segmentasyon).

```
goruntuler/<ad>.png   256x256 RGB (kayıt bölgesi kırpıldı, yumuşatılıp küçültüldü: src/on_isleme.py)
maskeler/<ad>.png     256x256, 0 = sağlam piksel, 1 = hatalı piksel
```

| | Kart 8 | Kart 9 | Kart 10 | Toplam |
|---|---|---|---|---|
| Sağlam | 20 | 20 | 20 | 60 |
| Yabancı cisim | 10 | 10 | 10 | 30 |
| Bükük pin | 10 | 10 | 10 | 30 |
| Eksik parça | 10 | 10 | 10 | 30 |

- Dosya adları: `{saglam,hata}_o<oturum>_kartNN_<sınıf>_<tür>_<sıra>`.
- Hatalar gerçek kartlar üzerinde fiziksel olarak oluşturuldu; maskeler hatanın çevresine çizilen
  dikdörtgenlerdir.
- Kamera konumu: 90 hatalı görüntünün 71'i, telefonun ısınmasıyla oluşan hafif bir odak/ölçek kayması
  sırasında çekildi (daha bulanık, ~%3–4 büyük); 19'u telefon yeniden sabitlendikten sonra. Model iki
  grupta da aynı başarımı veriyor (ana README), yani bu kayma sonucu iyileştirmiyor.
- Toplama: telefon kamerası (IP Webcam, 1280×720, el ile kilitli odak, pozlama ve beyaz dengesi), sabit
  ışık; araç `training/veri_topla.py`, protokol `training/VERI_TOPLAMA.md`, hazırlama
  `training/kendi_hazirla.py`.
- Kişisel veri içermez (yalnızca devre kartı görüntüleri).

Çalıştırma (kartta, takım klasöründen):

```bash
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/degerlendir.py --test-seti test_hcsr04 \
    --model model_hcsr04 --sonuc cikti_hcsr04/sonuc.json'
```
