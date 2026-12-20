# training/

Eğitim bilgisayarda (Ubuntu 22.04, TI Edge AI Model Maker `edgeai-tensorlab`) yapılır. Eğitim verisi repoda yoktur.

| Dosya | Görev |
|---|---|
| `chesscog_hazirla.py` | chesscog renderlarından 13 sınıflı kare kesitleri |
| `cekim/`, `telefon_dizisi.json` | telefonla otomatik çekim sayfası ve 121 adımlık pozisyon dizisi |
| `telefon_hazirla.py` | telefon fotoğraflarını hizalayıp 64 kareyi FEN'den etiketler |
| `kamera_hazirla.py` | O1 kamerasıyla paneldeki rehberli toplamanın fotoğraflarını karelere keser |
| `test_seti_hazirla.py` | ayrılmış karelerden en fazla 500 kesitle `test-seti/` |
| `modelmaker_veri.py` | sınıf klasörleri → Model Maker COCO biçimi |
| `config.yaml`, `modelmaker.patch` | Model Maker ayarı (mobilenet_v2_lite, 128 px, AM67A, INT8) ve küçük düzeltme |
| `egit.sh` | veri çevirme + eğitim + TIDL derleme; sonucu `model/`'e açar |

```bash
bash training/egit.sh ~/veri/kareler ~/veri/telefon_kareler ~/veri/kamera_kareler
```
