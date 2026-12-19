# training/

Ubuntu 22.04 bilgisayarda (TI Edge AI Model Maker, `edgeai-tensorlab`) ve kartta (veri toplama) çalışan betikler.

| Dosya | Nerede | Görev |
|---|---|---|
| `chesscog_hazirla.py` | bilgisayar | chesscog renderlarından 13 sınıflı kare kesitleri |
| `topla.py` | kart | rehberli oyunla otomatik etiketli veri toplama (`--bolum train/test`) |
| `cekim/` | bilgisayar + telefon | otomatik çekim sayfası: sıradaki pozisyonu gösterir, N sn'de bir fotoğraf çeker |
| `telefon_hazirla.py` | bilgisayar | fotoğrafları hizalayıp 64 kareyi FEN'den etiketler |
| `test_seti_hazirla.py` | bilgisayar | test oturumundan en fazla 500 kesitle `test-seti/` |
| `modelmaker_veri.py` | bilgisayar | sınıf klasörleri → Model Maker COCO biçimi (train/val) |
| `config.yaml` | bilgisayar | Model Maker ayarı: mobilenet_v2_lite, 128 px, AM67A, INT8 |
| `egit.sh` | bilgisayar | veri çevirme + eğitim + TIDL derleme, paketi `model/`'e açar |

Eğitim verisi repoda yoktur (`~/veri/` altında tutulur).
