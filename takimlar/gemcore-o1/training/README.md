# training/

Modeli hazırlamakta kullandığımız betiklerin kopyaları. Eğitim ve derleme kartta değil, bir dizüstü
bilgisayarda (Ubuntu, NVIDIA GPU) yapıldı. Betiklerin içindeki yollar geliştirme bilgisayarındaki klasörleri
gösterir; eğitim verisi repoda yoktur (niteliği ana README'nin "Model" başlığında).

| Klasör | Dosya | Ne yapar |
|---|---|---|
| `etiketleme/` | `v8_kaynak.py` | Kayıtlardan durgun kareleri eler (64×36 küçültülmüş karede fark < 3), kaynak listesini çıkarır |
| | `sam31_harita.py`, `sam31_harita_v8.py` | SAM 3.1 metin istemli maskelerinden sınıf haritası (0–6, 255 = yok say) üretir |
| | `v8_denetimli_set.py` | Denetimde kabul edilen karelerle eğitim / doğrulama setini kurar |
| `model/` | `modeller.py` | MiniUNet mimarisi (`MINI_640=1`: giriş 640×360, çıkış 160×90; `MINI_G` genişlik) |
| | `veri.py` | Veri yükleyici, maskeyi 160×90 ızgaraya indirme |
| | `egit.py` | Eğitim (AdamW, OneCycle, CrossEntropy ignore=255), ONNX dışa aktarma |
| `tidl/` | `hazirla_v7.py`, `hazirla_v8.py` | TIDL'e uygun ONNX: Resize'ı eşit ölçeğe çevirme, normalizasyonu 1×1 Conv'a, ArgMax'i modele gömme |
| | `derle.sh`, `derle.py` | onnxsim + TI `tidl_tools` (Edge AI SDK 11.00, AM67A) ile 16 bit derleme |

Eğitim komutu (g = 24):

```bash
MINI_640=1 MINI_G=24 python model/egit.py --model mini --veri <veri> --dogrulama dog --epoch 40 --cikti calisma/mini_v8_g24
```
