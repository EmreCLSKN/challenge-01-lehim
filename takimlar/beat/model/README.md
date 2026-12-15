# model/

Kartta çalışan duba tespit modeli (YOLO11s, 5 sınıf, TIDL ile derlenmiş). Ağırlık dosyaları repoda değildir: HuggingFace'te ([ayberj/beat-duba-goz](https://huggingface.co/ayberj/beat-duba-goz)) barındırılır ve [`indir.txt`](indir.txt)'deki bağlantılardan SHA256 özetleri doğrulanarak indirilir (şartname md. 4). `olcum/calistir.py` indirmeyi kendisi yapar; ardından takım klasöründeki `kurulum.sh` TIDL dosyalarını `artifacts/` altına taşır.

Repoda duran dosyalar (ağırlık içermez):

| Dosya | İçerik |
|---|---|
| `model_bilgisi.json` | Giriş boyu (640×384), renk sırası (RGB), sınıf adları, adımlar, `reg_max` |
| `derleme.json` | Derleme özeti: TIDL araç sürümü, bit, C7x/CPU düğüm sayıları, GMAC, TI benzeticisinin süre tahmini |
| `indir.txt` | İndirilecek dosyalar: ad, HuggingFace adresi, SHA256 |

İndirilen dosyalar (kurulumdan sonra):

| Dosya | İçerik |
|---|---|
| `model.onnx` | Ham kafa çıktılı ağ (P3/P4/P5); kutu çözümü ve NMS `src/cikarim.py`'de |
| `artifacts/subgraph_*`, `artifacts/allowedNode.txt`, `artifacts/onnxrtMetaData.txt` | TIDL derleme çıktısı (hızlandırıcıda çalışan ağ) |

Dosyaların nasıl üretildiği: [training/README.md](../training/README.md).

**Lisans:** model ağırlıkları (ve onlardan türetilen `model.onnx` ile TIDL dosyaları) Ultralytics'in AGPL-3.0 lisanslı `yolo11s.pt` ağırlıklarından ince ayarla elde edildiği için AGPL-3.0'a tabidir; repodaki MIT lisansı yalnızca kod ve belgeler içindir.
