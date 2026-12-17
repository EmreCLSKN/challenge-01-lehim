# src/

Kart üzerinde çalışan uygulamanın ve çıkarım kodunun kaynak kodu. Çıkarımın tamamı T3-GEM-O1 üzerinde yapılır; kurulumdan sonra internet gerekmez.

| Dosya | Görev | Kim çağırır |
|---|---|---|
| `degerlendir.py` | `test-seti/` üzerinde çıkarım, `sonuc.json` ve `ayrinti.json` | `degerlendir.sh` (resmî koşu) |
| `onisleme.py` | Görüntüyü modele hazırlar (224×224, ImageNet normalizasyonu); eğitimle birebir aynı | değerlendirme, canlı demo, eğitim |
| `karar.py` | Enerji skoru ve 3'lü karar: `DOA'ya uygun` / `mavi kutuya` / `emin değilim` | değerlendirme, canlı demo |
| `canli.py` | Canlı demo: kamera, yerel web ekranı (`http://<kart-ip>:8080`); OpenCV gerekir | elle (`docs/canli_tasarim.md`) |
| `canli_mantik.py` | Canlı demonun karar mantığı: nesne/sabitlik kapısı, nesne kutusu, oylama (yalnızca numpy) | `canli.py` |
| `model_kontrol.py` | `model/model.onnx` sözleşme denetimi (giriş/çıkış, opset, sınıf sırası, eşik, TIDL artifacts uyumu) | elle; `canli.py` açılışta yalnızca giriş/çıkış denetimini (`hizli_denetim`) kullanır |

`degerlendir.sh` yalnızca `degerlendir.py`, `onisleme.py` ve `karar.py`'yi kullanır; OpenCV istemez.

O1'de canlı demo (TIDL; root ve Edge AI ortamı gerekir):

```bash
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --kamera /dev/video2 --tidl-zorunlu'
```
