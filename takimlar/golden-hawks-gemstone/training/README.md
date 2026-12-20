# training/

Model kartta eğitilmedi. Eğitim ve TIDL derlemesi, Texas Instruments'ın
[EdgeAI-ModelMaker](https://github.com/TexasInstruments/edgeai-tensorlab/tree/main/edgeai-modelmaker)
aracıyla (`t3gemstone/edgeai-tensorlab`) Google Colab'da yapıldı: tek GPU, yaklaşık 4 saat. ModelMaker tek bir yapılandırma dosyasıyla veri setini hazırlar,
modeli eğitir (edgeai-mmdetection), ONNX'e aktarır ve AM67A için derler; çıktısı doğrudan
[`../model/yolox-nano-lite-person-vehicle/`](../model/yolox-nano-lite-person-vehicle/) klasörüdür.

## Pakette kayıtlı olan ayarlar

Eğitim satırı dışındakiler `param.yaml` ve `config.yaml`'dan okunmuştur, yani derlenen modelin gerçek ayarlarıdır:

| Ayar | Değer |
|---|---|
| Başlangıç modeli | `yolox-nano-lite-mmdet-coco-416x416` (TI'nin COCO'da önceden eğittiği YOLOX-nano-lite) |
| Görev | nesne tespiti, 2 sınıf: `person`, `vehicle` |
| Veri seti | Roboflow `golden-hawks/train-jttoi` sürüm 4, COCO JSON; eğitim ~55 bin, doğrulama 2730 görüntü (ModelMaker proje adı `deprem_person_vehicle`) |
| Eğitim | 10 epoch, batch 8, öğrenme oranı 0,002 |
| ModelMaker çalıştırması | `20261213-131225` |
| Giriş | 416×416, oran korunarak yeniden boyutlandırma, sol üst köşeye yerleştirme, gri (114) dolgu, BGR→RGB |
| Hedef | `AM67A`, TIDL araçları 11.1, `tensor_bits: 8` |
| Kalibrasyon | eğitim bölümünden 50 kare, 50 yineleme, bias kalibrasyonu açık |
| 16 bit bırakılan katmanlar | tespit başlığının son `cls`, `reg`, `obj` evrişimleri (3 ölçek) — doğruluk kaybını azaltmak için |
| Kart üstü son işleme | `object_detection:meta_arch_type: 6` (YOLOX), `top_k: 500`, güven eşiği 0.05 |

## Yeniden üretmek için

Aşağıdaki ModelMaker yapılandırması yukarıdaki ayarları yeniden üretmek için bir başlangıçtır. Eğitim
ayarları (epoch, batch, öğrenme oranı) takımın eğitim kaydından alınmıştır; derlenmiş pakette yazmaz.

```yaml
common:
  target_module: vision
  task_type: detection
  target_device: AM67A
dataset:
  enable: true
  dataset_name: deprem_person_vehicle
  input_data_path: <Roboflow COCO dışa aktarmasının yolu>
training:
  enable: true
  model_name: yolox_nano_lite
  training_epochs: 10
  batch_size: 8
  learning_rate: 0.002
compilation:
  enable: true
  calibration_frames: 50
  calibration_iterations: 50
```

```bash
git clone https://github.com/TexasInstruments/edgeai-tensorlab.git
cd edgeai-tensorlab/edgeai-modelmaker && ./setup_all.sh
./run_modelmaker.sh AM67A config_deprem.yaml
```

Eğitim verisi bu klasöre konmaz (şablon kuralı).
