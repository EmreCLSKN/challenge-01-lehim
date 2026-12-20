# training/

Bu klasör, `model/meta8_n/` altındaki modelin nasıl eğitildiğini ve T3 Gemstone O1'in C7x hızlandırıcısı için nasıl derlendiğini içerir. Eğitim ve derleme kartta değil, bir PC'de yapılmıştır. Eğitim verisi bu klasörde yoktur (veri setinin niteliği ana README'nin "Model" başlığındadır).

## Dosyalar

| Dosya | Görevi |
|---|---|
| `egit_kendi.py` | ReLU'lu YOLOv8n tanımını üretir, COCO ön-eğitimli `yolov8n.pt` ile başlatıp eğitir ve ONNX'e (opset 11) aktarır |
| `hazirla_meta8.py` | ONNX'i TIDL için hazırlar, TIDL prototxt dosyasını üretir |
| `compile_meta8.py` | TIDL ile INT8 derleme |
| `results.csv`, `args.yaml` | Eğitimin epoch epoch sonuçları ve ayarları |

## Ortam

- Eğitim: PC, Ubuntu 24.04, NVIDIA RTX 4080 Laptop GPU, Python sanal ortamı, `ultralytics==8.4.237`.
- Derleme: aynı PC, Python 3.10, `onnxruntime-tidl 1.15.0`, `onnx 1.14.0`, TI `edgeai-tidl-tools` 11_00_06_00 (release r11.0, C7x firmware 11_00_00_00). Kartın SDK'sı 11_00_00 ile uyumludur.

## 1. Veri hazırlığı

Veri: Seraphim drone veri seti (CC BY 4.0), tek sınıf (drone), YOLO biçimi. `seraphim_x/train` klasöründeki 75.134 görüntü kullanılır: **73.134 eğitim, 2.000 doğrulama**. Seraphim'in resmî `test` bölümü eğitimde ve doğrulamada kullanılmaz, `test-seti/` oradan seçilmiştir (eğitim verisiyle ad ve md5 çakışması olmadığı kontrol edilmiştir).

Veri hazırlama betikleri bu repoya konmamıştır; yapılan işlem şudur: görüntüler ve etiketler Ultralytics düzenine yerleştirildi (`images/train`, `images/val`, `labels/train`, `labels/val`) ve şu `data.yaml` yazıldı:

```yaml
path: <veri klasörü>
train: images/train
val: images/val
names:
  0: drone
```

## 2. Eğitim

Model, Ultralytics'in `yolov8.yaml` tanımından üretilen **ReLU'lu YOLOv8n**'dir (SiLU, C7x'te takıldığı için ReLU'ya çevrilmiştir). Başlangıç ağırlığı COCO ön-eğitimli `yolov8n.pt`'dir (AGPL-3.0).

```bash
python3 egit_kendi.py --data <veri klasörü>/data.yaml --boyut n \
    --epoch 30 --batch 32 --imgsz 416 --ad yolov8n_relu_416
```

Ayarlar (`args.yaml`): 30 epoch, batch 32, görüntü boyutu 416×416, optimizer auto, lr0 0,01, lrf 0,01, weight decay 0,0005, warmup 3 epoch, mosaic 1,0 (son 10 epoch kapalı), yatay çevirme 0,5, karma hassasiyet (amp) açık, seed 0. Eğitim yaklaşık 1 saat sürdü.

Doğrulama sonucu (PC, float32, 2.000 doğrulama görüntüsü, son epoch aynı zamanda `best.pt`): **mAP@0,5 = 0,957, mAP@0,5:0,95 = 0,659**. Doğrulama bölümü `best.pt` seçimi için kullanıldığından bağımsız sayı değildir; bağımsız sonuçlar ana README'deki `test-seti/` sonuçlarıdır.

Betik, eğitimin sonunda `runs/detect/yolov8n_relu_416/weights/best.onnx` dosyasını üretir (opset 11, `simplify=True`). Bu dosya aşağıdaki adımlarda `yolov8n_relu_416.onnx` adıyla kullanılır.

## 3. Hızlandırıcı için derleme (INT8)

Derleme PC'de TIDL araçlarıyla yapılır. Kalibrasyon için doğrulama bölümünden 30 görüntü `calib/` klasörüne konur (kalibrasyon verisi yalnızca derleme anında gerekir, repoya konmamıştır).

```bash
export TIDL_TOOLS_PATH=<edgeai-tidl-tools>/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:$LD_LIBRARY_PATH

# ONNX'i hazırla: 5x5 MaxPool -> iki ardışık 3x3 MaxPool; kutu ve sınıf kafaları
# DFL'den önce (son Conv'larda) bırakılır; çıkış 'detections' olur; prototxt üretilir.
# Son argüman, prototxt'e yazılan güven eşiğidir (0,01: mAP hesabı için).
python3 hazirla_meta8.py yolov8n_relu_416.onnx yolov8n-relu.onnx 0.01

# INT8 derle
python3 compile_meta8.py yolov8n-relu.onnx yolov8n-relu.prototxt yolov8n-relu basit
```

Çıktı klasörü (`yolov8n-relu/`) `model/` (ONNX ve prototxt) ile `artifacts/` (derlenmiş TIDL ağı) olarak repodaki `model/meta8_n/` altına konmuştur; ONNX ve prototxt orada `yolov8n_meta8.onnx` ve `yolov8n_meta8.prototxt` adını taşır (ağ aynıdır).

Önemli ayrıntılar:

- DFL, kutu çözme, sigmoid ve NMS, TIDL'in YOLOv8 meta-mimarisiyle (tip 8) hızlandırıcıda çalışır. Bu blok kutu girişinde DFL'li 64 kanal (4 kenar × 16) bekler; DFL'siz (`reg_max=1`) model derlenir ama kutular yanlış çıkar.
- Derleme sonucu: 180/180 düğüm C7x'te, tek alt grafik.
- Güven eşiği derleme sırasında prototxt'e yazılır. Çalışma eşiği (0,30) çıkarım kodunda ayrıca uygulanır.

## 4. Doğrulama

`src/test_meta8_kutu.py`, derlenmiş modelin kutularını aynı ONNX'in CPU float32 çıktısıyla karşılaştırır (kartta, root); test setinden `2071.jpg` görüntüsünde kutu merkezi 2, kenar boyları 4 piksel içinde aynıdır. Doğruluk ölçümü `src/degerlendir.py` (mAP, kesinlik, duyarlılık) ve `olcum/calistir.py` ile `test-seti/` üzerinde yapılır.

## Lisanslar ve kaynaklar

- Ultralytics YOLOv8 (eğitim kütüphanesi ve COCO ön-eğitimli `yolov8n.pt` ağırlıkları): AGPL-3.0
- Seraphim drone veri seti: CC BY 4.0
- TI `edgeai-tidl-tools` ve TIDL: Texas Instruments lisans koşulları
- Betikler takım tarafından, yapay zekâ aracı (Claude) yardımıyla hazırlanmıştır; bkz. ana README, "Kullanılan yapay zekâ araçları".
