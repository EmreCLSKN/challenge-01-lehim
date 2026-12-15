# training/

Model bilgisayarda eğitilir ve hızlandırıcı için derlenir; kartta yalnızca derlenmiş model çalışır. Eğitim verisi bu klasöre konmaz (niteliği ana README'nin "Model" başlığında yazılır).

| Dosya | Ne yapar | Nerede çalışır |
|---|---|---|
| `egitim_ayarlari.yaml` | Teslim edilen modelin eğitim ayarları (checkpoint'in içinden okundu) | — |
| `yolo_disa_aktar.py` | Ultralytics `best.pt` → ham kafa çıktılı ONNX + `model_bilgisi.json` | Bilgisayar (ultralytics, torch, onnx, onnxruntime) |
| `tidl_derle.py` | ONNX → TIDL (AM67A) derlemesi + `derleme.json` | Ubuntu 22.04 / WSL, TI edgeai-tensorlab ortamı |
| `sizinti_kontrol.py` | Test ↔ eğitim kopya denetimi | Bilgisayar (Pillow ya da OpenCV) |
| `beyaz_paket_al.py` | Takımın önceki Beyaz ağı denemeleri için paket alma aracı; teslim edilen modelde kullanılmaz | — |

## Hat

1. **Eğitim:** Ultralytics, COCO ön eğitimli `yolo11s.pt`'den ince ayar. Ayarlar `egitim_ayarlari.yaml`'da:
   ```bash
   yolo detect train data=<veri>/data.yaml model=yolo11s.pt imgsz=1280 epochs=300 batch=16 patience=30 seed=0 deterministic=True
   ```
2. **ONNX'e aktarma:**
   ```bash
   python training/yolo_disa_aktar.py --pt best.pt --hedef paket/ --genislik 640 --yukseklik 384
   ```
3. **TIDL derlemesi** (kartın Edge AI sürümüne uyan TIDL araçlarıyla):
   ```bash
   export TIDL_TOOLS_PATH=<edgeai-tensorlab>/edgeai-benchmark/tools/tidl_tools_package/AM67A/tidl_tools
   export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:$LD_LIBRARY_PATH
   python3 training/tidl_derle.py --model-dizini paket/ --kalibrasyon <dogrulama_goruntuleri> --bit 8
   ```
4. **Yayınlama:** `paket/model.onnx` ve `paket/artifacts/` altındaki dosyalar HuggingFace'e yüklenir; adresleri ve SHA256 özetleri `model/indir.txt`'ye, `model_bilgisi.json` ile `derleme.json` `model/`'e konur.
5. **Kartta doğrulama:** `sudo python3 olcum/calistir.py --takim beat`

## Hızlandırıcıya derleme ayrıntıları

- **Ham kafa:** Ultralytics'in Detect kafası normalde kutu çözümünü (DFL, ızgara, adım çarpımı) ağın içinde yapar. `yolo_disa_aktar.py` kafayı her ölçek için `(1, 64 + 5, H, W)` ham çıktı verecek şekilde değiştirir: 64 kanal DFL kutu dağılımı (4 kenar × 16 kutucuk), 5 kanal sınıf logit'i. Böylece hızlandırıcı yalnız evrişim ve dikkat katmanlarını koşar; DFL çözümü ve NMS kartın CPU'sunda `src/cikarim.py` ile yapılır.
- **TIDL uyumu:** SPPF'teki 5×5 MaxPool TIDL'de desteklenmez; ardışık iki 3×3 MaxPool ile değiştirilir (adım 1, -sonsuz dolgu: sonuç bit bit aynı; betik bunu her çalışmada denetler). ONNX'e şekil çıkarımı uygulanır; uygulanmazsa TIDL "Unknown input dimension" hatası verir.
- **Giriş:** sabit 640×384. Kameranın 16:9 karesi oran korunarak 640×360'a sığdırılır, sol üste yerleştirilir, sağ ve alt 114 ile doldurulur; RGB, 0-1 aralığı. Ultralytics görüntüyü ortaya yerleştirir; sol üst yerleşimin etkisi ölçüldü (aşağıda).
- **Derleme:** TIDL araçları, hedef AM67A, 8 bit niceleme, doğrulama verisinden 12 kalibrasyon karesi (6 gerçek, 6 sentetik; test setinden değil). Niceleme ayarları TI'ın kendi hattının (edgeai-benchmark) AM67A için kullandıklarıyla aynıdır: quantization_scale_type 4, activation/weight clipping, bias calibration, pre-batchnorm fold.
- **TIDL sürümü:** 11_00_00_00 ve 11_00_08_00 araçlarıyla derlenen dosyalar birbirinin çalışma ortamında yüklenmez ("Create state function failed"). Teslimdeki sürüm, referans ortamdaki kartta hangisinin yüklendiğine göre seçilir (`docs/kart-gunu.md`).

## Sınamalar (15 Aralık 2026, bilgisayarda)

- **ONNX ↔ PyTorch:** ham çıktılarda en büyük mutlak fark 8,6e-5.
- **Hattın Ultralytics ile uyumu:** aynı 111 doğrulama görüntüsünde (11 gerçek + 100 sentetik) Ultralytics `val` mAP@0.5 0,582; bu repodaki hat (`src/degerlendir.py --saglayici cpu`, ONNX + numpy) 0,578. Sol üst yerleşim ve INTER_AREA küçültmenin etkisi bu kadardır.
- Bu karşılaştırma yalnızca iki hattın aynı sonucu verdiğini gösterir; doğruluk ölçümü değildir. 100 sentetik kare sonraki bir veri sürümünden (v7) alındı ve model onları eğitimde görmedi. 11 gerçek kare ise eğitim videosundandır. Checkpoint'teki 0,968, eğitim sırasındaki kendi doğrulama kümesine aittir.
- 640×384 girişle aynı 111 görüntüde mAP@0.5 0,570 (1280×736: 0,578); hesap yaklaşık 4 kat azdır (6,47'ye 25,05 GMAC; perfsim 38,1'e 138,7 ms, TIDL 11_00_08_00). Bu yüzden teslimde 640×384 seçildi.

## Kart için hızlandırma

Kartta ağ C7x'te çalışırken ön ve son işleme ARM Cortex-A53'te Python/numpy ile yapılır; bu çekirdekler bilgisayardan birkaç kat yavaştır. Yapılanlar (sonucu değiştirmez):

- **NMS:** blok blok işleniyor; kalabalık sahnede (3000-5000 aday) 43 ms → 14 ms. 540 rastgele durumda klasik NMS ile birebir aynı sonuç (`src/test_cikarim.py`).
- **Ön işleme:** hazır bellek ve tek geçişte float dönüşümü; tensör bit bit aynı.

Kartta gerçek paylar `src/paket_sina.py` (ve `src/deneme.py`) dökümünden okunacak. Ön işleme payı kartta ölçülmeden INTER_AREA yerine INTER_LINEAR'a geçilmeyecek.

## Test setini ayırma kuralları

Şartname md. 5, demo videosunda test verisinin modele avantaj sağlamadığının gösterilmesini ister. Bunun için:

Şu anki test seti sentetiktir (`test-seti/README.md`); gerçek kare eklenirken:

- **Ayrı gün ve yer:** gerçek test görüntüleri eğitim videosundan farklı bir gün ve yerde çekilmiş olmalı. Aynı videodan alınmış kareler, aralarında saniyeler olsa bile, aynı tarafta kalmalı: ya hepsi eğitimde ya hepsi testte.
- **Seçim doğrulama verisiyle yapılır:** eğitimde modeli seçmek (epoch, eşik) için test seti değil doğrulama verisi kullanılır.
- **Kopya denetimi:** bölmeden sonra çalıştırılır ve sonucu ana README'ye yazılır.

```bash
python training/sizinti_kontrol.py --egitim <egitim_klasoru> <dogrulama_klasoru> --test test-seti/goruntuler
```

`sizinti_kontrol.py`, test görüntülerinin eğitim verisinde kopyası olup olmadığına bakar:
- **Birebir kopya:** SHA256 aynı.
- **Yakın kopya:** 64 bitlik fark özeti, Hamming uzaklığı 6 ve altı.

Çıkış kodu 0 ise kopya yoktur. Betik aynı videodan birkaç saniye arayla alınmış kareleri güvenilir biçimde ayıramaz (ardışık karelerin ancak üçte biri yakalandı); bu yüzden yukarıdaki gün/yer kuralının yerine geçmez. Tersine, sade deniz ve ufuk sahnelerinde farklı görüntüleri de yakın kopya sayabilir; işaretlenen çiftlere gözle bakılmalı.
