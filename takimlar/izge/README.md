# İZGE · Ahırda sığır tespiti ve duruş sınıflandırması

**İlk geliştirme taslağı** · A0’ın tek karedeki çıkarım yolu ve jüri için duruş değerlendirme kodu. Kaynaklar ve ağırlıksız testler çalıştırılabilir. Dağıtım izni doğrulanmış ağırlıklar, jüri test kümesi ve canlı demo henüz eksik. Resmî teslim hazır değil.

## Problem ve kullanım senaryosu

Ahır kamerasından gelen görüntüde sığırları buluyor, her hayvanın duruşunu ayakta veya yatıyor olarak sınıflandırıyoruz. Karanlıkta, uzakta ve kısmi örtüşmede kaçan hayvanlar iki aşamayı da etkileyebilir. Bu nedenle kırpım başarımını ve tam sistem gecikmesini ayrı raporluyoruz.

## Donanım düzeneği

Hedef T3 Gemstone O1 (AM67A), T3 Gemstone OS Minimal v2026.1 ve Edge AI 11.0. A0 CPU üzerinde yerel çalışır. Kamera akışı için hedef saniyede iki gözlemdir. [Gerçek kart ölçümünde](docs/README.md) sistem bu hedefe ulaşamadı. Bu taslaktaki komut tek görüntü alır.

## Kurulum ve çalıştırma

O1 referans ortamında Python 3.10, NumPy, OpenCV ve ONNX Runtime sistem paketlerini kullanın. Model indirme veya ağ erişimi gerektirmeyen birim testlerini depo kökünden çalıştırın.

```sh
python3 -B -m unittest discover -s takimlar/izge/src/tests -v
python3 -B takimlar/izge/src/a0.py --help
```

Tam çıkarım için [üç modelin](model/README.md) izinli yerel kopyaları ve kullanma izniniz olan bir görüntü gerekir. `A0_MODELLER` dizini ve `KARE` dosyası hazır olduğunda aşağıdaki komut her hayvan için normalize köşe koordinatları, dedektör skoru ve duruş etiketini JSON olarak döndürür.

```sh
python3 -B takimlar/izge/src/a0.py --model-dir "$A0_MODELLER" "$KARE"
```

Jüri giriş noktası `degerlendir.sh`, [tanımlı test biçimi](test-seti/README.md) ve `model/durus.onnx` sağlandığında `sonuc.json` üretir. Güncel eksikleri görmek için `python3 olcum/kontrol.py --takim izge` çalıştırın.

## Model

```mermaid
flowchart LR
  K[BGR kare] --> Y[YOLOX-S 640×640]
  K --> M[Merkez 384×192]
  Y --> F[Kutu birleştirme]
  M --> F
  F --> P[Gri kırpım 80×80]
  P --> C[Conv4]
  C --> S[Ayakta veya yatıyor]
```

[Ön işleme ve eşikler](src/README.md) · [Eğitim yöntemi ve veri kaynağı](training/README.md)

## Sonuçlar

Duruş için ana metrik iki sınıfın duyarlılıklarının aritmetik ortalaması olan dengeli doğruluk. Az görülen sınıftaki hatalar çoğunluk sınıfının arkasında kalmaz.

| Önceki açık veri deneyi | Kırpım | Dengeli doğruluk |
|---|---:|---:|
| Kutu en-boy oranı | 979 | %67,26 |
| Conv4 ONNX CPU | 979 | %83,00 |
| Conv4 ONNX CPU, sabit alt küme | 500 | %81,76 |

Aynı 979 kırpımda fark +15,74 yüzde puan. Bunlar açık veri sonuçlarıdır. Kendi ahırımızdaki doğruluk, dedektörün kaçırdığı hayvanlar ve uçtan uca olay başarımı bu testle ölçülemez. O1 üzerinde CPU A0 akışında 500 ms içinde tamamlanan hedef sayısı sıfırdı.

## Demo videosu

Bekliyor. O1, kamera ve canlı çıktı aynı kesintisiz 30–90 saniyelik çekimde gösterilecek. Video bağlantısı teslim öncesinde eklenecek.

## Bu yarışmadaki katkı

İZGE, genel dedektör ile sığıra özgü merkez ağını birleştiriyor. Çakışmalarda aynı hayvanın iki kez sayılmasını sınırlıyor. Kırpım geometrisini, model sürümlerini ve sınıf sırasını sabitleyerek duruş ölçümünü tekrar edilebilir tutuyor.

## Kullanılan yapay zekâ araçları

OpenAI Codex kod geliştirme, test, ölçüm analizi ve belgelemede kullanıldı. Otomatik etiketler bağımsız saha referansı olarak kabul edilmedi.

## Takım ve lisans

İZGE · [MIT](LICENSE). Veri ve modellerin kullanım koşulları ayrıdır. [Açık veri atfı](training/README.md) ve [model kaynakları](model/README.md) ilgili dizinlerde bulunur. NumPy BSD-3-Clause, OpenCV 4.5.4 ve ONNX Apache-2.0, ONNX Runtime MIT lisanslıdır. PyTorch eğitimde kullanıldı ve kendi BSD tarzı lisansına tabidir.
