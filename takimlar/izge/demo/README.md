# WS24 · Yerel video çıkarımı

Bu araç tek bir yerel videodan zaman sıralı JPEG kareleri ve iz başına JSON çıktısı üretir. Kaynak kod İZGE ekibine aittir. Uygulama ONNX Runtime CPU kullanır. Jüri kurulumunu ve Conv4 değerlendirmesini değiştirmez.

**Gerçek çıkarım için üç izinli ONNX dosyası gerekir.** Ağırlıklar, özel video ve indirilebilir bir model bağlantısı bu pakette yoktur. Depoyu klonlayan kişi ağırlıksız işlev testini ve ayrı Conv4 değerlendirmesini çalıştırabilir. Yapay çıktılar gerçek çıkarım yerine kullanılmaz.

## 1. Kurulum ve ağırlıksız test

Depo kökünde, Python 3.10 veya 3.11 ve venv bulunan bir ortam kullanın. Kurulum paketleri indirmek için internet ister. Çalıştırıcı model indirmez. Referans kartta Python paketlerinin platforma uygun tekerlekleri bulunmalıdır.

```sh
cd takimlar/izge/demo
bash install.sh
```

Kurulum varsayılan olarak `$HOME/.venvs/izge-ws24` ortamını oluşturur. Başka bir ortam için iki komuttan önce `IZGE_ENV` değişkenini dışa aktarın. [İki test](test_demo.py) sahte ağ çıktılarıyla yedi izde maske üretimini, ilk isabette beklemeyi, belirsiz duruşu ve eksik ya da farklı modelin reddedilmesini denetler.

## 2. İzinli dosyalarla çalıştırma

Aynı dizinden aşağıdaki komutu çalıştırın. Tek kesitli, sabit hızlı, en az 2 kare/sn ve 960 × 540 çözünürlüklü yerel bir video kullanın. Çıktı dizini önceden bulunmamalıdır. Her denemede yeni bir dizin seçin. Görüntüleri ve kimlik kayıtlarını depo dışında, erişimi sınırlı tutun.

```sh
bash run.sh --input "$HOME/izge-yerel/video.mp4" \
  --models "$HOME/izge-yerel/modeller" \
  --output "$HOME/izge-yerel/sonuc-01"
```

Model dizininde `ws24.onnx`, `p28.onnx` ve `mask.onnx` olmalıdır. [Çalıştırıcı](inference.py) kart koşusuyla aynı dosyaları SHA-256 üzerinden doğrular. Adları aynı olan farklı modeller kabul edilmez.

## 3. Çıktıyı yorumlama

- Uygulama kaynak hızına göre yarım saniyelik hedeflere en yakın kareyi seçer. `seconds` hedef zamanı, `source_index` dosyadaki sıfır tabanlı kareyi gösterir. Farklı kesitleri ayrı çalıştırın.
- [RGB ön işleme ve NMS](boxes.py) sonrasında [takipçi](../tools/d3/run.py) ikinci isabeti bekler. İlk karede kutu bulunsa bile doğrulanmış iz listesi boştur.
- P28 duruşu toplu hesaplar. SEG18 ilk altı uygun bölgeden sonra kalan izleri tek tek işler. `tracks.jsonl` normalleştirilmiş kutuları, iz numarasını, duruşu, skoru ve maske durumunu içerir. JPEG üzerinde sarı kutu ve yeşil kontur çizilir.
- Bu video okuyucu ve JPEG kaydedici kart deneyinin PNG ölçüm düzeneğinden farklıdır. Çalışma süresi [kart grafiğiyle](../docs/ws24-latency.svg) doğrudan karşılaştırılamaz. Yerel testte aynı görüntünün tekrarlandığı videodan üç örnek işlendi. Bu işlem saha başarısını ölçmez.

## Lisans ve dağıtım

Takım kodu [MIT](../LICENSE) kapsamındadır. [NumPy](https://github.com/numpy/numpy/blob/v1.26.4/LICENSE.txt) BSD-3-Clause, [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/v1.22.0/LICENSE) MIT, [OpenCV](https://github.com/opencv/opencv/blob/4.11.0/LICENSE) Apache-2.0 lisanslıdır. Dağıtımların ek bileşen bildirimleri ayrıca geçerlidir.

Çalıştırıcı Ultralytics paketini kurmaz. WS24, YOLO11n ile eğitildi. [Ultralytics lisans koşulları](https://www.ultralytics.com/license) eğitilmiş modelleri de kapsar. ONNX dönüşümü lisans izni sağlamaz. P28 ve SEG18 dahil üç model için bu paket üzerinden yeniden dağıtım izni belgelenmemiştir. [Yarışma kuralları](../../../README.md) depo dışı modeller için Hugging Face veya Kaggle bağlantısı ile SHA-256 bildirimi ister. Bu araç herhangi bir harici model dağıtımı yapmaz.
