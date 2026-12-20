# İZGE model dosyaları

Jüri betiği, [açık veri kümesiyle eğitilen](../training/README.md) İZGE Conv4 modelini kullanır. Depoda yalnızca duruş sınıflandırıcısının ağırlıkları bulunur. İsteğe bağlı `tidl/` klasörü aynı Conv4 ağının TI AM67A için derlenmiş INT16 çıktısını içerir. `izge.json` içindeki `build_hash` ara tensör boyutları eklenmiş derleme kopyasına, `onnx_sha256` ise çalışma anındaki asıl ONNX dosyasına aittir. `indices` yalnızca açık eğitim kümesindeki kalibrasyon dizinleridir. CPU ile jüri testini çalıştırmak için `durus.onnx` yeterlidir. Tek görüntüde hayvanları da bulan isteğe bağlı A0 deneyinde iki ek dedektör gerekir.

| Dosya | İşlev | SHA-256 |
|---|---|---|
| `8220-embedded.onnx` | TI YOLOX-S Lite, COCO üzerinde eğitilmiş dedektör | `d7c93e93bc5f3849cf0c5ac6dd6181355072110919a194e5ac063c8d419d69ee` |
| `merkez.onnx` | İZGE Merkez, ek kutu önerileri | `9cf43181cb7c8fb42f175f0b57a297757a24d61566233e270bf781d65e0e0f7a` |
| `durus.onnx` | İZGE Conv4, ayakta ve yatıyor sınıfları | `9bb8fa83323036ec510107ee9874a69d0aa191cde109c111e1db42f1ed5dda37` |

Texas Instruments Edge AI Model Zoo kapsamındaki ONR-OD-8220 ağırlıklarının ayrı lisans koşulları vardır. Yeniden dağıtım izni henüz doğrulanmadı.
