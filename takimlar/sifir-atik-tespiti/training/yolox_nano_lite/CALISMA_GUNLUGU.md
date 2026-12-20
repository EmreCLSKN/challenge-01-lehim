# Çalışma günlüğü

Geliştirme sırasında alınan kararların, karşılaşılan sorunların ve kalan işlerin özeti (19–20 Aralık 2026).

## Kararlar

| Karar | Neden |
|---|---|
| YOLOv8 yerine YOLOX-nano-lite 416×416 | TI'ın AM67A için yayımladığı, TIDL ile derlendiği bilinen hazır model olması istendi |
| Beş sınıf: teneke, pet şişe, kağıt, karton kutu, ambalaj | Robot kolun toplayacağı çöpler |
| TACO + CLICK + seçilmiş GreenSnap | Boş disk alanı sınırlıydı; sahne ve yakın çekim görselleri birlikte gerekiyordu |
| Eğitim 150 epoch'ta bitirildi | Planlanan süre buydu, uzatılmadı |
| Epoch 65 yerine epoch 150 ağırlığı | Doğrulamada mAP@0.5 aynı (0,704), mAP@0.5:0.95 daha yüksek (0,546 ve 0,501). Test seti seçimde kullanılmadı |
| Kalibrasyon 12 görsel, 12 yineleme | TI'ın resmî ayarı; 50/50 denemesi 27 dakikada 9. yinelemedeydi, 12/12 ise 142 saniye sürdü |
| Çıkarım C7x'te, CPU işleri 0. ve 1. çekirdekte | Proje gereksinimi |

## Karşılaşılan sorunlar

- **Yavaş internet:** Paketler ve veriler kaldığı yerden süren, paketleri SHA256 ile doğrulayan betiklerle indirildi.
- **Dışa aktarma:** ONNX grafiğinde Concat→Split→Concat oluşuyor, 16 bit çıkış listesi yanlış düğümleri gösteriyordu. Grafik TI'ın tek Concat'li yapısına indirildi.
- **Sessizce CPU'ya düşme:** Kartta `sudo python3` ortam değişkenlerini taşımaz. Bu yüzden `sudo su`, ardından `source /opt/t3-edgeai-env` gerekir. Kod hızlandırıcıyı bulamazsa hata verir.

## Yapılan kontroller

- ONNX ve PyTorch çıkışları arasındaki en büyük fark yaklaşık 1e-4.
- Derleme tek alt grafik, 219/219 düğüm C7x'te. Derleme imzası hedef C7x sürümüyle uyumlu (`0x20250429`).
- Derlenmiş model 240 test görselinde TIDL emülasyonuyla çalıştırıldı; doğruluk kaybı görülmedi.
- `kamera.py` yalnızca bir video dosyasıyla denendi.

## Nesne boyutuna göre bulma oranı

Doğru sınıfla bulunan nesneler, model girişindeki (416 piksel) boyuta göre:

| Boyut (piksel) | Bulunan |
|---|---|
| 16'dan küçük | %9 |
| 16–32 | %27 |
| 32–64 | %53 |
| 64–128 | %56 |
| 128 ve üstü | %71 |

## Kalan işler

- [ ] Kartta `kart/degerlendir.sh` ile doğruluk ve gerçek FPS ölçümü
- [ ] IMX219 ile canlı deneme
- [ ] Tespit merkezinin servo kodlarına bağlanması
- [ ] Düzenek fotoğrafı ve 30–90 saniyelik kesintisiz demo videosu
- [ ] Yarışma README'sindeki takım ve sonuç alanları
- [ ] `challenge-01` deposuna teslim (son tarih 20 Aralık 2026, 23:59)

## Depoda olmayanlar

Ham eğitim görselleri (1,3 GB), kurulu Python ortamları, TI araçları ve TI'ın COCO başlangıç modeli. Hepsi yeniden indirilebilir.
Görsellerin eğitim, doğrulama ve test bölmeleri ile etiketleri `veri/hazir/*.json` içinde, paket sürümleri
`egitim/surumler_*.txt` içindedir. Ara epoch kayıtları da eklenmedi; sonuç modeli `model/son/agirlik.pth` dosyasıdır.
