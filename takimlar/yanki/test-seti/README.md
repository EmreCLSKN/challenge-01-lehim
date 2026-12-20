# Test seti

[Ses sınıflandırma biçimindeki](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) WAV dosyaları 16 kHz, mono, 16 bit PCM'dir. [Sınıf sırası](siniflar.txt) [modelle](../model/meta.json) aynıdır. İlk altı sınıf hedef kelimeler, son ikisi diğer konuşma ve gürültüdür.

- `sesler/<sinif>/<kanal>_snrNN_XXXX.wav` altında sınıf başına 50, toplam 400 adet bir saniyelik klip bulunur. Her sınıfta NFM ve WFM için 6, 9, 12, 18 ve 30 dB C/N düzeylerinin her birinde beş klip vardır. Dosya adındaki `snrNN` benzetimdeki taşıyıcı/gürültü oranını gösterir.
- [Negatif akış](akis/negatif_01.wav) hedef kelime içermeyen konuşma ve gürültüden oluşur. Süresi 120 saniyedir.

## Kaynak ve ayrım

Bu dosyalar gerçek telsiz konuşmalarından kaydedilmedi. [Üretim betiği](../training/veri_hazirla.py) kaynak sesi kanal benzetiminden geçirip demodüle eder. Çevrimdışı filtreleme klip bazında, canlı alıcıda bloklar arasında durum korunarak yapılır.

Testin kaynak havuzu Common Voice Türkçe ve FLEURS Türkçe kelime kesitleri, MSWC Türkçe kelimeleri, MUSAN arka plan sesleri ve üretilen kanal gürültüsünü içerir. [Kaynaklar ve lisanslar](../README.md#takım-ve-lisans) takım belgesindedir. Eğitimde kullanılan Piper ve XTTS sesleri bu test havuzuna eklenmedi.

Ayrım konuşmacı kimliğine göre yapılır. Dörtten az konuşmacı bulunan klasörlerde betik dosya adına göre ayırır. Kaynak havuzu tükendiğinde aynı ses farklı kanal koşullarında tekrar kullanılır. Dolayısıyla 400 klip 400 bağımsız kayıt anlamına gelmez. Her WAV'ı özgün kaynak kaydıyla eşleyen bir liste bulunmadığından tek tek atıf ve yeniden dağıtım izinleri bu klasörden doğrulanamaz.

## Ölçümün yorumu

[Değerlendirme](../src/evaluate.py) her klip için tek karar verir. Örneğin “yangın” için “yardım” uyarısı çıkarsa alarm verilmiş sayılır. Makro F1 hesabında ise “yangın” için yanlış negatif ve “yardım” için yanlış pozitiftir.

Negatif akışta bir saniyelik pencere 250 ms ilerler. Son iki pencerenin olasılıkları ortalanır ve aynı kelime için bir saniye beklenir. Bir yanlış alarmın saatlik karşılığı 30'dur. `det.csv` taraması eşik altından üstüne geçişleri sayar. Bu sayı canlı alarm olaylarından farklı olabilir. İki dakikadan güvenilir bir 1 yanlış alarm/saat sonucu çıkarılamaz.

`ornek_sayisi` 400 klibi gösterir. Süre hesabında ayrıca negatif akışın 477 penceresi vardır. Normal moddaki 114,8 pencere/s log-Mel ve model işlem kapasitesidir. Canlı karar adımı 250 ms'dir. O1'de normal modda ortalama log-Mel süresi 6,7 ms, model ve skor hesabı 2,1 ms olarak ölçüldü.

| O1 normal mod, makro F1 | 6 dB | 9 dB | 12 dB | 18 dB | 30 dB |
|---|---:|---:|---:|---:|---:|
| NFM | 0,6399 | 0,6932 | 0,7394 | 0,9065 | 0,7859 |
| WFM | 0,8082 | 0,7712 | 0,9259 | 0,8730 | 0,8532 |

Kelime bazında F1 değerleri yardım 0,7788, acil 0,9130, düştü 0,9362, tehlike 0,7250, kurtar 0,9011 ve yangın 0,6111 olarak ölçüldü.
