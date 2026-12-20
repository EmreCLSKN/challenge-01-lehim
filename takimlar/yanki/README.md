# Telsiz Haberleşmesinde Otonom Yardım Çağrısı Tespiti

[Demo videosu](https://youtu.be/c9LxSi7dR6g)

Yankı, telsiz konuşmalarında altı Türkçe anahtar kelimeyi algılayan çevrimdışı bir uyarı sistemidir. Sinyal işleme ve kelime tanıma işlemlerinin tamamı T3 Gemstone O1 üzerinde çalışır.

## Problem ve kullanım senaryosu

Arama kurtarma ve saha çalışmalarında operatörün telsiz kanalını kesintisiz dinlemesi her zaman mümkün olmayabilir. Bu sırada kısa bir yardım çağrısı gözden kaçabilir.

Yankı seçilen telsiz kanalını izler. **Yardım, acil, düştü, tehlike, kurtar** veya **yangın** kelimelerinden birini algıladığında kelimeyi ve uyarı zamanını ekranda gösterir.

## Donanım düzeneği

Anten, RTL2832U tabanlı RTL-SDR alıcıya bağlanır. Alıcı, IQ örneklerini USB üzerinden T3 Gemstone O1'e (TI AM67A / J722S) aktarır.

Kart, seçilen kanalı IQ akışından ayırır ve dar bant FM (NFM) sinyalini demodüle ederek 16 kHz mono ses üretir. Gürültü kapısı, kanal boşken gereksiz model çalıştırmalarını azaltır.

## Kurulum ve çalıştırma

Referans ortamda T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve t3-gem-o1-edgeai 11.0 kullanılır. NumPy ve TI'ın TIDL destekli ONNX Runtime paketi bu ortamda hazır gelir. Değerlendirme depodaki model ve WAV dosyalarıyla çalışır. RTL-SDR yalnızca canlı radyo sinyali almak için gereklidir.

```bash
# Depo kökünde
python3 olcum/kontrol.py --takim yanki
pip install -r takimlar/yanki/requirements.txt

# O1 üzerinde çevrimdışı değerlendirme
sudo python3 olcum/calistir.py --takim yanki

# Yalnız canlı RF girişi için
sudo apt install rtl-sdr
cd takimlar/yanki
sudo python3 src/live.py --mode nfm --freq 446.00625 --display
```

[Donanım ve canlı kullanım](docs/README.md) · [Eğitim ve model dönüşümü](training/README.md) · [Test seti](test-seti/README.md)

## Model

Canlı akışta kart her 250 ms'de son bir saniyelik sesi işler. CPU bu sesten 40 × 98 boyutunda bir log-Mel spektrogramı çıkarır. [Evrişimli sinir ağı](model/kws_cnn.onnx) (CNN), altı anahtar kelime, diğer konuşmalar ve gürültü için sekiz skor üretir.

Model 94.248 parametre, beş evrişim ve üç maksimum havuzlama katmanı içerir. Son 1 × 7 evrişimi global ortalama havuzlama ve doğrusal çıkış katmanı izler. O1'in C7x/MMA hızlandırıcısı için hazırlanan [INT8 TIDL derlemesi](model/artifacts/allowedNode.txt), ONNX grafiğindeki 16 düğümü tek alt grafikte toplar. Kanal işleme, özellik çıkarımı, softmax ve alarm kararı CPU'da çalışır.

### Uyarı kararı

Sistem son iki pencerenin sınıf olasılıklarını ortalar. Altı anahtar kelimenin toplam olasılığı [karar eşiğine](model/meta.json) ulaştığında en yüksek olasılıklı kelimeyi gösterir. Aynı kelime için iki uyarı arasında en az bir saniye geçer.

Normal modun eşiği **0,776**, hassas modun eşiği **0,731** olarak belirlendi. Eşik seçiminde test setinden ayrı, hedef kelime içermeyen 120 dakikalık bir akış kullanıldı. Bu akışta normal ve hassas modlar için sırasıyla saatte 5 ve 10 yanlış uyarı hedeflendi.

### Eğitim verisi ve yöntem

Eğitim WSL2 üzerinde PyTorch ile iki aşamada gerçekleştirildi. İlk aşamada MSWC'deki Türkçe kelimelerle bir özellik çıkarıcı eğitildi. İkinci aşamada modele zaman ekseninde çalışan 1 × 7 evrişim katmanı ve sekiz sınıflı çıkış eklenerek ince ayar yapıldı.

Common Voice ve FLEURS cümlelerinden MMS_FA ile ayrılan kelimeler, Piper ve XTTS ile üretilen konuşmalar ve MUSAN arka plan sesleri eğitim havuzunda birleştirildi. Etiketler kaynak klasörlerinden alındı. Farklı kanal koşullarını temsil etmek için dar ve geniş bant FM benzetimleri kullanıldı.

İki tur boyunca modelin yanlış uyarı verdiği örnekler eğitim verisine eklendi. Son turda **42.338 eğitim ve 9.197 doğrulama örneği** kullanıldı. Model ONNX opset 11 biçiminde dışa aktarıldı ve TI edgeai-tidl-tools ile derlendi.

### Değerlendirme

Ana başarı ölçütü, altı anahtar kelime için ayrı ayrı hesaplanan F1 puanlarının aritmetik ortalamasıdır. **Makro F1** her kelimeye eşit ağırlık verir. Kaçırılan kelimeler, yanlış kelime tahminleri ve hedef kelime içermeyen kliplerdeki uyarılar puanı düşürür.

## Sonuçlar

| O1 üzerinde ölçülen değer | Normal | Hassas |
|---|---:|---:|
| Karar eşiği | 0,776 | 0,731 |
| Makro F1 | **0,8109** | **0,8200** |
| Hedef kelime içeren 300 klipte uyarı çıkmayanların oranı | %19,33 | %17,33 |
| Hedef kelime içermeyen 100 klipte yanlış uyarı | 0 | 0 |
| Ayrı 120 saniyelik negatif akışta yanlış uyarı | 0 | 1 |
| Pencere başına ortalama işlem süresi | 8,7 ms | 8,8 ms |
| Pencere başına işlem süresi, 95. yüzdelik | 9,3 ms | 11,8 ms |
| İşlem kapasitesi (pencere/s) | 114,8 | 113,8 |

Hassas modda uyarı verilmeyen hedef klip sayısı 58'den 52'ye düştü. Hedef kelime içermeyen iki dakikalık akışta normal mod hiç uyarı vermedi, hassas mod bir kez uyarı verdi. Bu süre, sahadaki saatlik yanlış uyarı oranını güvenilir biçimde tahmin etmek için yetersizdir.

İşlem süresi log-Mel hesabını, model çıkarımını ve skor hesabını kapsar. Sinyal alımı, demodülasyon ve bir saniyelik pencerenin dolması ölçümün dışındadır.

Bilgisayarda FP32 ONNX modeliyle ölçülen makro F1 normal modda 0,8227, hassas modda 0,8279 oldu.

### Testin kapsamı

Test setinde birer saniyelik 200 dar bant FM ve 200 geniş bant FM klibi bulunur. Her klip tek pencerede değerlendirildi. Bazı klipler aynı kaynak sesin farklı kanal koşullarındaki sürümleridir. Özellikle “yangın” ve “tehlike” için daha fazla konuşmacıyla test gerekir.

Canlı FM radyo denemelerinde hem konuşma hem de müzik sırasında yanlış uyarılar gözlendi. Gerçek bir telsiz vericisiyle dar bant FM saha testi henüz yapılmadı.

## Demo videosu

[T3 Gemstone O1 üzerinde yardım çağrısı tespiti](https://youtu.be/c9LxSi7dR6g)

Demoda kullanılan IQ kaydı, proje sahibinin sesinden dar bant FM benzetimiyle üretildi. O1 kaydı gerçek zamanlı işler ve algıladığı anahtar kelimeleri ekranda gösterir.

## Bu yarışmadaki katkı

Yankı bu yarışma için bireysel olarak geliştirildi. Çalışma, RTL-SDR sinyalinin işlenmesini, Türkçe anahtar kelime modelinin eğitimini ve modelin O1 üzerinde TIDL ile çalıştırılmasını kapsar.

## Kullanılan yapay zekâ araçları

- **Claude Code (Anthropic)** yazılım geliştirme, model eğitimi ve kart denemelerinde kullanıldı.
- **ChatGPT (OpenAI)** teknik sonuçların değerlendirilmesinde, takım adı seçiminde ve metinlerin hazırlanmasında kullanıldı.
- **Codex (OpenAI)** depo incelemesi, eğitim betiklerinin bir araya getirilmesi ve belge düzenleme çalışmalarında kullanıldı.

## Takım ve lisans

- **Takım:** Yankı
- **Takım Kaptanı:** isaidsari
- **T3 Gemstone Forum:** [@iss](https://community.t3gemstone.org/u/iss/summary)
- **Üyeler:** isaidsari (bireysel)
- **Danışman:** Yok.
- **Lisans:** [MIT](LICENSE). Üçüncü taraf bileşenlerin ve verilerin lisansları aşağıda yer alıyor.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

  | Bileşen | Kullanım | Kaynak | Lisans |
  |---|---|---|---|
  | NumPy | Sinyal işleme, log-mel (kartta) | [github.com/numpy/numpy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | BSD-3-Clause |
  | ONNX Runtime | Çıkarım (kartta, TI derlemesi referans ortamda hazır) | [github.com/microsoft/onnxruntime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) | MIT |
  | TI Edge AI SDK / edgeai-tidl-tools | TIDL derleme ve TIDL yürütme sağlayıcısı | [github.com/TexasInstruments/edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/LICENSE) | TI Text File License (yalnız TI cihazlarıyla kullanım) |
  | rtl-sdr (librtlsdr, `rtl_sdr`) | Canlı demoda IQ alımı (ayrı süreç olarak çağrılır) | [github.com/osmocom/rtl-sdr](https://github.com/osmocom/rtl-sdr/blob/master/COPYING) | GPL-2.0 |
  | alsa-utils (`arecord`) | İsteğe bağlı mikrofon girişi (ayrı süreç olarak çağrılır) | [github.com/alsa-project/alsa-utils](https://github.com/alsa-project/alsa-utils/blob/master/COPYING) | GPL-2.0 |
  | PyTorch | Eğitim ve ONNX'e dışa aktarma (bilgisayarda) | [github.com/pytorch/pytorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | BSD-3-Clause |
  | ONNX | Model biçimi ve dışa aktarma | [github.com/onnx/onnx](https://github.com/onnx/onnx/blob/main/LICENSE) | Apache-2.0 |
  | torchaudio | Eğitim verisinin hizalanması (bilgisayarda) | [github.com/pytorch/audio](https://github.com/pytorch/audio/blob/main/LICENSE) | BSD-2-Clause |
  | MMS_FA hizalama modeli | Common Voice cümlelerinden kelime kesimi (bilgisayarda, teslim edilmez) | [torchaudio MMS_FA](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.MMS_FA.html) | CC BY-NC 4.0 |
  | Multilingual Spoken Words Corpus | Eğitim ve test kaynak havuzu | [mlcommons.org](https://mlcommons.org/datasets/multilingual-spoken-words/) | CC BY 4.0 |
  | Mozilla Common Voice (Türkçe) | Eğitim ve test kaynak havuzu | [commonvoice.mozilla.org](https://commonvoice.mozilla.org/tr/datasets) | CC0 1.0 |
  | FLEURS Türkçe | Eğitim ve test kaynak havuzu | [Google FLEURS](https://huggingface.co/datasets/google/fleurs) | CC BY 4.0 |
  | MUSAN | Arka plan gürültüsü | [OpenSLR 17](https://www.openslr.org/17/) | CC BY 4.0 |
  | XTTS v2 | Sentetik eğitim konuşması | [Coqui XTTS v2](https://huggingface.co/coqui/XTTS-v2) | Coqui Public Model License (CPML) |
  | Piper TTS sesi tr_TR-dfki-medium | Az örnekli kelimelerin tamamlanması (eğitim verisi) | [huggingface.co/rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices/blob/main/tr/tr_TR/dfki/medium/MODEL_CARD) | CC BY-NC-SA 4.0 |

  CC BY-NC lisanslı MMS_FA modeli ve CC BY-NC-SA lisanslı Piper sesi yalnız eğitim verisinin
  hazırlanmasında, ticari olmayan bu yarışma çalışması kapsamında kullanılmıştır; bunlar teslim
  edilen yazılıma ve model dosyalarına dahil değildir.
