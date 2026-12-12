# BEAT Drone Göz

İnsansız hava aracı görüntülerinde **İnsan** ve **Taşıt** nesnelerini, internet ya da harici hızlandırıcı olmadan, tamamen T3 Gemstone O1 kartı üzerinde gerçek zamanlı tespit eden yapay zekâ çözümü.

## Problem ve kullanım senaryosu

Arama-kurtarma, afet sonrası hasar tespiti ve sınır/alan güvenliği gibi görevlerde drone'dan alınan görüntüdeki insanların ve araçların hızla bulunması gerekir. Bu görevlerin yapıldığı sahada çoğu zaman güvenilir internet bağlantısı yoktur; görüntüyü buluta ya da yer istasyonuna göndermek gecikme, bant genişliği ve veri gizliliği sorunları doğurur.

Çıkarımı drone üzerindeki kartta (uçta) yapmak bu sorunları ortadan kaldırır: görüntü karttan çıkmaz, sonuç milisaniyeler içinde elde edilir ve bağlantı koptuğunda da sistem çalışmaya devam eder. Yüksek irtifadan çekilen görüntülerde insanlar çoğunlukla 15–30 piksel boyutundadır; bu nedenle çözüm, kareyi parçalara bölerek küçük nesneleri yakalayan bir tespit akışı kullanır.

## Donanım düzeneği

[Kamera henüz belirlenmedi; kullanılan kamera, model adı ve bağlantı şekli (USB / MIPI CSI) eklenecek.]

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (requirements.txt, apt.txt, varsa model dosyalarının indirilmesi ve kurulum.sh)
[TIDL derlemesi tamamlanınca eklenecek]

# Uygulamayı çalıştırma
[kamera akışıyla canlı çalıştırma komutu eklenecek]

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim beat
```

## Model

- **Mimari:** YOLO tabanlı tek aşamalı nesne tespit modeli, giriş boyutu 640×640; 1920 piksel genişliğindeki kareler örtüşen 640×640 parçalara bölünerek işlenir. [Karta taşınacak son mimari TIDL derleme sonuçlarına göre kesinleşecek.]
- **Model biçimi:** ONNX, TIDL 11.0 ile INT8 olarak derlenmiş.
- **Model dosyaları:** [`model/` altında ya da HuggingFace bağlantısı eklenecek]
- **Görev türü:** Nesne tespiti, 2 sınıf: Taşıt (0), İnsan (1).
- **Başarım metriği ve gerekçesi:** mAP@0.5. Görev, nesnenin konumunu ve sınıfını birlikte doğru bulmayı gerektirir; mAP@0.5 hem kaçırılan nesneleri (geri çağırma) hem de yanlış alarmları (kesinlik) tüm güven eşiklerinde birlikte ölçer ve nesne tespitinde yaygın kullanılan karşılaştırılabilir bir ölçüttür. 0.5 örtüşme eşiği, birkaç piksellik kutu kaymasının büyük etki yarattığı çok küçük nesneler için uygundur. İnsan ve Taşıt sonuçları ayrıca raporlanır.
- **Eğitim verisi:**
  - TEKNOFEST Yapay Zekâ yarışması drone görüntüleri (İnsan ve Taşıt etiketli kareler), YOLO biçiminde.
  - VisDrone2019-DET (train): şehir içi drone görüntüleri; yaya ve insan → İnsan, otomobil, kamyonet, kamyon, otobüs, bisiklet, motosiklet ve üç tekerlekliler → Taşıt olarak eşlendi.
  - Kareler 1920 piksel genişliğe getirilip örtüşen 640×640 parçalara bölündü; insan içeren parçalar eğitimde daha sık gösterildi.
- **Test verisi:** [`test-seti/` klasöründeki verinin kaynağı, boyutu ve biçimi eklenecek. Test verisi eğitimde hiç kullanılmamış ayrı bir uçuştan seçilecek.]
- **Eğitim süreci:** Ultralytics, PyTorch 2.11 (CUDA 12.8), tek NVIDIA RTX 5060 dizüstü GPU. COCO üzerinde önceden eğitilmiş ağırlıklardan başlanarak ince ayar yapıldı; önce tam karelerde, ardından 640×640 parçalarda ve son olarak VisDrone eklenmiş birleşik veriyle eğitildi. Betikler `training/` altında.
- **Hızlandırıcıya derleme:** [TI edgeai-tidl-tools 11.0 ile ONNX → TIDL INT8 derleme adımları eklenecek]
- **Hızlandırıcıda / CPU'da çalışan kısım:** [Derleme sonrası eklenecek. Planlanan: omurga ve tespit başlığı C7x/MMA hızlandırıcısında; kutu çözümleme, NMS ve parçaların birleştirilmesi ARM CPU'da.]
- **Hazır model kullanıldıysa:** Ultralytics YOLO COCO ön eğitimli ağırlıkları (AGPL-3.0).

## Sonuçlar

[`olcum/calistir.py` ile `test-seti/` üzerinde elde edilen sonuçlar kartta ölçüldükten sonra eklenecek.]

| | Değer |
|---|---|
| mAP@0.5 | |
| FPS | |
| Gecikme ortalama / p95 (ms) | |

Bilgisayardaki ön sonuçlar (ayrı bir uçuştan alınmış doğrulama verisi, 640×640 parçalar, PyTorch FP32): Taşıt mAP@0.5 0,931, İnsan mAP@0.5 0,461. Kartta INT8 sonuçları ölçülünce hızlandırıcılı ve yalnız CPU çalışmanın karşılaştırması eklenecek.

## Demo videosu

[YouTube bağlantısı eklenecek.]

## Bu yarışmadaki katkı

Proje, takımın TEKNOFEST Yapay Zekâ yarışması için yaptığı drone görüntülerinde İnsan ve Taşıt tespiti çalışmasından türetilmiştir. Bu yarışma süresinde: küçük insanlar için parçalı (tiling) eğitim akışı kuruldu, VisDrone verisi eklenerek ve insan içeren örnekler ağırlıklandırılarak İnsan sınıfının başarımı yükseltildi (mAP@0.5 0,26 → 0,46), model ONNX'e dönüştürüldü ve T3 Gemstone O1'in TIDL hızlandırıcısına INT8 olarak taşındı.

## Kullanılan yapay zekâ araçları

Claude Code (Anthropic): veri hazırlama ve dönüştürme betiklerinin yazılması, eğitim denemelerinin planlanması ve izlenmesi, ONNX/TIDL dönüştürme adımları ve bu README'nin taslağı için kullanıldı.

## Takım ve lisans

- **Takım:** beat
- **Takım Kaptanı:** klashain
- **Üyeler:** klashain, AyberkTheGrift
- **Danışman:** Var
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Ultralytics YOLO, AGPL-3.0, https://github.com/ultralytics/ultralytics
  - VisDrone2019-DET, yalnızca akademik/araştırma amaçlı kullanım, https://github.com/VisDrone/VisDrone-Dataset
  - TEKNOFEST Yapay Zekâ yarışması veri seti, TEKNOFEST kullanım koşulları
  - TI edgeai-tidl-tools, BSD-3-Clause, https://github.com/TexasInstruments/edgeai-tidl-tools
