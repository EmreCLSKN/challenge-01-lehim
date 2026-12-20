<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/afla-logo-dark.svg">
    <img src="docs/afla-logo.svg" alt="AFLA - kuru incir ön ayıklama" width="420">
  </picture>
</p>

# AFLA: Kuru incirde aflatoksin şüphesinin UV floresansla uçta tespiti

365 nm UV ışık altında çekilen her kuru incir görüntüsünde inciri bulan ve "temiz" ya da "şüpheli"
olarak sınıflandıran, T3 Gemstone O1'in TIDL hızlandırıcısı için derlenmiş bir YOLO26n ile internetsiz
çalışan ön ayıklama sistemi.

**Proje tanıtım videosu:** https://youtu.be/KWdipC9UWx0

<p align="center">
  <a href="https://youtu.be/KWdipC9UWx0"><img src="https://img.youtube.com/vi/KWdipC9UWx0/hqdefault.jpg" alt="AFLA proje tanıtım videosu" width="60%"></a>
</p>

![Modelin UV karelerindeki kararları: kırmızı aflatoksinli, yeşil temiz, sayı modelin olasılığı](docs/incir_kolaj_yatay.jpg)

*UV fener altında çekilmiş 78 incir karesi ve modelin kararları: kırmızı kutu aflatoksinli, yeşil kutu temiz; sayı modelin o sınıf için verdiği olasılıktır.*

## Problem ve kullanım senaryosu

Aflatoksin, *Aspergillus* küflerinin ürettiği, kanserojen bir toksindir ve kuru incir ihracatında
en sık ret nedenlerinden biridir. Aflatoksinli incirlerin bir kısmı 365 nm UV ışık altında parlak
yeşilimsi-sarı (BGY, *bright greenish-yellow*) floresans verir. Bugün işletmelerde bu ön ayıklama
karanlık odalarda, işçilerin UV lamba altında incirleri tek tek elle seçmesiyle yapılır: işçi UV
ışığa maruz kalır, yorgunlukla dikkat düşer ve karar kişiden kişiye değişir.

AFLA bu işi kapalı bir kabinde yapar: incir tablaya gelir, UV altında görüntülenir, model kararı
verir ve incir "temiz" ya da "şüpheli" kutusuna ayrılır. AFLA laboratuvar analizinin yerini almaz;
elle yapılan UV ön ayıklamasını otomatikleştirir ve şüpheli incirleri analize yönlendirir.

**Neden uçta (kart üzerinde):**

- **Gecikme:** Karar her incir için tabla dönmeden verilmeli. Buluta gidip gelmek ağ gecikmesi ve
  kesinti riski ekler; kartta tek görüntünün çıkarımı milisaniyeler sürer.
- **Bağlantı:** Ayıklama kabinleri depo ve tarla yakınındaki tesislerde çalışır, internet güvenilir
  değildir. Kurulumdan sonra sistem hiçbir dış kaynağa ihtiyaç duymaz.
- **Maliyet ve ölçek:** Kabin başına bir T3 Gemstone O1 kartı, sunucu ya da abonelik gerektirmez; küçük
  üreticiler de kullanabilir.
- **Veri:** Üreticinin parti görüntüleri tesisten çıkmaz.

## Donanım düzeneği

| Parça | Model | Bağlantı |
|---|---|---|
| Kart | T3 Gemstone O1 (TI AM67A / J722S, C7x DSP + MMA hızlandırıcı) | — |
| Kamera | G-TEK X52 720p USB webcam (UVC) | USB 2.0, T3 Gemstone O1'in USB-A girişi |
| UV ışık | 365 nm UV-A el feneri | kabine sabit, pil |
| Optik filtre | Sarı polikarbon cam tasarımda var; **bu teslimdeki çekimlerde takılı değildi** | kamera önü |
| Kabin ve tabla | 3D baskı (PLA), iç yüzey mat siyah | — |

<p align="center">
  <img src="docs/duzenek.jpg" alt="3D baskı mekanik parçalar: kamera kolu, tabla gövdesi, raylar, dişliler" width="49%">
  <img src="docs/parcalar_boya.jpg" alt="Parçaların mat siyah boyanması" width="49%">
</p>

![UV ışık altında tablada bir incir](docs/uv_cekim.jpg)

Bu teslimdeki veri, kamera ile UV fener birbirine sabitlenip incir tablanın üzerindeyken, karanlıkta ve
filtresiz çekildi. Mekanik parçalar basıldı; otomatik ayırma yapan tam kabin henüz veri çekiminde
kullanılmadı.

**Uzaktan erişim ve simüle kamera:** Takımın fiziksel bir T3 Gemstone O1'i yok; kart ölçümü T3'ün
uzaktan erişim kartlarında yapılır. Bu kartlara takıma özel çevre birimi bağlanamadığı için kamera
görüntüleri düzenekte kaydedilip karta dosya olarak verildi. T3 Gemstone ekibinin 14.12.2026'da
forumda verdiği yanıta göre, fiziksel müdahale gerektiren sensör ya da kamera verisi simüle
edilebilir ve bunun belirtilmesi yeterlidir. Uygulama gerçek kamerayla da aynı kodla çalışır
(`src/demo.py --kaynak 0`).

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (requirements.txt, apt.txt, varsa model dosyalarının indirilmesi ve kurulum.sh)
# Ek paket yok: numpy, OpenCV ve TIDL destekli onnxruntime referans ortamda hazır gelir.
# Model (ONNX) ve TIDL için derlenmiş dosyalar repoda, model/ altındadır; indirme gerekmez.
sudo bash takimlar/afla/src/kart_kontrol.sh     # ortamı ve TIDLExecutionProvider'ı doğrular

# Uygulamayı çalıştırma
cd takimlar/afla && sudo su
source /opt/t3-edgeai-env
python3 src/demo.py --kaynak 0 --pencere                       # USB kamera (/dev/video0)
python3 src/demo.py --kaynak demo/test_videosu.mp4 --ust-alt --http 8080   # kayıtlı video, tarayıcıda izle

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim afla
```

`degerlendir.sh` önce modeli TIDL hızlandırıcısıyla, sonra aynı test setini yalnız CPU ile
çalıştırır; ikisinin hızını ve tahmin uyumunu `sonuc.json`'daki `ek_metrikler`'e yazar. Görüntü
başına tahminler `tahminler.csv`'dedir.

## Model

- **Mimari:** YOLO26n (Ultralytics, 2,39 M parametre). Girdi 640×480 RGB (karenin ortasından 4:3). Model inciri bulur ve iki sınıfa skor verir; "şüpheli olasılığı" = şüpheli skoru / (şüpheli + temiz skoru). İncir bulunamazsa değerlendirmede güvenli taraf seçilir (şüpheli), demoda "INCIR YOK" yazılır.
- **Model biçimi:** ONNX (opset 11, sabit 1×3×480×640 girdi, 3 ham çıktı) + TIDL artifacts: `model/artifacts/` (8 bit); bulunamazsa ya da hızlandırıcı açılıştaki deneme çıkarımına 60 saniye içinde yanıt vermezse uygulama aynı ONNX modelini CPU'da çalıştırır.
- **Model dosyaları:** [`model/afla_yolo26n.onnx`](model/afla_yolo26n.onnx), [`model/afla_yolo26n.pt`](model/afla_yolo26n.pt) (PyTorch ağırlıkları), [`model/artifacts/`](model/artifacts), [`model/tidl_derleme.json`](model/tidl_derleme.json) (derleme özeti), [`model/model_bilgi.json`](model/model_bilgi.json).
- **Görev türü:** İkili sınıflandırma: `temiz`, `supheli`. Etiket **incir başınadır**: "şüpheli" = bize aflatoksinli grupta verilen incir, "temiz" = temiz grupta verilen incir. Bu ayrım incir başına laboratuvar ölçümü değildir.
- **Başarım metriği ve gerekçesi:** **F2 skoru (pozitif sınıf: şüpheli).** İki hata türünün bedeli eşit değildir: kaçırılan bir aflatoksinli incir (yanlış negatif) tüketiciye ve ihracat partisine ulaşır ve partinin tamamının reddine yol açabilir; yanlışlıkla şüpheli ayrılan temiz bir incir (yanlış pozitif) yalnızca ikinci kontrole gider. F2, duyarlılığa (yakalama oranı) kesinlikten 4 kat fazla ağırlık verir ama her inciri "şüpheli" demeyi de cezalandırır; düz doğruluk ise sınıflar dengesiz olduğunda (çoğu incir temizdir) yanıltıcıdır. Ek olarak duyarlılık, yanlış ret oranı, kesinlik, F1, dengeli doğruluk ve ROC AUC raporlanır.
- **Eğitim verisi:** Takımın çektiği **gerçek** UV videolarından seçilmiş 1280×720 kareler; sentetik görüntü kullanılmadı. 31 incir: eğitim 200 fotoğraf (25 incir), doğrulama 48 fotoğraf (6 incir). Her incirin üst ve alt yüzünden 4'er kare, incir başına bir kutu. Veri paylaşılmamıştır, takımın kendi verisidir.
- **Test verisi:** `test-seti/` T3 sınıflandırma biçimindedir: 64 gerçek fotoğraf, 8 incir (4 temiz, 4 şüpheli). Ayrım **incir başınadır**; bu incirlerin hiçbir karesi eğitimde, doğrulamada ya da TIDL kalibrasyonunda kullanılmadı. Dosya adı `gercek_<sınıf>_<incir>_<yüz>_<kare>` biçimindedir. Lekesi temiz gruba uymayan bir incir (T16) bütün kümelerden çıkarıldı.
- **Eğitim süreci:** COCO ön eğitimli `yolo26n.pt`, 150 epoch, 640 piksel, batch 16, RTX 4050. Sınıf bilgisi renkte olduğu için ton artırması çok düşük (0,005); aflatoksinli çekimlerin zemini daha koyu olduğundan parlaklık artırması yüksek (0,6); 180° döndürme ve çevirme. En iyi epoch doğrulama kümesinde seçildi; karar eşiği 0,5'te bırakıldı, test setine göre ayarlanmadı. Betikler: [`training/`](training).
- **Model neden değişti:** Önceki sürüm yalnızca sentetik görüntüyle eğitilmiş bir MobileNetV2 idi; gerçek fotoğraflarda her inciri "şüpheli" buldu. Aynı MobileNetV2'yi gerçek fotoğraflarla yeniden eğittiğimizde test skoru iyi göründü, ama incir görüntüden silindiğinde de 64 fotoğrafın 60'ında aynı cevabı verdi: inciri değil zemini öğrenmişti. YOLO26n aynı sınamada, incir silinince 64 fotoğrafın 48'inde hiç incir bulmadı. Zeminler iki sınıf arasında değiştirilince 32 şüpheli fotoğrafın 32'sini yine yakaladı, 32 temiz fotoğrafın 19'unu doğru bildi ([`training/zemin_sinamasi.py`](training/zemin_sinamasi.py)). Eski betikler [`training/onceki_mobilenetv2/`](training/onceki_mobilenetv2) altındadır.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools **11_00_06_00** (AM67A), eğitim kümesinden 20 kalibrasyon görüntüsü, 3 yineleme, `accuracy_level=1`. TIDL'in desteklemediği 5×5 MaxPool, birebir aynı sonucu veren iki 3×3 MaxPool ile değiştirildi. Ağ **8 bite** nicemlendi; x86 üzerindeki TIDL öykünmesinde 64 test fotoğrafının 63'ünde float modelle aynı kararı verdi (olasılık farkı ort. 0,012). Betikler: [`training/disa_aktar.py`](training/disa_aktar.py), [`training/tidl_derle.py`](training/tidl_derle.py).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Derleyici ONNX Runtime grafındaki 363 düğümün 363'ünü tek bir TIDL alt grafında C7x DSP + MMA'ya ayırdı. Bu, derleme sonucudur; kartta hızlandırıcıyla çıkarım henüz doğrulanmadı (bkz. [Sonuçlar](#sonuçlar)). CPU'da (Cortex-A53) görüntünün okunması, kırpma ve küçültme, 0–1 ölçekleme ve üç ham çıktıdan en güçlü tespitin seçilmesi kalır.
- **Hazır model kullanıldıysa:** Başlangıç ağırlıkları Ultralytics YOLO26n (COCO), **AGPL-3.0**. Takım verisiyle ince ayarlandı.

## Sonuçlar

**Uzak T3 Gemstone O1 kartında ölçüm (o1-03, 20 Aralık 2026, `t3-gem-o1-edgeai` 11.0, SDK 11_00_00):**

| | Değer |
|---|---|
| Çalışma yolu | CPU (Arm Cortex-A53, 4 çekirdek) |
| F2 (şüpheli) | **0,9412** |
| Duyarlılık | 1,00 (32/32 şüpheli yakalandı) |
| Kesinlik | 0,762 |
| Yanlış ret oranı | %31 (10/32 temiz) |
| Doğruluk | %84 (54/64) |
| ROC AUC | 0,984 |
| FPS | 1,52 |
| Gecikme (ortalama / p95) | 659 ms / 671 ms (ön işleme 39 ms + model 620 ms) |
| Örnek sayısı | 64 (8 incir) |

Karttaki F2, PC'deki float modelle birebir aynıdır (0,9412); model kartta doğru çalışmaktadır.

**Hızlandırıcının (TIDL) durumu:** Derleyici ağın 363 düğümünün tamamını C7x/MMA hızlandırıcısına ayırdı
(`model/tidl_derleme.json`; 8 bit, x86 öykünmesinde F2 0,947). Uzak kartta Edge AI paketi kurulup kart yeniden
başlatıldıktan sonra TIDL oturumu açıldı (`TIDLExecutionProvider`, 363/363 düğüm), ancak ilk çıkarım 2 dakika içinde
sonuç vermedi. Nedeni teslim süresi içinde bulunamadı; bu yüzden yukarıdaki kart ölçümü CPU iledir.

**Jüri ölçümü için iki katmanlı koruma:** Hızlandırıcı jürinin kartında da yanıt vermezse proje zaman aşımına düşmez.
(1) `src/afla_t3/siniflandirici.py` hızlandırıcıyı önce ayrı bir süreçte dener; 60 saniyede sonuç gelmezse CPU ile
devam eder. (2) `degerlendir.sh` değerlendirmenin tamamını 600 saniye ile sınırlar; aşılırsa ya da hata olursa aynı test
setini yalnız CPU ile yeniden ölçer. Her iki durumda da geçerli bir `sonuc.json` yazılır. Hangi yolun kullanıldığı
`ek_metrikler.tidl_kullanildi` (1 = hızlandırıcı, 0 = CPU) ve `tidl_denemesi_basarisiz` alanlarında görünür.
Hızlandırıcı çalışırsa `degerlendir.sh` aynı test setini CPU ile de ölçüp hızlanmayı (`tidl_hizlanma_cikarim`) yazar.

Kart öncesi doğrulama (PC, 64 gerçek test fotoğrafı):

| | Float model (CPU) | 8 bit TIDL (x86 öykünmesi) |
|---|---|---|
| F2 (şüpheli) | 0,941 | 0,947 |
| Duyarlılık | 1,00 (32/32) | 1,00 (32/32) |
| Yanlış ret | %31 (10/32) | %28 (9/32) |
| Doğruluk | %84 (54/64) | %86 (55/64) |
| ROC AUC | 0,984 | 0,977 |

Demo videosundaki aynı 8 incirde (kare çoğunluğuyla, float model) 4 şüphelinin 4'ü yakalandı, 4 temizin 3'ü temiz
bulundu; yanlış alarm T15'tir.

**Sınırlar:** Test seti yalnızca 8 incirdir ve aynı incirin kareleri birbirine benzer, bu yüzden skorlar kaba bir
göstergedir. Yanlış alarmların çoğu tek bir temiz incirden (T15) gelir. Bütün çekimler tek kamera, tek fener ve tek oturumdandır.

## Demo videosu

**Video:** https://youtu.be/KWdipC9UWx0

Video, uzak T3 Gemstone O1 kartında (o1-03) CPU ile çalışan `src/demo.py`'nin kesintisiz ekran kaydıdır; görüntü kartın
uzak masaüstündeki tarayıcıda (`--http 8080`) izlenmiştir. Girdi [`demo/test_videosu.mp4`](demo/test_videosu.mp4):
eğitimde **kullanılmamış** 8 incirin gerçek UV videosu. CPU'da kare başına ~1,3 sn sürdüğü için videonun her 10. karesi
kullanıldı (47 kare, incir başına ~7 sn). Kare üstünde "SIMULE KAMERA" yazısı, cihaz adı, sınıf, şüpheli olasılığı,
çıkarım süresi ve FPS görünür. Doğru cevaplar: [`demo/README.md`](demo/README.md).

## Bu yarışmadaki katkı

AFLA'nın mekanik tasarımı, Gazebo simülasyonu ve klasik görüntü işleme yazılımı, takımın daha önce başlattığı kuru
incir ayıklama çalışmasına dayanır ([AFLA reposu](https://github.com/AzraDeveli/AFLA)). Yapay zekâ modeli ve T3 Gemstone O1 uygulaması
bu yarışma için geliştirildi:

- **Görev tanımı:** T3 test seti biçimine uygun görüntü sınıflandırma ve başarım metriği olarak F2,
- **Gerçek verinin toplanması:** 40 incirin UV altında üst ve alt yüz videoları, incir başına ayrılmış eğitim/doğrulama/test kümeleri,
- **Modelin eğitilmesi:** YOLO26n ince ayarı, modelin zemine değil incire baktığının sınanması, ONNX'e aktarma,
- **TIDL'e uyarlama:** edgeai-tidl-tools ile derleme, ağın tamamının hızlandırıcıya ayrıldığının doğrulanması, nicemleme kaybının ölçülmesi,
- T3 Gemstone O1 için değerlendirme betiği, canlı demo uygulaması ve kart kontrol betiği.

## Kullanılan yapay zekâ araçları

- **Claude (Anthropic, Claude Code):** `src/` ve `training/` altındaki kodun ve TIDL derleme akışının yazılması, modelin eğitilip sınanması, kuralların ve TI dokümantasyonunun incelenmesi, bu README'nin taslağı. Kod PC'de ve uzak T3 Gemstone O1 kartında (CPU) denendi.

## Teşekkür

Veri setimizi oluşturabilmemiz için örnek incirleri gönderen T.C. Tarım ve Orman Bakanlığı **İncir Araştırma
Enstitüsü Müdürlüğü**'ne ve enstitüde görev yapan, projemize destek olan bilgisayar yüksek mühendisi ile gıda
yüksek mühendisine teşekkür ederiz.

## Takım ve lisans

- **Takım:** AFLA
- **Takım Kaptanı:** [azradeveli](https://github.com/AzraDeveli)
- **Üyeler:** [alihaydarsucu](https://github.com/alihaydarsucu), [msake592](https://github.com/msake592)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** **Ultralytics YOLO26 (AGPL-3.0):** `model/` altındaki eğitilmiş ağırlıklar ve bunlardan üretilen ONNX / TIDL dosyaları ile `training/` altında Ultralytics kullanan betikler (`egit.py`, `disa_aktar.py`, `zemin_sinamasi.py`) AGPL-3.0 koşullarına tabidir ([lisans metni](https://www.gnu.org/licenses/agpl-3.0.html)); takımın diğer kodu referans reponun lisansındadır. Kartta çalışan kod Ultralytics paketini kullanmaz. Diğerleri: PyTorch (BSD-3-Clause), ONNX / ONNX Runtime (Apache-2.0 / MIT), TI edgeai-tidl-tools ([TI Text File License](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/LICENSE); yalnız TI cihazlarında kullanım içindir), OpenCV (Apache-2.0), NumPy (BSD-3-Clause). Önceki sürüm: torchvision MobileNetV2 (BSD-3-Clause).
