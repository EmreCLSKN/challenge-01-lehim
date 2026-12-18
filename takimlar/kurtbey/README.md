# Ev Durum Algılama: Ev Asistanı Drone'un Görme Modülü

Ev içinde uçan bir asistan drone'un kamerasından doğalgaz vanası, lamba ve perdenin açık/kapalı durumunu T3 Gemstone O1'in TIDL hızlandırıcısında gerçek zamanlı algılayan YOLOX-nano-lite modeli.

## Problem ve kullanım senaryosu

Ev sahibi dışarıdayken "doğalgazı kapattım mı?", "ışık açık mı kaldı?", "perdeler kapalı mı?" gibi soruların cevabını bilmek ister. Uzun vadeli hedefimiz, evde şarj istasyonunda bekleyen, sesli ya da telefondan gelen komutla ilgili odaya uçup durumu kontrol eden ve sonucu bildiren bir **ev asistanı drone**'dur. Bu proje, o drone'un görme modülüdür: drone kamerasından gelen her karede altı durumu tespit eder.

| Sınıf | Anlamı |
|---|---|
| `vana_acik` / `vana_kapali` | Doğalgaz vanasının kolu boruya paralel (açık) ya da dik (kapalı) |
| `isik_acik` / `isik_kapali` | Ayaklı lambanın yanıp yanmadığı |
| `perde_acik` / `perde_kapali` | Pencere perdelerinin açık ya da kapalı olduğu |

**Neden uçta (kart üzerinde)?**
- **Mahremiyet:** Ev içi görüntüler (yatak odası, çocuk odası) buluta gönderilmez, kart üzerinde işlenip yalnızca "vana kapalı" gibi bir sonuç dışarı çıkar.
- **Gecikme ve bağlantı:** Uçan bir aracın kararları internet kesintisinden etkilenmemelidir; algılama, drone'un üzerindeki kartta gerçek zamanlı yapılır.
- **Enerji ve ağırlık:** 4 TOPS'luk hızlandırıcı, ayrı bir GPU'ya göre çok daha düşük güç ve ağırlıkla drone'a uygundur.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A, 2× C7x DSP + MMA, 4 TOPS), T3 Gemstone uzaktan erişim sistemi üzerinden.
- **Sensör:** Gazebo Harmonic simülasyonunda **PX4 otopilotuyla otonom uçan** drone'un (PX4 SITL, x500 gövdesi) öne bakan kamerası (640×480, yatay görüş açısı 69°, 15° aşağı eğik). Drone, odanın ortasındaki şarj istasyonundan kalkar, sırayla vana, lamba ve perdelerin önüne gidip bakar, sonra istasyona dönüp iner. Uzaktan erişimdeki karta fiziksel kamera takılamadığı için T3 Gemstone ekibinin izniyle **simülasyon verisi** kullanılmıştır. Uçuşun kamera kareleri kart üzerindeki uygulamaya kaydedildiği hızda (12 kare/sn) verilir ve çıkarımın tamamı kartta yapılır. Videoda sağ üstteki küçük pencere, drone'u dışarıdan gösteren simülasyon kamerasıdır. Yalnızca gösterim içindir, modele girmez.
- **Fiziksel drone tasarımı:** [docs/drone_tasarim.md](docs/drone_tasarim.md)
- **Gerçek kamera:** `src/canli_demo.py --kamera /dev/videoX` ile aynı uygulama USB/CSI kamerayla da çalışır.
- **Ev raporu ve kararlı tespit:** Uygulama, bir nesneyi ancak art arda karelerde (son 5 karenin en az 3'ünde, kutular örtüşerek) gördüğünde ekrana yazar; durumu bu karelerin skor ağırlıklı çoğunluğudur. Uçuş boyunca kararlı olarak görülen durumlar sol üstteki "Ev raporu"nda birikir ve açık vana görülürse uyarı verir. Bu yalnızca gösterim katmanıdır; resmî ölçüm (`degerlendir.sh`) her kareyi ayrı ve ham model çıktısıyla değerlendirir. Ham çıktıyı görmek için `--ham`.

![Düzenek](docs/duzenek.jpg)

*PX4 ile otonom uçan drone'un kamera karelerinde modelin tespitleri; sağ üstte drone'un dışarıdan görünümü. Kareler T3 Gemstone O1 üzerinde `canli_demo.py --kaydet` ile kaydedilmiştir; üstteki "model" süresi C7x+MMA üzerindeki çıkarım süresi, "akış" ise okuma, ön işleme, çıkarım, çizim ve JPEG kodlama dahil uçtan uca kare hızıdır.*

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: yalnızca Pillow eklenir (numpy, PyYAML, onnxruntime-TIDL referans ortamda hazırdır)
pip install -r takimlar/kurtbey/requirements.txt

# Uygulamayı çalıştırma (PX4 ile uçan drone'un kamera akışı; çıktı http://localhost:8080)
sudo su
source /opt/t3-edgeai-env
python3 takimlar/kurtbey/src/canli_demo.py --model takimlar/kurtbey/model \
    --kareler <px4_demo>/drone --takip <px4_demo>/takip

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim kurtbey
```

## Model

- **Mimari:** YOLOX-nano-lite (TI edgeai-modelmaker), giriş boyutu 416×416
- **Model biçimi:** ONNX + TIDL derleme çıktıları (onnxruntime TIDLExecutionProvider)
- **Model dosyaları:** `model/` altında
- **Görev türü:** Nesne tespiti (6 sınıf)
- **Başarım metriği ve gerekçesi:** mAP@0.5. Drone'un hem nesneyi doğru yerde bulması (kutu) hem de durumunu doğru sınıflandırması (açık/kapalı) gerekir; mAP@0.5 ikisini birlikte ölçer ve yanlış alarm ile kaçırılan durumu aynı anda cezalandırır. IoU eşiği 0,5 seçildi çünkü görev "nesne nerede ve durumu ne?" sorusudur, piksel hassasiyetinde kutu gerekmez.
- **Eğitim verisi:** Gazebo Harmonic ile kendi ürettiğimiz sentetik veri. 120 rastgele oda (oda boyutu, duvar/zemin rengi, ışıklandırma, mobilya, nesne konumu ve durumu rastgele), drone bakış açısından 3.600 görüntü (oda başına 30). Etiketler Gazebo'nun `boundingbox_camera` sensörüyle otomatik üretildi (elle etiketleme yok). Bu sensör yayınladığı görüntünün üzerine kutu çizdiği için, görüntüler aynı konum ve lensteki ikinci (normal) bir kameradan alındı. Kutu ve görüntü, simülasyon zaman damgasıyla eşlendi. İkinci turda, gerçekçi bir evde görülen hatalar üzerine (aşağıda "Genelleme") **100 dokulu oda** daha üretildi: parke/fayans/halı zeminler, düz, çizgili ve motifli duvar kâğıtları ile etiketsiz yanıltıcı eşyalar (kitaplık, mutfak tezgâhı ve fayans, radyatör, tablo, saksı bitkisi, TV, kumaş koltuk), 2.400 görüntü. Üçüncü turda, kalan karışıklıklar için **120 "zor örnekli" oda** üretildi: lambaların hemen yanında saksı bitkileri ve lambaya benzeyen eşyalar; vanaların arkasında fayans paneli ve mutfak tezgâhı; perde kumaşına benzeyen açık renkli yastıklı koltuklar (2.880 görüntü). Toplam yaklaşık 8.900 görüntü. Üretim betikleri `training/sim/` altındadır.
- **Test verisi:** `test-seti/`, eğitimde hiç kullanılmayan 50 farklı odadan (rastgele tohum 10000–10049) 450 görüntü; YOLO biçiminde nesne tespiti test seti. Eğitim odaları 0–119, test odaları 10000–10049 tohumlarıyla üretildiği için aynı oda iki kümede bulunmaz.
- **Eğitim süreci:** T3 edgeai-tensorlab (edgeai-modelmaker r10.1), Ubuntu 22.04, yalnız CPU, toplam 40 epoch. Ayarlar `training/config_ev_durum.yaml` dosyasındadır. Eğitim 24. epoch'ta bellek yetersizliğinden kesildi; kalan 16 epoch, 24. epoch ağırlıklarından aynı öğrenme oranı planıyla (6e-4'ten 1e-4'e kosinüs, mozaik artırma kapalı) devam ettirildi. Ardından bu modelin ağırlıklarından, eski ve dokulu veri birlikte kullanılarak 10 epoch ince ayar yapıldı (3e-4'ten 2e-5'e kosinüs, `training/dokulu_ince_ayar.py`). Son olarak tüm veriyle (zor örnekli odalar dahil) 12 epoch daha ince ayar yapıldı (2e-4'ten 1e-5'e kosinüs, `training/zor_ince_ayar.py`). Ayrıntılar `training/README.md` dosyasındadır.
- **Hızlandırıcıya derleme:** edgeai-modelmaker'ın derleme adımı (AM67A, 8 bit nicemleme). Referans ortamdaki C7x yazılımı 11_00_00_00 sürümünde olduğu için model TIDL araçlarının aynı sürümüyle (11_00_00_00) derlenmiştir; daha yeni araçlarla derlenen çıktılar kartta `TIDL subgraph ... Node kernel init failed` hatasıyla yüklenmiyor. Komutlar `training/README.md` dosyasındadır.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Ağın tamamı (271/271 düğüm, tek TIDL alt grafiği) C7x DSP + MMA üzerinde çalışır. YOLOX kutu çözme ve NMS de TIDL'in nesne tespiti katmanıyla (`model.prototxt`, meta_arch_type 6) hızlandırıcıda yapılır. CPU'da yalnızca görüntü ön işleme (en-boy oranı korunarak 416'ya küçültme, gri dolgu, BGR/NCHW) ve sonucun ekrana çizilmesi kalır.
- **Hazır model kullanıldıysa:** YOLOX-nano-lite mimarisi ve ImageNet/COCO ön-eğitimli ağırlıkları TI edgeai-modelzoo'dan (BSD-3-Clause) alınmış, kendi verimizle eğitilmiştir.

## Sonuçlar

Test seti: eğitimde kullanılmayan 50 odadan 450 görüntü. Ölçüm, T3 Gemstone O1 uzaktan erişim kartında (o1-02, T3 Gemstone OS + t3-gem-o1-edgeai 11.0) `sudo python3 olcum/calistir.py --takim kurtbey` ile, model 8 bit nicemlenmiş ve TIDL için derlenmiş haliyle C7x DSP + MMA üzerinde çalışırken yapılmıştır (17 Aralık 2026).

| | Değer |
|---|---|
| mAP@0.5 (kart, TIDL 8 bit) | **0,942** |
| Model çıkarımı (C7x+MMA) gecikme ortalama / p95 | **9,92 / 10,24 ms** |
| Model çıkarımı FPS | **100,8** |
| Uçtan uca demo akışı (okuma + ön işleme + çıkarım + çizim + JPEG), kartta | 12,0 kare/sn |
| Karşılaştırma: aynı ağ yapısı kart CPU'sunda (kayan nokta, 24. epoch ara modeli) | 332 / 340 ms (3,0 FPS) |

Sınıf bazında AP@0.5 (kart, TIDL 8 bit): vana açık 0,960 · vana kapalı 0,970 · ışık açık 0,917 · ışık kapalı 0,919 · perde açık 0,969 · perde kapalı 0,921. Eşik 0,35'te kesinlik 0,935, duyarlılık 0,948.

Hızlandırıcı, aynı ağı CPU'ya göre yaklaşık 33 kat hızlı çalıştırıyor ve doğruluk 8 bit nicemlemeye rağmen korunuyor. Uçtan uca akışta darboğaz artık model değil, CPU'daki görüntü çözme, çizim ve JPEG kodlamadır. Kodda hızlandırıcı başlatılamazsa CPU'ya düşülür ve `tahminler.json` dosyasındaki `cihaz` alanı hangisinin kullanıldığını gösterir.


### Genelleme: daha gerçekçi bir evde

Test seti eğitim odalarıyla aynı üreteçten geldiği için, modeli hiç görmediği türde bir evde de denedik. `training/sim/vitrin_evi.py` dokulu bir salon + mutfaktır: parke, çizgili duvar kâğıdı, fayans, kitaplık, koltuk, halı, yemek masası; altı sınıfın hepsi aynı odadadır. İlk model bu evde çizgili duvar kâğıdını ve mutfak fayansını "perde kapalı", saksı bitkisini "ışık kapalı" sandı. Bu hatalar üzerine dokulu odalarla ikinci, ardından bitkili ve zor örnekli odalarla üçüncü veri turu üretilip model iki kez ince ayarlandı. Vitrin evi hiçbir turda eğitimde kullanılmadı; yalnızca ölçüm içindir. Ölçümler TIDL 8 bit emülasyonuyla (PC) yapılmıştır (son modelin resmî test sonucu kartta da aynıdır: 0,942); mAP@0.5:

| Küme | İlk model | 2. tur | Son model (3. tur) |
|---|---|---|---|
| Resmî test seti (450 görüntü, 50 düz renkli oda) | 0,939 | 0,939 | **0,942** |
| Dokulu test odaları (270 görüntü, 30 oda, tohum 40000–40029) | 0,678 | 0,845 | **0,858** |
| Bitkili test odaları (135 görüntü, 15 oda, tohum 41000–41014) | – | 0,814 | **0,877** |
| Zor örnekli test odaları (135 görüntü, 15 oda, tohum 42000–42014) | – | 0,855 | **0,870** |
| Vitrin evi, PX4 uçuşu (182 kare, eğitimde yok) | 0,790 | 0,956 | **0,970** |
| Eski demo uçuşları (537 kare, 4 oda) | 0,979 | 0,982 | **0,985** |

Yeni bir model yalnızca bütün kümelerde öncekinden kötü değilse kabul edildi. Örneğin yalnız bitkili odalarla 4 epoch yapılan bir ara deneme, bitkili odalarda iyileşip vitrin evinde düştüğü için (0,956 → 0,942) kullanılmadı. Zor örnekli odalarda kesinlik (eşik 0,35) 0,75'ten 0,90'a çıktı; yani fayans, bitki ve yastıklarda yanlış alarm belirgin şekilde azaldı.

İlk modelden son modele vitrin evinde "perde kapalı" AP'si 0,22'den 1,00'a, kesinlik (eşik 0,35) 0,41'den 0,93'e çıktı. Düz renkli odalardaki başarı korunurken gerçekçi ortamlara genelleme belirgin şekilde arttı.

## Demo videosu

YouTube bağlantısı: https://youtu.be/s8Zy0uC-Qog

61,5 saniyelik video; başta 5 saniyelik tanıtım, sonda 5 saniyelik sonuç ekranı vardır. Aradaki 51,5 saniyelik uçuş bölümü, modelin eğitimde hiç görmediği vitrin evinde (`training/sim/vitrin_evi.py`) PX4 ile otonom uçan drone'un kamera karelerinden, uzaktan erişim kartında `canli_demo.py --kaydet` ile kaydedilmiştir. Kesintisiz ve gerçek hızındadır (12 kare/sn, kartta ölçülen uçtan uca akış hızı); hızlandırma, kare atlama ya da kurgu yoktur. Drone salonu ve mutfağı dolaşırken her karede vana, lamba ve perdenin durumu C7x+MMA üzerinde yaklaşık 10 ms'de algılanır. Sol üstteki "Ev raporu" paneli, uçuş boyunca görülen durumları özetler (örneğin "! Acik vana var"). Ekrandaki kutular, titremeyi azaltmak için son 5 karenin en az 3'ünde görülen nesnelerden oluşur; bu süzgeç yalnızca gösterim içindir, resmî ölçüm modelin ham çıktısıyla yapılır (`--ham` ile süzgeç kapatılabilir). Videoyu kareden üretmek için: `python3 sim/px4/video_yap.py <kare_klasoru> demo.mp4`.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Ev asistanı drone fikri ekibimizin uzun vadeli projesidir; bu yarışma süresinde simülasyon ortamı, veri üretimi, model eğitimi, TIDL'e derleme ve kart üzerindeki uygulama sıfırdan geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): simülasyon ve veri üretim betiklerinin, değerlendirme ve demo kodunun yazılmasında ve bu README'nin hazırlanmasında yardımcı olarak kullanıldı.

## Takım ve lisans

- **Takım:** KurtBey Robotik
- **Takım Kaptanı:** alitahakurt
- **Üyeler:** alitahakurt
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** TI edgeai-tensorlab / edgeai-modelmaker ve YOLOX-nano-lite (BSD-3-Clause), Gazebo Harmonic (Apache-2.0), onnxruntime (MIT), NumPy (BSD-3-Clause), Pillow (MIT-CMU), PyYAML (MIT). Veri seti tamamen kendi ürettiğimiz simülasyon verisidir.
