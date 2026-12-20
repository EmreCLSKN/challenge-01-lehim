# src/

Drone tespiti (C7x), takip, yaklaşma süresi ve uyarı. Süreç, seçimler ve kıyaslar: [../docs/GELISTIRME.md](../docs/GELISTIRME.md).

## Çalıştırma (kartta)

Hızlandırıcı root ister (`/dev/mem`). Bütün komutlar bu klasörden:

```bash
# Canlı kamera + tarayıcıya yayın (http://<kart-ip>:8080)
sudo -E bash -c 'source /opt/t3-edgeai-env; python3 ana.py --model ../model/meta8_n \
    --kaynak kamera --esik 0.30 --ayna-kapali --kamera-fps 120 --kenar-esik 200 \
    --gosterme --yayin 8080'

# Canlı kamera + HDMI monitör (masaüstü olmayan Minimal imaj; monitör karta HDMI ile takılı)
sudo -E bash -c 'source /opt/t3-edgeai-env; python3 ana.py --model ../model/meta8_n \
    --kaynak kamera --esik 0.30 --ayna-kapali --kamera-fps 120 --kenar-esik 200 --hdmi'

# Video dosyası, sonucu kaydet
sudo -E bash -c 'source /opt/t3-edgeai-env; python3 ana.py --model ../model/meta8_n \
    --kaynak video.mp4 --esik 0.30 --kenar-esik 200 --gosterme --kaydet cikti.mp4'

# Yalnızca kamera görüntüsü (model yok, root gerekmez): kamerayı yönlendirmek, odak/pozlama ayarı
python3 canli_yayin.py            # http://<kart-ip>:8080 ; ?temiz=1 çizimsiz ; /kare.jpg tam kare

# Hızlandırıcının hızı ve kutu doğrulaması (root)
sudo -E bash -c 'source /opt/t3-edgeai-env; python3 fps_olc.py meta8 ../model/meta8_n'
sudo -E bash -c 'source /opt/t3-edgeai-env; python3 test_meta8_kutu.py ../model/meta8_n'

# Birim testleri (kamera, model, root gerekmez)
python3 test_takip.py && python3 test_takip_kf.py && python3 test_olcum.py && python3 test_kalibrasyon.py
```

Durdurmak için Ctrl+C (pencerede `q`): kamera bırakılır, kayıt kapanır, HDMI ekranı temizlenir ve özet yazılır. Kamera aynı anda tek programa açılır: `ana.py`'den önce `canli_yayin.py`'yi durdurun. Yayınlar şifresizdir; yalnızca güvendiğiniz ağda açın. Pozlama/kazanç program çalışırken de değiştirilebilir: `v4l2-ctl -d /dev/video2 -c gain=6`.

Ekranda: yeşil kutu onaylı drone, gri ince kutu aday, kırmızı alarm. Etiket `#kimlik sınıf skor | durum süre | esige X.Xs | manevra` (ör. `#2 drone 0.74 | yaklasiyor 2.1s | esige 1.1s`). Sol üstte `FPS` gerçek kare hızı (kamera dahil), `model ms` modelin kare başına süresi. Çıkışta terminale özet yazılır.

## Dosyalar

| Dosya | Görevi |
|---|---|
| `degerlendir.py`, `metrik.py` | Jüri betiğinin çağırdığı değerlendirme: mAP@0.5, eşik 0,30'da kesinlik / duyarlılık / F1, FPS, gecikme → `sonuc.json` |
| `tespit_tidl.py` | onnxruntime + TIDL tespitçisi (C7x); model türünü çıkış adlarından anlar |
| `tespit.py` | Ortak `Tespit` yapısı; bilgisayarda Ultralytics `.pt` tespitçisi |
| `ana.py` | Kamera/video → tespit → takip → analiz → ekran / kayıt / yayın |
| `hdmi_ekran.py` | `ana.py --hdmi`: işlenmiş görüntüyü ekran belleğine (`/dev/fb0`) yazar; masaüstü olmadan HDMI monitörde tam ekran gösterir |
| `fps_olc.py` | Hız ölçümü: yalnız model, sıralı uçtan uca (gecikme) ve paralel akış FPS'i |
| `test_meta8_kutu.py` | Aynı görüntüde hızlandırıcının (TIDL, INT8) kutularını CPU'daki float32 sonuçla karşılaştırır |
| `canli_yayin.py` | Tarayıcıya MJPEG yayın: tek başına kamera görüntüsü ya da `ana.py --yayin` için |
| `takipciler.py` | Takılabilir takipçi arayüzü (`--takipci`) |
| `takip_kf.py` | Kalman takipçileri: ByteTrack (+`_f`, `_fo`), OC-SORT, Mahalanobis kapılı Kalman (yalnızca numpy) |
| `takip.py` | Basit takipçi (ilk sürüm) ve ortak iz yapısı |
| `analiz.py` | Yaklaşma süresi (TTC), eşiğe kalan süre, manevra ayrımı, yasak bölge, alarm kararı |
| `kalibrasyon.py`, `kalibrasyon_see3cam_1280x720.npz` | Kalibrasyonla açısal boyut (kamera dönmesine dayanıklı yaklaşma) |
| `yaklasma_videosu.py` | Test görüntüsünden bilinen cevaplı yaklaşma videosu üretir (`<video>.gercek.txt` ile) |
| `senaryo.py`, `olcum.py`, `kiyas_takip.py`, `tespit_kaydet.py` | Takipçi kıyas düzeneği: benzetim senaryoları, metrikler, kıyas tablosu, gerçek tespit kaydı |
| `test_*.py` | Birim testleri: takip 17, Kalman takip 11, ölçüm 8, kalibrasyon 4 |

## Takipçi kıyası

```bash
python3 kiyas_takip.py                                 # bütün takipçiler x 7 senaryo
python3 kiyas_takip.py --senaryo kapanma,kesisme --tekrar 10
# Gerçek model tespitleriyle (kayıt kartta, root):
sudo -E bash -c 'source /opt/t3-edgeai-env; python3 tespit_kaydet.py ../model/meta8_n video.mp4 tespit.npz'
python3 kiyas_takip.py --kayit tespit.npz
```

| `--takipci` | Ne yapar |
|---|---|
| `bytetrack_fo` | **Varsayılan.** Kalman + iki turlu eşleştirme; düşük skorlu tespit yalnızca onaylı izi sürdürür; TTC'ye filtrelenmiş boyut |
| `bytetrack_f` | Aynısı ama düşük skor aday izi de yaşatır |
| `bytetrack` | TTC'ye ham boyut verir |
| `bytetrack_saf` | Özgün ByteTrack (yalnızca IoU) |
| `ocsort` | Kalman + yön tutarlılığı + son gözlemle kurtarma |
| `kalman`, `kalman_f` | Kalman + Mahalanobis kapısı |
| `basit` | İlk sürüm: açgözlü IoU + mesafe, EMA hız |

Düşük skor kullanan takipçide `ana.py` tespitçi eşiğini kendiliğinden 0,10'a indirir; `--esik` güvenilir tespit eşiği olarak kalır.

## Seçenekler (`ana.py`)

| Seçenek | Varsayılan | Anlamı |
|---|---|---|
| `--model` | (zorunlu) | Derlenmiş model klasörü (kart, ör. `../model/meta8_n`) ya da `.pt` (bilgisayar) |
| `--kaynak` | `kamera` | `kamera` (otomatik bulur), `/dev/videoN`, numara ya da video dosyası |
| `--esik` | `0.25` | Güvenilir tespit eşiği; meta8_n için önerilen `0.30` |
| `--takipci` | `bytetrack_fo` | Yukarıdaki tablo |
| `--ttc-esik` | `2.0` | Çarpışma süresi bundan kısaysa alarm (sn) |
| `--kenar-esik` | `0` (kapalı) | Kutu kenarı (√(gen×yük), px) bu değere ulaşana kalan süreyi göster; alan eşiği A için √A |
| `--min-buyume` | `0.15` | Göreli büyüme hızı (1/sn) bundan küçükse süre gösterilmez (benzer hız) |
| `--kalibrasyon` | kamerada açık | `.npz` yolu; `yok` = kapalı; videoda varsayılan kapalı |
| `--alarm-bandi` | kapalı | Alarmda ekranın altına büyük ALARM bandı çiz |
| `--bolge` | yok | Yasak bölge, oranla `x1,y1,x2,y2` |
| `--alarm-siniflari` | `drone` | Alarm üretecek sınıflar |
| `--pencere`, `--gereken` | `10`, `6` | Onay: son `pencere` karenin `gereken` tanesinde görülme |
| `--kaydet` | yok | İşlenmiş görüntüyü `.mp4` olarak kaydet |
| `--yayin` | `0` (kapalı) | İşlenmiş görüntüyü bu porttan tarayıcıya yayınla |
| `--gosterme` | kapalı | Pencere açma (ekransız kart için) |
| `--hdmi`, `--hdmi-aygit` | kapalı, `/dev/fb0` | Görüntüyü HDMI monitöre doğrudan yaz (pencere açılmaz); çıkışta ekran temizlenir |
| `--ayna-kapali` | kapalı | Aynalamayı kapat (önerilir; ~5 FPS kazandırır) |
| `--cozunurluk`, `--bicim`, `--kamera-fps` | `1280x720`, `UYVY`, `60` | Kamera kipi (UYVY'nin yüksek kare hızı USB 3.0 ister) |
| `--pozlama`, `--otomatik-pozlama`, `--kazanc` | `312`, kapalı, yok | Kamera pozlaması; otomatik pozlama FPS'i düşürür |
| `--imgsz` | `640` | Bilgisayardaki `.pt` model girişi (TIDL modeli kendi boyutunu kullanır: 416) |
| `--max-kare` | `0` | Bu kadar kareden sonra dur |
| `--tek-is-parcacigi` | kapalı | Boru hattını kapat (karşılaştırma için) |
| `--cpu` | kapalı | TIDL yerine CPU (karşılaştırma için) |

## Bilinen sınırlar

Bkz. [../docs/GELISTIRME.md#11-sınırlar](../docs/GELISTIRME.md#11-sınırlar).
