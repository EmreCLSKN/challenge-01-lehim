# Ev Asistanı Drone: Teknik Tasarım Notu (taslak)

Bu not, simülasyonda geliştirdiğimiz görme modülünün üzerinde çalışacağı **fiziksel drone** için ilk tasarım kararlarını toplar. Sayılar ön tahmindir; parça seçildikçe ölçülerek güncellenecektir.

## 1. Görev ve gereksinimler

| Gereksinim | Hedef | Neden |
|---|---|---|
| Ortam | Ev içi, GPS yok, kapı genişliği ~80 cm | Odalar arası geçiş |
| Boyut | Pervane uçtan uca ≤ 30 cm, pervane korumalı (duct) | Kapıdan güvenli geçiş, insan/çocuk/evcil hayvan güvenliği |
| Kalkış ağırlığı | ≤ 550 g | Düşük gürültü ve rüzgâr, küçük motorlar |
| Uçuş süresi | ≥ 6 dk görev başına | Tipik görev: istasyondan kalk, 1-3 nesneye bak, dön (≈ 1-2 dk) |
| Hız | ≤ 0,8 m/s (simülasyonda 0,6 m/s) | Ev içinde güvenli |
| Görme | Kart üzerinde ≥ 10 kare/sn algılama | Akıcı kontrol, bkz. ölçüm sonuçları |
| İnternet | Gerekmez | Mahremiyet: görüntü evden çıkmaz |
| Şarj | Otomatik: istasyona hassas iniş + temaslı şarj | Kullanıcı müdahalesi olmadan sürekli hazır bekleme |

## 2. Sistem mimarisi

```
           +----------------------- Drone ------------------------+
 Kamera -->|  T3 Gemstone O1 (AM67A)                              |
 (CSI)     |   - Görme: YOLOX-nano-lite (TIDL, C7x/MMA)           |
           |   - Anlamsal harita / öğretme modu                   |
 Mikrofon->|   - Görev planlayıcı (hangi nesneye, hangi sırayla)  |
           |   - Yerel ağ API'si (telefon uygulaması)             |
           +----------------------+-------------------------------+
                                  | MAVLink / uXRCE-DDS (UART)
           +----------------------v-------------------------------+
           |  Uçuş kontrolcüsü (PX4)                              |
           |   - Durum kestirimi (EKF2): IMU + optik akış + ToF   |
           |     (+ ileride görsel odometri)                      |
           |   - Konum/hız kontrolü, failsafe, iniş               |
           +-------------------+----------------------------------+
                               | DShot
                         4'lü ESC --> 4 motor
```

**İş bölümü:** Uçuşun güvenliği (stabilizasyon, failsafe, iniş) **PX4**'tedir ve O1 çökse bile drone güvenle iner. O1, "nereye gidilecek ve ne görülüyor" kısmını yönetir. Simülasyonda da aynı yapı kullanılır: `sim/px4/ucus.py` dışarıdan PX4'e offboard konum hedefleri verir, PX4 SITL uçurur.

## 3. Ağırlık bütçesi (tahmini)

| Parça | Önerilen tip | Tahmini ağırlık |
|---|---|---|
| Gövde + pervane koruması | 3,5" ducted (cinewhoop tipi) karbon gövde | 110-130 g |
| Motorlar (4×) | 1404-1505 sınıfı, ~3000-3800 KV (4S) | 4 × 18-22 g |
| ESC | 4'ü 1 arada, 20-35 A | 10-15 g |
| Uçuş kontrolcüsü | PX4 destekli, küçük boyutlu (ör. 20×20 / 30×30 montaj) | 8-12 g |
| T3 Gemstone O1 + soğutucu | — | **ölçülecek** (tahmin 60-90 g) |
| Kamera | CSI, geniş açılı (HFOV ≈ 70°, simülasyondaki ile aynı) | 5-10 g |
| Optik akış + ToF mesafe sensörü | PX4 destekli modül | 5-10 g |
| Batarya | 4S 1300-1550 mAh LiPo | 150-190 g |
| Güç dağıtımı, 5 V BEC (≥ 3 A), kablolar | — | 25-35 g |
| **Toplam** | | **≈ 460-570 g** |

**İtki kontrolü:** Ev içinde kontrollü uçuş için itki/ağırlık ≥ 2 hedeflenir. Bu sınıfta motor başına 4S'te ~400 g itki beklenir, toplam ~1,6 kg, yani yeterli pay var.

**Uçuş süresi tahmini:** Bu sınıftaki ducted drone'lar havada asılı kalırken ~120-150 W çeker. 4S 1500 mAh (~22 Wh) bataryanın %80'i kullanılırsa **≈ 7-8 dakika** uçar. Kartın tüketimi (birkaç watt) buna küçük bir ek yük getirir. Görev 1-2 dakika sürdüğü için yeterli.

> **Simülasyon notu:** Simülasyonda PX4'ün hazır **x500** modeli kullanılıyor (~50 cm, ~2 kg). Bu, ev için gerçek hedef boyuttan büyüktür. x500, PX4 SITL'de güvenilir çalışan referans gövde olduğu için seçildi. Kamera yerleşimi (öne bakan, 15° aşağı eğik, HFOV 69°) ve uçuş hızı gerçek tasarıma göre ayarlandı. Sonraki adım: 3,5" ducted gövdenin kütle/eylemsizlik/itki değerleriyle özel bir Gazebo modeli.

## 4. Ev içinde konum belirleme (GPS yok)

1. **Optik akış + ToF** (ilk aşama): PX4'ün doğrudan desteklediği, düşük işlem yükü olan yöntem. Zemine bakan sensör, yatay hızı ve yere yüksekliği verir.
2. **Görsel-ataletsel odometri (VIO)** (ikinci aşama): Takımımızın önceki çalışmasında simülasyonda GPS'siz VIO ile PX4 offboard uçuşu denendi (ROS 2 + PX4). Bu çalışma O1'e taşınabilir.
3. **Şarj istasyonu işareti**: İstasyonun üzerindeki AprilTag/ArUco işaretiyle hassas iniş yapılır (PX4 precision landing). Ayrıca her kalkışta konum sıfırlanır, yani biriken kayma (drift) her görevde temizlenir.
4. **Anlamsal harita** (öğretme modu): Kullanıcı "burası doğalgaz vanası" dediğinde drone o andaki konumunu ve algılanan nesneyi kaydeder. Sonraki görevlerde bu nesneye doğrudan gider, varınca görme modülüyle nesneyi tekrar bularak konumunu düzeltir.

## 5. Şarj istasyonu

- 40×40 cm platform, ortasında iniş işareti (simülasyondaki istasyonun gerçek karşılığı).
- İniş ayaklarının altında yaylı temas pimleri (pogo pin), istasyonda bakır pedler. Huni şeklinde kılavuzlar ±3-5 cm hatayı tolere eder. Simülasyondaki ilk testte iniş hatası **5 cm** ölçüldü.
- Şarj: istasyonda LiPo dengeleme şarj devresi. Drone indiğinde PX4 motorları kilitler, O1 ise düşük güç modunda sesli komut/ağ isteği bekler.

## 6. Güvenlik

- Pervane korumaları (ducted gövde) ve düşük hız sınırı (≤ 0,8 m/s).
- PX4 geofence: oda sınırları içinde kalma. Düşük batarya, O1 bağlantı kaybı veya sensör hatası durumunda yerinde iniş ya da istasyona dönüş.
- İnsan/evcil hayvan algılandığında mesafe koruma (görme modülüne sınıf eklenmesi, sonraki aşama).
- Mahremiyet: kameralar yalnızca görev sırasında açık. Görüntüler kaydedilmez ve dışarı gönderilmez, telefona yalnızca sonuç ("vana kapalı") ve istenirse tek bir kare gider.

## 7. Aşamalar

| Aşama | İçerik | Durum |
|---|---|---|
| 1 | Görme modülü: 6 sınıf durum algılama, O1 TIDL üzerinde (bu yarışma) | Devam ediyor |
| 2 | Simülasyonda otonom görev: istasyondan kalk, nesnelere bak, dön, in (PX4 SITL) | İlk uçuş başarılı |
| 3 | Fiziksel gövde: parça seçimi, montaj, optik akışla ev içi uçuş | Planlandı |
| 4 | Öğretme modu + anlamsal harita, Türkçe sesli komut (çevrimdışı) | Planlandı |
| 5 | Hafif manipülatör kol (anahtar basma, hafif nesne taşıma) | Uzun vade |
