# Yerli Yerinde Canlı Kontrol İstasyonu Kılavuzu

Yerli Yerinde kontrol istasyonu, 3 satır (`A`, `B`, `C`) ve 4 sütundan (`1..4`) oluşan 12 gözlü montaj altlığını tek bir doğru referanstan gerçek zamanlı denetler. Sunucu Python standart kütüphanesi (`http.server`) ile yalnızca `127.0.0.1` üzerinde çalışır; dış web kütüphanesi veya internet bağlantısı gerektirmez.

## 1. A4 Hizalama Altlığını Hazırlama

1. `docs/altlik.pdf` dosyasını (veya arayüzün sağ üstündeki **Altlık PDF** bağlantısını) açın.
2. **A4 yatay**, **%100 ölçek** (sığdırma/küçültme kapalı) ve **mat beyaz kâğıt** üzerine yazdırın.
3. Köşelerdeki dört ArUco işaretinin tamamı kamera kadrajında açık ve düz kalmalıdır.
4. Her göze tek bir küçük parça yerleştirin; göz kenarlarındaki beyaz çerçevelerin kapanmamasına dikkat edin.

## 2. İstasyonu Başlatma

Proje dizininden (`takimlar/yerli-yerinde`) çalıştırın:

```bash
python3 src/app.py
```

İsteğe bağlı parametreler:

```bash
python3 src/app.py --host 127.0.0.1 --port 8080 --backend auto --camera 0
```

- `--host`: Varsayılan `127.0.0.1` (yalnızca yerel dinleme).
- `--port`: Varsayılan `8080`.
- `--backend`: `auto` (varsayılan, hem TIDL derlemesi hem de sağlayıcısı varsa `TIDL EP`, yoksa `OpenCV CPU`), `tidl` veya `opencv`.
- `--camera`: Kart USB kamerası için varsayılan aygıt numarası (`0`).

Başlatma sonrasında tarayıcıda `http://127.0.0.1:8080` adresini açın.

## 3. Üç Çalışma Modu

### Mod 1: Etkileşimli Sentetik Prova (Açılış Modu)
- İstasyon açıldığında kamera izni istemeden doğrudan etkileşimli prova modunda başlar.
- Üstteki senaryo düğmeleriyle **Doğru**, **Eksik**, **Fazla**, **Yer Değişimi**, **Yanlış** ve **Karışık** durumlarını anında gerçek motorla çalıştırabilirsiniz.
- **Hücre Özelleştirme** araçlarıyla (`Doğru Yap`, `Eksik Yap`, `Yanlış Parça`, `Fazla Ekle`, `Yer Değiştir`) herhangi bir göze tıklayarak canlı olarak dizilişi değiştirebilir, motorun anlık tepkisini, mesafelerini ve düzeltme önerilerini izleyebilirsiniz.

### Mod 2: Tarayıcı Kamerası (Yerel veya Uzaktan O1 — SSH Tüneli)
Kamera yalnızca **Tarayıcı Kamerasını Başlat** düğmesine bastığınızda açılır. Tarayıcı, `getUserMedia` ile aldığı kareyi bellek içinde JPEG'e çevirir ve yalnızca yerel `127.0.0.1` sunucusuna gönderir; hiçbir kare diske yazılmaz.

**T3 Gemstone O1 üzerinde uzaktan kullanım (tüm çıkarım O1 kartında):**

1. O1 kartında sunucuyu başlatın:
   ```bash
   python3 src/app.py --host 127.0.0.1 --port 8080 --backend auto
   ```
2. Kendi bilgisayarınızda O1'e SSH port yönlendirmesi (tünel) açın:
   ```bash
   ssh -L 8080:127.0.0.1:8080 <kullanici>@<o1-ip>
   ```
3. Kendi bilgisayarınızın tarayıcısında `http://127.0.0.1:8080` adresini açın.
   - Modern tarayıcılar `127.0.0.1` adresini güvenli bağlam (secure context) saydığı için ek HTTPS sertifikası gerekmeden `getUserMedia` çalışır.
   - JPEG kareler şifreli SSH tüneli üzerinden doğrudan O1'e iletilir; perspektif hizalama (`align`), özellik çıkarımı (`Engine.encode`) ve karar (`compare`) tamamen O1 kartı üzerinde yürütülür.

### Mod 3: Doğrudan Kart USB Kamerası
- O1 kartına doğrudan USB kamera bağlıysa **Kart USB Kamerası** sekmesine geçin.
- Aygıt numarasını (`Kamera 0`, `1`, …) seçip **Kart Kamerasını Başlat** düğmesine basın (`cv2.VideoCapture`).
- Kareler yalnızca bellekte işlenir, diske yazılmaz. Sekme değiştirildiğinde veya durdurulduğunda kamera aygıtı hemen serbest bırakılır.

## 4. Referans Alma ve Karar Güvenliği

1. Doğru dizilmiş kiti altlığa yerleştirin ve dört köşe işaretinin algılandığını doğrulayın.
2. **Referans Al** düğmesine basın; sistem art arda iki kararlı kare doğrulandığında hizalanmış görüntüyü bellekte referans olarak kodlar. Canlı kamera modlarında referans kendi karesiyle karşılaştırılıp anında **KİT TAMAM** gösterilmez; yeni gelen kararlı kareler doğrulandığında karar verilir. Her tarayıcı sekmesi bellek içi bir `client_id` ile çalışır; aynı sunucuda yeni açılan bir sekme önceki oturumun referansını sessizce devralmaz ve açıkça yeni **Referans Al** bekler (aynı sekme içindeki geçici işaret kaybı veya `>2 sn` akış kesintisinde geçerli referans korunur). Bu ayrım yalnızca yanlışlıkla eski referans kullanımını önleyen arayüz oturum temizliğidir, erişim kontrolü sınırı değildir.
3. **Hareket, İşaret Kaybı, Akış Durması ve Titreşimde Karar Temizleme:**
   - Eliniz altlığın üzerine girdiğinde, tek bir gözde parça oynadığında veya ani ışık değişimi yaşandığında sistem hareketi algılar ve **önceki kararı anında siler** (`Hareket Algılandı`). Görüntü art arda iki kare sabitlenince yeni karar üretilir.
   - Dört ArUco işaretinden herhangi biri kapandığında veya altlık kadrajdan çıktığında **önceki karar anında silinir** (`İşaret Kaybı`).
   - Tarayıcı veya USB kameradan yeni kare gelmediğinde, aynı görüntü donduğunda ya da akış durakladığında **önceki karar hızla temizlenir** (`Akış Durdu`); ekranda eski onay veya düzeltme adımı bırakılmaz.
   - Sınır durumlarda tek karelik sınıf ya da takas önerisi titremesi yaşandığında sistem anında onay vermez; karar ve düzeltme adımları kısa aralıkta art arda iki kararlı karede aynı kaldığında onaylanır.
4. **Seçili Göz Yakın Karşılaştırma ve Öneri Takibi**
   - Sağ paneldeki **Seçili Göz — Yakın Karşılaştırma** kartı, seçilen gözün **Referans** ve **Güncel** karelerinden alınan gerçek kırpımlarını aynı ölçekte yan yana gösterir. Kırpımlara tıklayarak veya klavyeyle (`Enter` / `Boşluk` ya da **Büyüt** düğmesi) iki gerçek kırpımı daha büyük pencerede inceleyip `Esc` ile kapatabilirsiniz.
   - **Düzeltme Önerileri** listesindeki herhangi bir adıma tıklandığında (veya **İlk Hata** düğmesi kullanıldığında) ilgili göz veya takas çifti 12 gözlü ızgarada vurgulanır ve yakın karşılaştırmada açılır. Izgara gözleri ok tuşlarıyla da gezilebilir.
   - Dar telefon ekranlarında ızgara üzerindeki `d=` mesafe etiketi gizlenir, ayrıntılı durum ve mesafe yalnızca seçili göz kartında gösterilir ve anlık karar kontrol araçlarının üzerinde yer alır.
   - Kamera kapandığında, işaret kaybolduğunda veya akış durduğunda (`Akış Durdu`) güncel kırpım alanı da temizlenir, eski görüntü güncel karar gibi gösterilmez.

## 5. Sorun Giderme

- **Tarayıcı kamerası açılmıyor:** Adres çubuğunda `http://127.0.0.1:8080` kullandığınızdan ve tarayıcı kamera iznini onayladığınızdan emin olun.
- **İşaret kaybı uyarısı sürüyor:** Kâğıdın düz olduğundan, üstten eşit ışık aldığından ve dört köşedeki siyah karelerin parlama/gölge altında kalmadığından emin olun.
- **Kart USB kamerası açılamıyor:** Kameranın `/dev/video*` olarak tanındığını ve başka bir süreç tarafından kullanılmadığını kontrol edin; gerekiyorsa aygıt numarasını `1` veya `2` olarak deneyin.
- **SSH tüneli port çakışması:** Yerel makinede `8080` doluysa `ssh -L 8081:127.0.0.1:8080 <kullanici>@<o1-ip>` kullanıp tarayıcıda `http://127.0.0.1:8081` açabilirsiniz.
