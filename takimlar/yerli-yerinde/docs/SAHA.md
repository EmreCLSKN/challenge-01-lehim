# Yerli Yerinde Gerçek Kamera Saha Doğrulama Protokolü

Bu belge, **gerçek kâğıt altlık, gerçek kamera ve gerçek küçük parçalarla** bağımsız saha doğrulaması yapmak için adım adım protokolü tanımlar. Amaç, modelin test verisine ezberlemediğini ve gerçek ışık/gölge koşullarında kararlı çalıştığını sahada teyit etmektir. Kamera olmadan ilk 60 saniyede sentetik prova denemek için ana [README](../README.md) içindeki hızlı deneme adımlarını kullanabilirsiniz.

## 1. Fiziksel Hazırlık

1. **Altlık çıktısı** · `docs/altlik.pdf` dosyasını **A4 yatay**, **%100 ölçek** (sayfaya sığdır kapalı) ve **mat beyaz kâğıt** üzerine yazdırın. Parlak kâğıt ışık yansıması yaparak ArUco köşelerini bozabilir.
2. **Parça seti** · Eğitim veya test verisinde bulunmayan 8–12 adet küçük gerçek parça hazırlayın (örneğin farklı boyda vida, somun, pul, direnç, LED, kapasitör, buton, plastik parça veya ataç). Her göz (55 mm) içine tek parça sığmalı ve gözün beyaz kenar çizgilerini kapatmamalıdır.
3. **Kamera ve ışık**
   - Kamerayı altlığın yaklaşık 35–55 cm üstüne, kâğıda olabildiğince dik ve sabit (tripot veya masa standı) yerleştirin.
   - Dört köşedeki siyah ArUco işaretlerinin tamamı (`4/4`) kadrajda görünür ve düz olmalıdır.
   - Üstten eşit oda ışığı kullanın. Tek yönden sert gölge veya doğrudan lamba parlamasından kaçının.

## 2. İstasyonu Başlatma

`takimlar/yerli-yerinde` klasöründe yerel bilgisayarda veya O1 üzerinde sunucuyu başlatın (ayrıntılar için [docs/CANLI.md](CANLI.md) ve [docs/O1.md](O1.md)).

```bash
python3 src/app.py --host 127.0.0.1 --port 8080 --backend auto
```

Tarayıcıda `http://127.0.0.1:8080` adresini açın.

- Bilgisayar kamerası (veya SSH tüneliyle O1) için **Tarayıcı Kamerası** sekmesine geçip **Tarayıcı Kamerasını Başlat** düğmesine basın.
- O1 kartına doğrudan bağlı USB kamera için **Kart USB Kamerası** sekmesine geçip **Kart Kamerasını Başlat** düğmesine basın.

Kamera hiçbir zaman otomatik açılmaz ve kareler diske yazılmaz.

## 3. Adım Adım Bağımsız Saha Testleri

### Adım A — Hizalama Kararlılığı

- Boş altlığı kamera altına yerleştirin.
- Üst sahne rozetinin `Hizalı · Referans Bekleniyor` durumuna geçtiğini ve `align_ms` değerinin kararlı kaldığını gözleyin.

### Adım B — Tek Örnekten Referans Alma

- 9 veya 10 göze birbirinden farklı gerçek parçalar koyun, 2 veya 3 gözü boş bırakın.
- Ellerinizi tamamen çekip görüntünün sabitlenmesini bekleyin, ardından **Referans Al** düğmesine basın.
- Referans alma adımı, hareketli veya tekil bir kareyi kaydetmemek için **2 ardışık kararlı kare** bekler. Koşul sağlandığında sistem önce **Referans Kaydedildi** durumunu gösterir ve kendi referansını kendisine kıyaslayarak anında `KİT TAMAM` üretmez.
- Referans kaydedildikten sonra gelen **2 taze kararlı kare** ile ekranda **KİT TAMAM (`12/12 Doğru`)** ve aktif referans önizlemesinin göründüğünü doğrulayın.

### Adım C — 7 Temel Saha Senaryosu (En Az 3 Tekrar Önerilir)

Her adımda elinizi tamamen çektikten ve karar kesinleştikten sonraki çıktıyı kaydedin.

1. **Doğru (hafif oynatma kararlılığı)** · 2–3 parçayı kendi gözü içinde 2–5 mm oynatın veya hafifçe döndürün. Beklenen sonuç yanlış alarm olmadan `KİT TAMAM` (`12/12 Doğru`) olmasıdır.
2. **Eksik parça** · Dolu bir gözdeki parçayı çıkarın. Beklenen sonuç ilgili gözün kırmızı `Eksik` görünmesi ve `<göz> gözüne eksik parçayı ekleyin.` önerisinin verilmesidir.
3. **Fazla parça** · Boş bırakılmış bir göze yeni bir parça koyun. Beklenen sonuç ilgili gözün kehribar `Fazla` görünmesi ve `<göz> gözündeki fazla parçayı çıkarın.` önerisinin verilmesidir.
4. **Yanlış parça** · Dolu bir gözdeki parçayı sette olmayan farklı bir parçayla değiştirin. Beklenen sonuç ilgili gözün mor `Yanlış` görünmesi ve `<göz> parçasını referansla karşılaştırın.` önerisinin verilmesidir.
5. **Yer değişimi (`swap`)** · İki dolu gözdeki parçanın yerini değiştirin. Beklenen sonuç iki gözde `Yanlış` işareti ve `<A> ile <B> parçalarının yerini değiştirin.` önerisidir.
6. **Taşıma (`move`)** · Dolu bir gözdeki parçayı boş bir göze taşıyın. Beklenen sonuç eski gözde `Eksik`, yeni gözde `Fazla` ve `<yeni> parçasını <eski> gözüne taşıyın.` önerisidir.
7. **Karışık (çoklu hata)** · Aynı anda 1 eksik ve 1 fazla (veya 1 yanlış) uygulayın. Beklenen sonuç tüm hatalı gözlerin ayrı ayrı doğru konumuyla ve düzeltme önerisiyle raporlanmasıdır.

### Adım D — Hareket, İşaret Kaybı ve Akış Kesintisi Güvenlik Testi

1. **Hareket testi** · Parça değiştirirken eliniz altlığın üzerindeyken ekrana bakın. Sistemin **HAREKET ALGILANDI** uyarısına geçip **önceki kararı ve düzeltme listesini anında sildiğini**, el çekilip görüntü sabitlenince yeni kararı ürettiğini doğrulayın.
2. **İşaret kaybı testi** · 4 ArUco köşesinden birini elinizle kapatın. Sistemin **İŞARET KAYBI** uyarısına geçip **önceki kararı anında sildiğini**, elinizi çekince otomatik olarak yeniden hizalanıp karar ürettiğini doğrulayın.
3. **Akış kesintisi testi** · Kamera akışı donduğunda veya bağlantı koptuğunda sistemin eski kararı ekranda bırakmadığını ve **Akış Durdu** uyarısına geçtiğini doğrulayın.

### Adım E — Sıfırdan Yeni Kit Genelleme Testi

- Altlığı tamamen boşaltıp daha önce hiç kullanılmamış 6–8 yeni günlük nesne yerleştirin.
- Yalnızca **Referans Al** düğmesine basın (yeniden eğitim yok).
- 1 eksik ve 1 yer değişimi deneyerek sistemin yeni nesnelere tek örnekte uyum sağladığını doğrulayın.

## 4. Saha Gözlem Kayıt Çizelgesi

Gerçek saha testi yürütüldüğünde ölçüm ve gözlemleri aşağıdaki tabloya kaydedin. Bu şablon gerçek saha kaydı girilene kadar boş bırakılmıştır.

| Tarih | Donanım / Motor (`OpenCV CPU` / `TIDL EP`) | Işık Koşulu | Senaryo (1–7 / Hareket / İşaret / Akış) | Beklenen | Gözlenen Karar | `align_ms` / `infer_ms` | Not |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

## 5. Saha Çiftlerini Yerel Özel Klasöre Kaydetme (`training/saha.py`)

Gerçek saha çekimlerini `src/evaluate.py` ile aynı biçimde yerel özel bir klasörde biriktirmek için `takimlar/yerli-yerinde` klasöründe `training/saha.py` aracını kullanabilirsiniz.

```bash
python3 training/saha.py --ref dogru.jpg --now deneme.jpg --labels A2=missing B1=wrong C2=extra --id ilk01 --out saha-ozel
```

- Yalnızca hatalı gözleri `--labels` ile verin (`ok`, `missing`, `extra`, `wrong`). Belirtilmeyen diğer tüm gözler otomatik `ok` kaydedilir.
- Araç her iki fotoğrafı `core.align` ile düzeltir, yalnızca hizalanmış 12 gözlü altlık alanını yan yana JPEG (`goruntuler/<id>.jpg`), etiket metni (`etiketler/<id>.txt`) ve `siniflar.txt` olarak kaydeder.
- Oluşan özel klasörü yerel olarak ölçmek için aşağıdaki komutu çalıştırın.

```bash
python3 src/evaluate.py --test-seti saha-ozel --sonuc saha-ozel/olcum/sonuc.json
```

- **Gizlilik ve güvenlik** · Yalnızca izinli, kişisel veri veya yüz içermeyen kareler kullanın. `test-seti/` dahil korunan proje klasörlerine yazma ve mevcut `--id` üzerine yazma engellenmiştir. Özel `saha-ozel` klasörünü repoya veya dışarıya yayımlamayın.
