# training/

Model bilgisayarda eğitilir ve hızlandırıcı için derlenir; kartta yalnızca derlenmiş model çalışır. Eğitim verisi bu klasöre konmaz (niteliği ana README'nin "Model" başlığında yazılır).

## Hat

1. **Veri:** Taşıt etiketli görüntüler, YOLO biçiminde. Test seti eğitimden ÖNCE ayrılır (aşağıdaki kurallar).
2. **Eğitim:** Beyaz Studio, eğitim sayfasında **HEDEF CİHAZ = T3 Gemstone**. Bu seçim modeli karta uygun tutar: kutu görevi, nesil 1, P3-P5 ölçekleri, 640 giriş, varsayılan boy s.
3. **Hızlandırıcıya derleme:** eğitim bitince Studio modeli kendiliğinden dışa aktarır ve derler (aşağıda). Aynı iş elle `Modeller -> Cihaza hazırla -> T3 Gemstone` ile de yapılır.
4. **Takım klasörüne alma:** `python training/beyaz_paket_al.py --paket <model>/cihaz_t3gemstone --hedef model`
5. **Kartta doğrulama:** `sudo python3 olcum/calistir.py --takim beat`

## Hızlandırıcıya derleme ayrıntıları

- **Dışa aktarma:** ONNX opset 17, kutu çözümü OLMADAN (ham P3/P4/P5 çıktıları). Böylece ağın tamamı hızlandırıcıda çalışır; DFL kutu çözümü ve NMS kartın CPU'sunda `src/cikarim.py` ile yapılır. Giriş, kameranın en boy oranına göre sabitlenir: 16:9 için 640×384.
- **TIDL uyumu:** ONNX'e şekil çıkarımı uygulanır; uygulanmazsa TIDL "Unknown input dimension" hatası verir. SPPF'teki 5×5 MaxPool TIDL'de desteklenmez; bit bit aynı sonucu veren iki ardışık 3×3 MaxPool ile değiştirilir.
- **Derleme:** WSL Ubuntu 22.04, TI edgeai-tensorlab ortamı, TIDL araçları 11_00_08_00, hedef AM67A, 8 bit niceleme, eğitim verisinden eşit aralıkla seçilmiş 12 kalibrasyon karesi. TI ayarları ModelMaker'ın kullandıklarıyla aynıdır: quantization_scale_type 4, activation/weight clipping, bias calibration, pre-batchnorm fold.
- **Denenip bırakılan:** kafa çıkışlarını 16 bit tutmak, TIDL ile CPU tespit uyumunu %98'den %55'e düşürdü; kullanılmıyor.
- **Uyum denetimi:** derlemeden sonra aynı kalibrasyon karelerinde TIDL benzetimi ile CPU'nun tespitleri karşılaştırılır.

## Sınamalar (12 Aralık 2026)

Akışı denemek için ilk deneme modeli kullanıldı: Beyaz-m, 2 sınıf, 30000 adımın 4000'inde durdurulmuş. Bu modelin doğruluğu ölçülmedi ve teslim edilmeyecek.

- **Derleme:** 289 düğümün 289'u C7x'te, CPU'da düğüm kalmadı, tek alt grafik. 23,7 GMAC; TI benzeticisinin tahmini süresi 60,9 ms (kartta ölçülmedi). Aynı hatta derlenen küçük bir Beyaz-n modeli (640×384) 2,5 GMAC ve 8,7 ms çıktı. Teslim için s boyu eğitilecek.
- **Kutu çözümü doğruluğu:** `src/cikarim.py` (ONNX + numpy, CPU) ile Beyaz'ın kendi doğrulama tahmini (eşik 0,001, sınıf başına NMS) 12 gerçek karede 368 kutunun hepsinde birebir aynı çıktı; en büyük fark 0,000 piksel.
- **Ön ve son işleme süresi:** bu bilgisayarda (i9) ön işleme ~4 ms, kutu çözümü + NMS ~2 ms. Kartın ARM çekirdeklerinde ölçülecek.
- **Değerlendirme betiği:** `src/degerlendir.py` hem CPU'da hem WSL'deki TIDL benzetiminde (`--saglayici tidl`) geçerli `sonuc.json` yazdı.
  - Güveni 0,25'in üstündeki kutular iki yolda da aynı yerde çıktı.
  - Güvenler 8 bit niceleme yüzünden biraz farklı (ör. 0,57 → 0,68).
- **Kamera uygulaması:** `src/kamera.py` video dosyasından kutulu kayıt üretti.

## Test setini ayırma kuralları

Şartname md. 5, demo videosunda test verisinin modele avantaj sağlamadığının gösterilmesini ister. Bunun için:

- **Ayrı uçuş, gün ya da sahne:** test görüntüleri eğitim ve doğrulama verisinden farklı bir uçuştan, günden ya da sahneden alınmalı. Aynı videodan alınmış kareler, aralarında saniyeler olsa bile, aynı tarafta kalmalı: ya hepsi eğitimde ya hepsi testte.
- **Seçim doğrulama verisiyle yapılır:** eğitim sırasında modeli seçmek (adım, eşik) için test seti değil doğrulama verisi kullanılır.
- **Kopya denetimi:** bölmeden sonra çalıştırılır ve sonucu ana README'ye yazılır.

```bash
python training/sizinti_kontrol.py --egitim <egitim_klasoru> <dogrulama_klasoru> --test test-seti/goruntuler
```

`sizinti_kontrol.py`, test görüntülerinin eğitim verisinde kopyası olup olmadığına bakar:
- **Birebir kopya:** SHA256 aynı.
- **Yakın kopya:** 64 bitlik fark özeti, Hamming uzaklığı 6 ve altı.

Çıkış kodu 0 ise kopya yoktur. Pillow ya da OpenCV gerekir.

Betik aynı videodan birkaç saniye arayla alınmış kareleri güvenilir biçimde ayıramaz: ardışık karelerin ancak üçte biri kadarı yakalandı. Bu yüzden yukarıdaki uçuş/gün/sahne kuralının yerine geçmez; yalnızca kopyalama hatalarını yakalar.
