# test-seti/

İnsan ve araç tespiti için takımın kendi iki videosundan 150 kare: 100 insan karesi, 50 araç karesi.

| Yol | İçerik |
|---|---|
| `goruntuler/kare_001.jpg` - `kare_100.jpg` | 464×832 kareler, videodaki sırayla |
| `goruntuler/arac_001.jpg` - `arac_050.jpg` | 1280×720 araç kareleri, videodaki sırayla |
| `etiketler/<görüntü adı>.txt` | YOLO etiketi: sınıf, merkez x, merkez y, genişlik, yükseklik (0-1) |
| `siniflar.txt` | `insan` (0), `arac` (1) |

## İnsan kareleri

- **İçerik:** 23 saniyelik, sabit kamerayla çekilmiş tek bir video; kapalı bir salonda topla oynayan üç yetişkin, 283 insan kutusu. Kareler videodan eşit aralıkla alındı; modele ya da sonuca bakılarak seçilmedi.
- **Etiketler:** Kutuları SAM3'ten bağımsız iki model önerdi (YOLO11l kişiyi buldu, SAM2.1 sınırını çizdi). 100 karenin hepsi gözle denetlendi; 16 kutu elle düzeltildi, modellerin atladığı 2 kişi elle eklendi. Kadraj kenarında yalnız ayağı ya da saçı görünen kişi de etiketlidir. Düzeltmeler [training/test_seti_hazirla.py](../training/test_seti_hazirla.py) içindedir.
- **Sınırları:** Kareler aynı odadan ve aynı üç kişidendir, birbirine benzer; sonuç başka sahnelere genellenemez. Farklı sahneler için README'deki ek COCO ölçümüne bakın.
- **Kişisel veri:** Görünenlerin hepsi 18 yaşından büyüktür. Yüzler bulanıklaştırıldı; özgün video paylaşılmıyor.
- **Bağımsızlık:** Kareler küçültmede, katman seçiminde ve kalibrasyonda kullanılmadı.

## Araç kareleri

- **İçerik:** 23 saniyelik drone videosundan eşit aralıklı 50 kare, 50 araç kutusu: toprak yolda giden tek bir beyaz araba.
- **Kırpma:** 4K karelerin hepsinden aynı 1280×720'lik alan alındı. Arkadaki iç içe park etmiş kamyonlar güvenilir biçimde tek tek etiketlenemediği için alanın dışındadır; bu, kareleri kolaylaştırır.
- **Etiketler:** Kutuyu YOLO11l önerdi, 50 karenin hepsi gözle denetlendi. Hazırlama betiği: [training/arac_kareleri_hazirla.py](../training/arac_kareleri_hazirla.py).
- **Kişisel veri:** Plaka kapatıldı.
- **Bağımsızlık:** Video kalibrasyonda ve katman seçiminde kullanılmadı. Başka kareleri, geliştirme sırasında ara sonuçları ölçmek için kullanıldı.
