# test-seti/

İnsan tespiti için takımın kendi çektiği videodan 100 kare.

| Yol | İçerik |
|---|---|
| `goruntuler/kare_001.jpg` - `kare_100.jpg` | 464×832 kareler, videodaki sırayla |
| `etiketler/kare_<numara>.txt` | YOLO etiketi: sınıf, merkez x, merkez y, genişlik, yükseklik (0-1) |
| `siniflar.txt` | `insan` (0), `arac` (1) |

- **İçerik:** 23 saniyelik, sabit kamerayla çekilmiş tek bir video; kapalı bir salonda topla oynayan üç yetişkin, 283 insan kutusu. Kareler videodan eşit aralıkla alındı; modele ya da sonuca bakılarak seçilmedi.
- **Etiketler:** Kutuları SAM3'ten bağımsız iki model önerdi (YOLO11l kişiyi buldu, SAM2.1 sınırını çizdi). 100 karenin hepsi gözle denetlendi; 16 kutu elle düzeltildi, modellerin atladığı 2 kişi elle eklendi. Kadraj kenarında yalnız ayağı ya da saçı görünen kişi de etiketlidir. Düzeltmeler [training/test_seti_hazirla.py](../training/test_seti_hazirla.py) içindedir.
- **Sınırları:** Kareler aynı odadan ve aynı üç kişidendir, birbirine benzer; sonuç başka sahnelere genellenemez. Araç yoktur, `arac` sınıfı bu setle ölçülmez (metrik, yalnız kutusu olan sınıfların ortalamasıdır). Farklı sahneler ve araç için README'deki ek COCO ölçümüne bakın.
- **Kişisel veri:** Görünenlerin hepsi 18 yaşından büyüktür. Yüzler bulanıklaştırıldı; özgün video paylaşılmıyor.
- **Bağımsızlık:** Kareler küçültmede, katman seçiminde ve kalibrasyonda kullanılmadı.
