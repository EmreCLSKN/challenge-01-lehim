# test-seti/

İnsan ve araç tespiti için COCO 2017 doğrulama kümesinden 100 gerçek fotoğraf.

| Yol | İçerik |
|---|---|
| `goruntuler/coco_<numara>.jpg` | Fotoğraf; numara COCO görüntü numarasıdır |
| `etiketler/coco_<numara>.txt` | YOLO etiketi: sınıf, merkez x, merkez y, genişlik, yükseklik (0-1). Nesne yoksa dosya boştur |
| `siniflar.txt` | `insan` (0), `arac` (1) |
| `kaynaklar.csv` | Her görüntünün kaynak adresi ve lisansı |

- **İçerik:** araç içeren 27, yalnız insan içeren 63, ikisini de içermeyen 10 fotoğraf; 134 insan ve 47 araç kutusu. Araç sınıfı COCO'nun `car`, `bus` ve `truck` sınıflarıdır.
- **Etiketler:** COCO'nun insanlar tarafından çizilmiş kutularıdır; model çıktısı değildir. Yalnız bir eli ya da bacağı görünen kişiler de etiketlidir, bunlar model için zordur.
- **Seçim kuralları** ([training/test_seti_hazirla.py](../training/test_seti_hazirla.py)); sonuca bakarak görüntü çıkarılmadı. Yaş kuralı dışındakiler model çalıştırılmadan önce sabitlendi:
  - Yalnız CC BY 2.0 ve CC BY-SA 2.0 lisanslı görüntüler. Üzerinde telif filigranı görünenler alınmadı.
  - Görüntüdeki her insan ve aracın yüksekliği görüntünün en az %10'u: uygulama yakındaki nesneler içindir. Bu yüzden sonuç, COCO'nun tamamındaki başarımla karşılaştırılamaz; COCO'nun çoğu daha küçük nesneler içerir.
  - Bisiklet, motosiklet, tren, tekne ya da uçak içeren görüntüler alınmadı (araç sayılıp sayılmayacakları belirsiz).
  - 18 yaşından küçük görünen kimse yok: COCO açıklamalarında çocuk, bebek, genç kız/erkek ya da aile geçen ve gözle bakınca yaşı belirsiz kişiler içeren görüntüler alınmadı. Bu kural ilk ölçümden sonra, yarışmanın etik kuralı için eklendi; çıkan 20 görüntünün yerine aynı sabit sıradaki sonraki görüntüler geldi.
- **Kişisel veri:** görünen yüzler ve okunur plakalar bulanıklaştırıldı.
- **Bağımsızlık:** görüntüler küçültmede, katman seçiminde ve kalibrasyonda kullanılmadı. Meta'nın SAM3 eğitim verisinde yer alıp almadıklarını bilmiyoruz.
- **Lisans:** her görüntü `kaynaklar.csv`'deki kendi lisansına tabidir; bulanıklaştırılmış sürümler aynı lisansla paylaşılır. Etiketler COCO Consortium, CC BY 4.0.
