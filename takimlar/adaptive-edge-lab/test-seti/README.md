# Bağımsız tespit test seti

Açıkça yeniden dağıtılabilir, eğitim/kalibrasyon ve demo dışında kalmış 1–500 görüntü seçin.
Görüntüleri `goruntuler/<ad>.jpg`, insan denetimli etiketleri `etiketler/<ad>.json` olarak yerleştirin; adlar birebir eşleşmelidir. Kutular girdi piksel koordinatlarında `[x1,y1,x2,y2]`, sınıflar 0 otomobil, 1 van, 2 kamyon, 3 otobüstür. Örnek: `[{"class_id":0,"bbox":[34,82,120,144]}]`; nesnesiz kare `[]`. Her görüntünün kaynağını, lisansını ve etiket politikasını belgeleyin. Demo veya kalibrasyon girdilerini test seti yerine kullanmayın.
