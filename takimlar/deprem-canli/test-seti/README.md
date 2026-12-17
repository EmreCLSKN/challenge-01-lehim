# test-seti/

Jüri Heyeti'nin modeli ölçtüğü veri ([Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats), nesne tespiti):

```
test-seti/
├── siniflar.txt        person, vehicle (sıra = sınıf numarası, 0'dan)
├── goruntuler/         ornek_0001.jpg, ...
└── etiketler/          ornek_0001.txt, ... (YOLO: "sınıf xc yc genişlik yükseklik", 0-1 arası)
```

## Nasıl hazırlanır

Test görüntüleri eğitimde kullanılmamış, kendi kameramızla çekilmiş, üstüne kutu çizilmemiş karelerdir.

1. **Ham kare toplama** (kartta, düzenek gerçek ortamdayken):
   `bash mac-izle.sh --ham-kaydet 2` → 2 sn'de bir kutusuz kare `kayitlar-karttan/ham-<tarih>/` altına iner.
   Kutulu kayıtlar (`--kaydet`) test seti olamaz: modelin kendi çizdiği kutular görüntünün içindedir.
2. **Etiketleme:** kareleri Roboflow'a (ya da CVAT'a) yükleyin, `person` ve `vehicle` kutularını çizin,
   "YOLOv8" biçiminde dışa aktarın.
3. **Klasöre alma:** `python3 src/test_seti_hazirla.py --kaynak <dışa-aktarma>/test`
   Dosyaları `ornek_0001` diye adlandırır ve sınıf numaralarını `siniflar.txt` sırasına çevirir.

Kişiyi tanımlayabilecek yakın plan yüz görüntüsü konmaz (şartname md. 8); kareler yüksekten, uzak plan çekilir.
