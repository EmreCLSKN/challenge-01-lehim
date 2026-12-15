# test-seti/

Duba tespiti için 100 etiketli kare. **Görüntüler sentetiktir (Blender, Cycles); gerçek fotoğraf içermez.**

| Yol | İçerik |
|---|---|
| `goruntuler/kare_XXXXX.jpg` | 1280×720 JPEG; numara, videodaki kare numarasıdır |
| `etiketler/kare_XXXXX.txt` | YOLO etiketi: sınıf, merkez x, merkez y, genişlik, yükseklik (0-1) |
| `siniflar.txt` | Sınıf adları, satır sırası sınıf numarasıdır |

- **Kaynak:** tek bir duba parkurunda ilerleyen kameranın 500 karelik (25 kare/sn) kesintisiz videosundan her 5. kare. Sırasıyla turuncu kapılar, sarı engeller ve kırmızı, yeşil, siyah hedef dubalar görünür. Kareler aynı videodan geldiği için birbirine benzer; 100 bağımsız sahne değildir.
- **Etiketler:** 3B geometriden otomatik üretilir. Kutu, dubanın su üstündeki görünen kısmını direk ve flamasıyla birlikte sarar. Gövdesinin çoğu başka bir dubanın arkasında kalan ya da çok küçük (büyük kenarı 24 pikselin altında) dubalar etiketlenmez; modelin bunları bulması yanlış alarm sayılır.
- **Eğitim verisinden ayrımı:** sahne eğitimden sonra, ayrı yerleşim ve duba geometrisiyle kuruldu; eğitimde ve model seçiminde kullanılmadı. Su, gökyüzü ve kıyı, eğitimdeki sentetik verinin Blender kütüphanesinden gelir.
- **Sınırı:** tek parkur, tek hava durumu ve çoğunlukla dik dubalar. Gerçek deniz görüntüsündeki başarımın ölçüsü değildir.
- Kişisel veri içermez.
