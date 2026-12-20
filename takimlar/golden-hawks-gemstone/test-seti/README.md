# test-seti/

- **Kaynak:** takımın çektiği tek video (854×480), her 10 karede bir alınan 105 kare. Eğitimde kullanılmadı.
- **Biçim:** YOLO (`siniflar.txt`, `goruntuler/`, `etiketler/`); 0 = person, 1 = vehicle.
- **Etiketler:** 122 insan, 1588 araç kutusu. Kutular, test edilen modelden farklı ve daha büyük bir modelle otomatik üretildi, elle düzeltilmedi; bazı insanlar etiketsiz kalmış olabilir.
