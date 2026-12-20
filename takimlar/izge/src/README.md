# Görüntüden duruş tahminine

Jüri komutu `evaluate.py` ile hazır görüntü kırpımlarını puanlar. Hayvanın yeri zaten bilindiği için bu yol yalnızca ön işleme ve duruş sınıflandırma adımlarını kullanır. Tam görüntüyle başlayan isteğe bağlı A0 deneyi aşağıdaki beş adımı izler.

1. **YOLOX ile tespit.** `yolox.py` RGB görüntüyü 640 × 640 piksellik girişin sol üstüne yerleştirir ve boş alanları 114 ile doldurur. COCO sınıfı 19 için puan eşiği 0,40'tır. Aynı hayvana ait olabilecek kutuları elemek için maksimum olmayanı bastırma (NMS) işleminde 0,65 IoU eşiği kullanılır.
2. **Merkez ile ek kutu önerileri.** `center_detector.py` 384 × 192 piksellik gri tonlu girdiden üretilen 24 satır ve 48 sütunlu ızgarada 0,35 eşiğini kullanarak yerel tepe noktalarını kutulara dönüştürür.
3. **Kutuları birleştirme.** `a0.py` YOLOX kutularını korur. Bir Merkez kutusunu ancak her YOLOX kutusuyla kesişim alanının birleşim alanına oranı (IoU) 0,50'nin altındaysa ekler. Koordinatların sırası sol, üst, sağ ve alttır.
4. **Ön işleme.** `preprocessing.py` gri tonlu kırpımın en-boy oranını korur, onu 80 × 80 piksellik alanın ortasına yerleştirir ve boşlukları 127 ile doldurur. Piksel değerlerini `float32` türünde `(pixel − 127.5) / 127.5` işlemiyle normalleştirir.
5. **Duruş sınıflandırma.** `posture.py` ağın iki ham puanını sırasıyla ayakta ve yatıyor olasılıklarına çevirir. `evaluate.py` bu aşamada seçilen sınıfları jüri kümesindeki etiketlerle karşılaştırır.
