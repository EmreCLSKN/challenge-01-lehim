# src/

| Dosya | Görevi |
|---|---|
| `degerlendir.py` | `test-seti/` üzerinde ölçüm; `degerlendir.sh` çağırır |
| `olcum.py` | mAP, kesinlik ve anma (yalnız numpy; COCOeval akışı) |
| `beat.sh` | `sudo beat` komutunun çalıştırdığı betik (`kur.sh` kurar) |
| `sam3_canli.py` | Canlı kamera uygulaması: kamera, takip, web görüntüsü |
| `model_yukle.py` | Hızlı motoru açar, açılamazsa yedeğe geçer |
| `sam3_hizli.py` | SAM3'ün ön ve son işlemesi; C7x'i ayrı bir süreçte yürütür |
| `c7x_zincir.c` | Parçaları iki C7x çekirdeğinde TIDL-RT ile çalıştıran motor |
| `c7x_havuz.c` | TI kitaplığının sınırlarını genişletir (`LD_PRELOAD`) |
| `usb_kamera.c` | Çekirdek sürücüsü olmadan USB kamera; eksik kareyi bildiren JPEG çözücü |
| `ekran.py` | Görüntüyü masaüstü olmadan karta bağlı monitöre çizer (`--ekran`) |
| `takip.py` | İki SAM3 sonucu arasında kutuları taşıyan takipçi |
| `yedek_motor/` | Parçaları her karede sırayla yükleyen düzen |
| `derle.sh` | C dosyalarını kartta derler |
| `test_olcum.py`, `test_sam3.py` | Kartsız testler |
