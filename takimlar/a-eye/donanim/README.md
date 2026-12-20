# Wasteye 3D Donanım Tasarımı ve Kasa (`donanim/`)

Bu klasör, **T3 Gemstone O1 + aktif soğutucu + Raspberry Pi Camera Module 3 (IMX708) + 12 mm piezo buzzer** düzeneğinin açık kaynaklı (MIT) 3B baskı dosyalarını ve parametrik Blender üretecini içerir.

GitHub üzerinde `.stl` dosyalarına tıklayarak tüm parçaları **tarayıcıda 360° etkileşimli olarak** inceleyebilirsiniz.

![Wasteye 3D Montaj ve Patlatılmış Görünüm](../docs/3d_montaj.png)

## 3D Model Dosyaları

| Dosya | Boyut | Açıklama |
|---|---|---|
| [`Wasteye_kutu_taban.stl`](Wasteye_kutu_taban.stl) | 1,1 MB | T3 Gemstone O1 taban kasası (`109,0 × 95,6 × 32,2 mm`), 4 iç yükseltici ve kenar port açıklıkları (USB-C, USB-A, HDMI, Ethernet, havalandırma). |
| [`Wasteye_kutu_kapak.stl`](Wasteye_kutu_kapak.stl) | 648 KB | Aktif soğutucu fanı üzerine hizalı petek göz ızgaralı kapak (`109,0 × 95,6 × 4,8 mm`), 40-pin GPIO yarığı ve MIPI CSI-2 şerit kablo geçişi. |
| [`Wasteye_kamera_kolu_ve_buzzer.stl`](Wasteye_kamera_kolu_ve_buzzer.stl) | 112 KB | Kapağın alt iki M3 vidasına doğrudan oturan U-ray, tırtıllı ayarlanabilir mafsallı kamera kolu, aşağıya bakan **Pi Camera Module 3** yuvası ve entegre **12 mm piezo buzzer** akustik yuvası. |
| [`Wasteye_tam_duzenek.stl`](Wasteye_tam_duzenek.stl) | 1,4 MB | Tüm bileşenlerin birleşik 3D montaj modeli (kasa + O1 kartı + alüminyum soğutucu/fan + kamera kolu + Pi Camera 3 + CSI kablo + buzzer). |
| [`model_uret.py`](model_uret.py) | 16 KB | Blender 4+/5+ parametrik 3D üreteç ve stüdyo render betiği. |

## Malzeme Listesi (BOM)

| Bileşen | Adet | Not |
|---|---|---|
| T3 Gemstone O1 (TI AM67A) | 1 | Ana uç yapay zekâ kartı |
| T3 Gemstone O1 Aktif Soğutucu | 1 | Alüminyum kanatlı heatsink + 35 mm PWM fan (göz ızgarası altına tam hizalı) |
| Raspberry Pi Camera Module 3 (Sony IMX708) | 1 | MIPI CSI-2 15-pin/22-pin şerit kablo ile, tepsiye dik (`-Y`) bakar |
| 12 mm Piezo Buzzer (5 V / 3,3 V) | 1 | Tepsi algılama/kayıt sesli bildirimi için entegre yuva + GPIO hattı |
| M3 × 10 mm imbus vida + somun | 4 | Kapak ve kamera kolu U-ray montajı (`(3,8, 3,8)` ve `(105,2, 3,8)`) |
| M2 × 6 mm vida | 4 | Raspberry Pi Camera Module 3 sabitleme (`21,0 × 12,5 mm`) |
| USB Type-C veri + güç kablosu | 1 | Güç ve yerel web arayüzü (`http://192.168.7.2:8081`) bağlantısı |

## 3B Baskı Önerileri

- **Malzeme:** PETG (yemekhane nemi ve sıcaklık için önerilir) veya PLA+.
- **Katman yüksekliği:** `0,20 mm` · **Nozül:** `0,4 mm` · **Dolgu:** `%20 gyroid` · **Duvar:** 3 çeper.
- **Yönelim:** `Wasteye_kutu_taban.stl` ve `Wasteye_kutu_kapak.stl` dış yüzleri tablaya gelecek şekilde desteksiz basılabilir. `Wasteye_kamera_kolu_ve_buzzer.stl` yan yüzü tablada olacak şekilde minimal ağaç destek (*tree support*) ile basılması önerilir.

## Parametrik Modeli Yeniden Üretme

```bash
blender --background --python donanim/model_uret.py -- --cikti donanim --render-dizini /tmp/wasteye_3d
```
