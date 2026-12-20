# test-seti/

Eğitim verisinden tamamen ayrı tutulan ve kişisel veri/yüz içermeyen iki bölümlü test seti (toplam 123 örnek):

1. **Stereo derinlik testi (`girdi/` + `hedef/`, 51 çift):**
   - `gercek_001.npz` – `gercek_035.npz`: Eğitimde kullanılmayan iki ayrı canlı oturumdan alınan `0.52 m – 6.81 m` arası rektifiye stereo çiftler ve `StereoSGBM` referans etiketleri (`hedef/gercek_*.json`).
   - `sentetik_001.npz` – `sentetik_016.npz`: Kalibre kamera katsayısıyla ($f \cdot B = 21.4975\text{ m}\cdot\text{px}$) bilinen `0.55 m – 6.50 m` derinliklerde üretilmiş geometrik stereo test çiftleri (`hedef/sentetik_*.json`).
2. **Su şişesi tespit testi (`goruntuler/` + `etiketler/` + `siniflar.txt`, 72 görüntü):**
   - `sise_001.jpg` – `sise_036.jpg`: Eğitimden ayrılan COCO `val2017` şişe görüntüleri (YOLO biçiminde `etiketler/sise_*.txt`).
   - `negatif_001.jpg` – `negatif_036.jpg`: Eğitimden ayrılan şişesiz COCO `val2017` iç mekan görüntüleri (boş `etiketler/negatif_*.txt`).
