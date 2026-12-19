# training/

Takım model eğitmedi. Bu klasör, SAM3'ün küçültülüp C7x için derlenmesinin ve test setinin hazırlanmasının kaydıdır. Betikler bilgisayarda çalışır, kartta gerekmez.

| Yol | İçerik |
|---|---|
| `test_seti_hazirla.py` | `test-seti/`'ni takımın videosundan hazırlar: kare seçimi, kutu önerisi, elle düzeltmeler, yüz bulanıklaştırma |
| `arac_kareleri_hazirla.py` | `test-seti/`'ne drone videosundan 50 araç karesini ekler: sabit kırpma, kutu önerisi, plaka kapatma |
| `coco_olcumu_hazirla.py` | README'deki ek ölçümün 100 COCO fotoğrafını kurallı ve tekrarlanabilir biçimde üretir |
| `secim/` | Hangi katman, sorgu ve giriş boyunun seçileceğini ölçen deneyler (bırakılan ikisi dahil: `40_noron_buda.py`, `42_kucuk_izgara.py`) |
| `donusum/` | Ağı C7x'te çalışan parçalara ayırma, derleme ve paketleme |

Dönüşüm sırası (`donusum/`):

1. `sam3_hafif.py`: küçültülmüş SAM3. `kart_bloklari.py` ve `cozucu_bloklari.py`: katmanların kartta çalışan eşdeğerleri.
2. `16_bas_son.py`, `8d_kart_parcalari.py`, `15_detr_parcalari.py`, `22_canli_parcalar.py`, `34_cozucu_parcalari.py`: parçaları ONNX olarak, kalibrasyon örnekleriyle yazar. `37_evrisim_bol.py` büyük evrişimleri böler.
3. `tidl_kart.sh`: TI edgeai-tensorlab ortamında (Ubuntu 22.04) TIDL 11_00_00_00 ile derler.
4. `24_canli_paketle.py`, `32_kurulum_dok.sh`, `33_kurulum_gom.py`: derlenenleri toplar ve kurulum verisini dosyaya gömer.
5. `tablo_yeri.c` (kartta): her parçanın kalıcı tablosunun yerini ölçer; değerler `zincir.json`'dadır.

Yeniden çalıştırmak için SAM3 ağırlıkları (https://huggingface.co/facebook/sam3, erişim onayı ister), TI araçları ve kendi kalibrasyon kareleriniz gerekir. Takımın kalibrasyon kareleri kişisel veri içerdiği için paylaşılmıyor. Klasör yolları betiklerin başındaki ayarlardadır. `42_kucuk_izgara.py`'nin canlı bölümü, paylaşılmayan video kliplerini kullanır.
