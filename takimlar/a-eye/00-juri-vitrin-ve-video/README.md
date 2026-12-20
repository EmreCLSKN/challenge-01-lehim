# Jüri Vitrini · Demo Videosu, 2D/3D Tasarımlar ve Hızlı Kanıtlar

Bu klasör, **Jüri Heyeti'nin** repo içinde alt klasörlerde kaybolmadan **demo videosuna, gerçek düzeneğe, 2D teknik çizimlere, etkileşimli 360° 3D CAD tasarımlarına ve T3 Gemstone O1 (C7x/MMA) test sonuçlarına** tek ekrandan ulaşması için hazırlanmıştır.

> **Ana teknik dokümantasyon ve şartname başlıkları:** [`../README.md`](../README.md)  
> **Kart üzerinde tek komutla doğrulama (repo kök dizininden):** `sudo python3 olcum/calistir.py --takim a-eye`

---

## 1. Demo Videosu (Canlı Çalışma · T3 Gemstone O1)

- **YouTube bağlantısı:** *(Yükleme tamamlandığında liste dışı / herkese açık YouTube bağlantısı buraya ve [`../README.md#demo-videosu`](../README.md#demo-videosu) bölümüne eklenecektir.)*
- **Kapsam (30–90 sn, şartname md. 5):**
  - T3 Gemstone O1 kartı, 3B baskı kasa, aktif soğutucu ve Raspberry Pi Camera Module 3 (IMX708) düzeneği.
  - Eğitim ve test setinde yer almayan gerçek yemek tepsisi üzerinde **kesintisiz ve kurgusuz** canlı çalışma kaydı (solda telefon çekimi, sağda kartın eş zamanlı canlı web arayüzü; kesme veya hızlandırma yok).
  - Modelin `TIDLExecutionProvider` ile tamamen **kart üzerinde ve internetsiz** çalışması; görüntü saklamadan göz bazlı kalan oran, gram ve CO₂e tahmini üretmesi.

---

## 2. 10 Saniyede Wasteye (Doğrulanmış Kart Sonuçları)

Tüm sayılar T3 Gemstone O1 üzerinde ölçülen [`docs/sonuc_kart_v3.json`](../docs/sonuc_kart_v3.json) ve [`model/derleme.json`](../model/derleme.json) dosyalarından birebir alınmıştır:

| Ölçüm | Değer | Kanıt Dosyası |
|---|---|---|
| **Birincil metrik (mIoU)** | **0,7987** *(arka plan 0,8231 · tepsi 0,7831 · yemek 0,7897)* | [`docs/sonuc_kart_v3.json`](../docs/sonuc_kart_v3.json) |
| **Kalan yemek oranı hatası (MAE)** | **0,0600 (%6,0)** · Piksel doğruluğu **%88,51** | [`docs/sonuc_kart_v3.json`](../docs/sonuc_kart_v3.json) |
| **C7x / MMA Hızlandırıcı Payı** | **118 / 118 düğüm (%100 · 1 alt grafik · 0 CPU düğümü)** | [`model/derleme.json`](../model/derleme.json) |
| **Model Gecikmesi (yalnız C7x INT8)** | **12,75 ms** *(Firmware başlığı `0x20250429` · SDK 11.0)* | [`docs/sonuc_kart_v3.json`](../docs/sonuc_kart_v3.json) |
| **Canlı Kamera Akışı** | **~30 FPS** *(MIPI CSI-2 → `tiovxisp` + `tiovxmultiscaler`)* | [`src/canli.py`](../src/canli.py) |
| **INT8 Nicemleme Etkisi** | **0 kayıp** *(C7x INT8 mIoU `0,7987` vs. PC FP32 `0,7958`)* | [`docs/sonuc_cpu_v3.json`](../docs/sonuc_cpu_v3.json) |
| **Test Seti Ayrımı & Gizlilik** | **37 gerçek tepsi** *(eğitimde 0 gerçek foto · EXIF/yüz/kişi yok)* | [`test-seti/README.md`](../test-seti/README.md) |

---

## 3. 2D Teknik Çizim, 5-Göz Şablonu ve Sistem Mimarisi

Gerçek `.stl` dosyalarından (`donanim/`) çıkarılmış 2D ortografik kasa/montaj teknik çizimi, `src/bolmeler.py` 5-göz tepsi koordinat şablonu ve T3 Gemstone O1 uçtan uca işlem hattı:

![Wasteye 2D Teknik Çizim ve Sistem Mimarisi](2d_teknik_cizim.png)

---

## 4. Gerçek Fiziksel Düzenek ve 3D Mühendislik Tasarımı

| Gerçek Fiziksel Düzenek | 3D CAD Tam Montaj & Patlatılmış Görünüm |
|---|---|
| ![Gerçek Düzenek](../docs/duzenek.jpg) | ![3D Montaj ve Patlatılmış Görünüm](../docs/3d_montaj.png) |

### Etkileşimli 360° 3D Baskı Dosyaları (GitHub Tarayıcıda Doğrudan İncelenebilir)

| Parça | Boyut | Doğrudan 3D Önizleme |
|---|---|---|
| **Tam Düzenek (Birleşik Montaj)** | `113,7 × 97,7 × 173,7 mm` | [`Wasteye_tam_duzenek.stl`](../donanim/Wasteye_tam_duzenek.stl) |
| **Kasa Tabanı (T3 Gemstone O1)** | `109,0 × 95,6 × 32,2 mm` | [`Wasteye_kutu_taban.stl`](../donanim/Wasteye_kutu_taban.stl) |
| **Göz Izgaralı Kapak + GPIO Yarığı** | `109,0 × 95,6 × 4,8 mm` | [`Wasteye_kutu_kapak.stl`](../donanim/Wasteye_kutu_kapak.stl) |
| **Pi Camera 3 Kolu + 12 mm Buzzer Yuvası** | `113,7 × 52,0 × 138,3 mm` | [`Wasteye_kamera_kolu_ve_buzzer.stl`](../donanim/Wasteye_kamera_kolu_ve_buzzer.stl) |

Tüm baskı ayarları, malzeme listesi (BOM) ve parametrik Blender üreteci için: [`donanim/README.md`](../donanim/README.md) · [`donanim/model_uret.py`](../donanim/model_uret.py).

---

## 5. Model Çıktıları ve C7x TIDL Performans Grafikleri

### Gerçek Test Seti Karşılaştırması (Fotoğraf · Yer Gerçeği · C7x Model Tahmini)

![Test setinden örnek çıktılar](../docs/ornek_ciktilar.jpg)

### INT8 vs. FP32 Doğruluk ve İterasyon Grafikleri (`n = 37` Gerçek Tepsi)

![Gerçek Test Seti Ölçüm Grafikleri](../docs/sonuc_grafikleri.png)

---

## 6. Jüri Hızlı Erişim Haritası

| İncelemek İstediğiniz Konu | Doğrudan Bağlantı |
|---|---|
| Tam şartname dokümantasyonu (`README.md`) | [`../README.md`](../README.md) |
| Jüri değerlendirme giriş betiği (`olcum/calistir.py`) | [`../degerlendir.sh`](../degerlendir.sh) |
| Kart çıkarım çekirdeği & canlı 30 FPS uygulama | [`../src/cikarim.py`](../src/cikarim.py) · [`../src/canli.py`](../src/canli.py) · [`../src/arayuz.html`](../src/arayuz.html) |
| 5-göz analizi & CO₂e emisyon hesabı | [`../src/bolmeler.py`](../src/bolmeler.py) · [`../src/emisyon.py`](../src/emisyon.py) |
| ONNX modeli & C7x TIDL 11.0 derleme kanıtı | [`../model/derleme.json`](../model/derleme.json) · [`../model/model_bilgisi.json`](../model/model_bilgisi.json) |
| Sıfırdan eğitim, sentetik tepsi üreteci ve TIDL derleme | [`../training/README.md`](../training/README.md) · [`../training/sentetik_tepsi.py`](../training/sentetik_tepsi.py) |
| 37 gerçek tepsi test seti ve MIT / gizlilik notu | [`../test-seti/README.md`](../test-seti/README.md) |
| Otomatik bütünlük & gizlilik birim testleri | [`../tests/test_wasteye.py`](../tests/test_wasteye.py) |
| IMX708 ISP kurulum ve TIDL 11.0 teknik notları | [`../docs/kamera_kurulumu.md`](../docs/kamera_kurulumu.md) |
| MIT Lisans dosyası | [`../LICENSE`](../LICENSE) |
