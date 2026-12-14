# İnternetsiz DOA (Depozito) Ön Kabul Modülü

Atık kabı (pet, cam, metal, kâğıt-karton) fotoğrafını T3 Gemstone O1 üzerinde internetsiz sınıflandırıp "DOA'ya uygun", "mavi kutuya" ya da "emin değilim" kararı veren uç yapay zekâ modülü.

## Problem ve kullanım senaryosu

Depozito Yönetim Sistemi (DOA) kapsamında geri dönüşüm noktalarında kabın depozitolu ambalaj olup olmadığının hızlı ve internetsiz anlaşılması gerekir. Model 4 sınıf görür: `pet`, `cam`, `metal`, `kagit-karton`. Karar katmanı bunu kullanıcıya dönük üç karara çevirir:

| Model çıktısı | Karar |
|---|---|
| pet, cam, metal | DOA'ya uygun |
| kagit-karton | mavi kutuya |
| enerji skoru eşiğin üstünde (belirsiz / alışılmadık nesne) | emin değilim |

Çıkarım uçta yapılır: ağ bağlantısı olmayan toplama noktalarında çalışır, gecikme düşüktür, görüntü cihazdan çıkmaz.

## Donanım düzeneği

TODO: kamera modeli ve bağlantısı (USB / MIPI CSI), ışık kutusu ölçüleri ve aydınlatma, arka plan. Fotoğraf: `docs/duzenek.jpg` (çekilince eklenecek).

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır. `numpy`, `Pillow` ve `onnxruntime` (TIDL destekli) referans ortamda hazır gelir; `requirements.txt` ek paket gerektirmediği için boştur.

```bash
# Kurulum
pip install -r requirements.txt   # ek paket yok
# model/model.onnx ve model/artifacts/ (TIDL) repoda ya da model/indir.txt ile indirilir

# Yerel deneme (kök dizinden değil, takım klasöründen)
bash degerlendir.sh

# Canlı demo: boş ışık kutusuyla başlatın, tarayıcıda http://<kart-ip>:8080 açın (docs/canli_tasarim.md)
python3 src/canli.py --kamera 0

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim game-of-stones
```

## Model

- **Mimari:** MobileNetV2, giriş 224×224, 4 sınıf (planlanan; eğitim henüz yapılmadı)
- **Model biçimi:** ONNX (`model/model.onnx`); TIDL int8 PTQ ile derlenecek eserler `model/artifacts/` altına konacak (TODO: henüz derlenmedi)
- **Model dosyaları:** TODO: repoda mı, HuggingFace bağlantısı (`model/indir.txt`) mı
- **Görev türü:** görüntü sınıflandırma (4 sınıf) + belirsizlik reddi
- **Başarım metriği ve gerekçesi:** top-1 doğruluk (`dogruluk`). Sınıf dağılımı dengeliyse doğruluk yeterince bilgilendiricidir (TODO: test setinde sınıf başına örnek sayısını yaz); makro-F1, sınıf bazlı doğruluk, karışıklık matrisi, "emin değilim" oranı ve kabul edilenlerdeki doğruluk ek metrik olarak raporlanır. Karışıklık matrisi `ayrinti.json`'a ve ek metriklere yazılır. Örneği olmayan sınıflar makro-F1 ortalamasına katılmaz; okunamayan görüntüler atlanır ve `okunamayan_goruntu` ile sayılır.
- **Gecikme tanımı:** `gecikme_ort_ms` ve `gecikme_p95_ms` yalnızca `onnxruntime` `run()` çağrısının süresidir (önişleme ve görüntü okuma dahil değil; 5 ısınma çalıştırması ölçüme girmez); `fps = 1000 / gecikme_ort_ms`. Görüntü okuma + önişleme + çıkarımı kapsayan uçtan uca değerler `ek_metrikler` içinde `gecikme_uctan_uca_ort_ms`, `gecikme_uctan_uca_p95_ms` ve `fps_uctan_uca` olarak verilir. Karar katmanı süresi ölçülmez (ihmal edilebilir).
- **Eğitim verisi:** TrashNet (`MIT`, 2.390 temiz stüdyo görüntüsü) ve TACO (`CC BY 4.0 / CC`, 227 gerçek saha bbox kırpımı, `ODbL` hariç) — üçüncü taraf eğitim verileri repoya kopyalanmaz, `training/acik_veri_hazirla.py` betiğiyle indirilir veya ekip ortak Drive paketinden alınır (`docs/veri_paketi_raporu.json`). Canlı demo / sonraki turda kendi çekimlerimizden ek saha fotoğrafları eklenecektir.
- **Test verisi:** `test-seti/goruntuler/<sinif>/` (`siniflar.txt` ile 4 sınıf × 30 = **120** kilitli TACO gerçek saha kırpımı: `92` TACO `CC BY 4.0` + `28` `CC (TACO)`, `0` `ODbL` / OpenLitterMap; tüm tekil lisans ve kaynak atıfları [test-seti/README.md](test-seti/README.md) içindedir). Eğitimde kullanılan `TrashNet` ve `taco_ek_egitim` ile `0 image_id` ve `0 dHash` yakın-kopya çakışması doğrulanmıştır.
- **Eğitim süreci:** nesne-grubu bölme (`training/bolme.py`: aynı nesnenin fotoğrafları aynı bölmede, bölmeler arası yakın-kopya denetimi), ışık kutusunda standart çekim, ImageNet ön eğitimli ağırlıklarla ince ayar. TODO: ortam, süre, ayarlar.
- **Belirsizlik:** sıcaklık ölçekleme (T) ve enerji skoru `E = -T·logsumexp(logit/T)`; eşik doğrulama setinde kalibre edilir, `model/esik.json`'da tutulur (`esik: null` = kapalı).
- **Hızlandırıcıya derleme:** TODO: TIDL int8 PTQ, kalibrasyon görüntü sayısı, derleme komutu (`training/`).
- **Hızlandırıcıda / CPU'da çalışan kısım:** TODO: TIDL'de çalışan katman sayısı ve CPU'da kalanlar. Önişleme ve karar katmanı CPU'dadır. Değerlendirme hangi sağlayıcının kullanıldığını `tidl_kullanildi` metriğiyle kaydeder.
- **Hazır model kullanıldıysa:** MobileNetV2 ImageNet ağırlıkları. TODO: kaynak ve lisans.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde elde edilen sonuçlar (`sonuc.json`).

| | Değer |
|---|---|
| Doğruluk (top-1) | TODO |
| Makro-F1 | TODO |
| "Emin değilim" oranı / kabul edilenlerde doğruluk | TODO |
| FPS | TODO |
| Gecikme ortalama / p95 (ms) | TODO |

TODO: TIDL ve yalnız CPU karşılaştırması (hız kazanımı, int8 doğruluk farkı).

## Demo videosu

TODO: YouTube bağlantısı (30–90 sn, kesintisiz canlı çalışma çekimi).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude Code (Anthropic): repo iskeleti, değerlendirme ve bölme betiklerinin ilk taslağı. Kodlar ekip tarafından gözden geçirilir ve kartta test edilir. TODO: başka araç kullanıldıysa ekle.

## Takım ve lisans

- **Takım:** game-of-stones (placeholder; takım adı belli olunca değişecek)
- **Takım Kaptanı:** TODO: GitHub kullanıcı adı
- **Üyeler (görev dağılımı):** otomasyon ve veri işleme / repo; matematik ve metrik; canlı demo; donanım ve saha; dokümantasyon. TODO: GitHub kullanıcı adları (kişisel veri kuralı nedeniyle ad soyad yazılmaz).
- **Danışman:** TODO: var mı, rolü (ad yazılmaz)
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - TrashNet (MIT): yalnızca indirme betiğiyle alınır, repoya kopyalanmaz.
  - TACO (Pedro F. Proença & Pedro Simões, [arXiv:2003.06975](https://arxiv.org/abs/2003.06975), [pedropro/TACO](https://github.com/pedropro/TACO), kod MIT / veri seti ve etiketler [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)): `ODbL` (OpenLitterMap) ve `NC`/`SA` görselleri dışlanarak yalnızca `img.tacodataset.org` üzerindeki `CC BY 4.0` / `CC` görselleri kullanılır; eğitim/OOD kırpımları yalnızca `training/acik_veri_hazirla.py` ile indirilir, kilitli 120 test görselinin tekil lisans ve kaynak atıfları [test-seti/README.md](test-seti/README.md) içindedir.
  - MobileNetV2 ImageNet ağırlıkları: TODO lisans.
  - ONNX Runtime (MIT), NumPy (BSD-3-Clause), Pillow (HPND), OpenCV (Apache-2.0, yalnızca canlı demo), TI Edge AI / TIDL (TI lisansı, kartla gelir).
