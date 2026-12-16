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

- **Mimari:** `MobileNetV2` (`Dropout(0.3) -> Linear(1280, 4)`), giriş `224×224` (`NCHW float32`), 4 sınıf (`pet`, `cam`, `metal`, `kagit-karton`), Softmax'sız ham logit (`opset=13`).
- **Model biçimi:** ONNX (`model/model.onnx`, `8,48 MB`, PyTorch–ONNX maksimum fark `6.5e-06`); TI AM67A TIDL ile derlenmiş hızlandırıcı eserleri `model/artifacts/` altında (`5,89 MB`, `1 subgraph`, `tempDir` temiz).
- **Model dosyaları:** Hem `model/model.onnx` (`8,48 MB`) hem `model/artifacts/` (`5,89 MB`) 50 MB sınırının çok altında olduğu için doğrudan repoda tutulur (`model/indir.txt` gerekmez).
- **Görev türü:** Görüntü sınıflandırma (4 sınıf) + sıcaklık ölçekleme ve enerji skoruyla belirsizlik reddi.
- **Başarım metriği ve gerekçesi:** Birincil metrik top-1 doğruluktur (`dogruluk`); kilitli `test-seti/` 4 sınıf × 30 = **120** örnekle tam dengeli olduğu için top-1 doğruluk doğrudan bilgilendiricidir. Buna ek olarak `makro_f1`, sınıf bazlı doğruluk, karışıklık matrisi (`ayrinti.json` ve `ek_metrikler`), 3'lü DOA/mavi kutu karar doğruluğu, `"emin değilim"` oranı ve kabul edilenlerdeki seçici doğruluk raporlanır. Örneği olmayan sınıflar makro-F1 ortalamasına katılmaz; okunamayan görüntüler atlanır ve `okunamayan_goruntu` ile sayılır.
- **Gecikme tanımı:** `gecikme_ort_ms` ve `gecikme_p95_ms` yalnızca `onnxruntime` `run()` çağrısının süresidir (önişleme ve görüntü okuma dahil değil; 5 ısınma çalıştırması ölçüme girmez); `fps = 1000 / gecikme_ort_ms`. Görüntü okuma + önişleme + çıkarımı kapsayan uçtan uca değerler `ek_metrikler` içinde `gecikme_uctan_uca_ort_ms`, `gecikme_uctan_uca_p95_ms` ve `fps_uctan_uca` olarak verilir. Karar katmanı süresi ölçülmez (ihmal edilebilir).
- **Eğitim verisi:** TrashNet (`MIT`, 2.390 temiz stüdyo görüntüsü) ve TACO (`CC BY 4.0 / CC`, 227 gerçek saha bbox kırpımı, `ODbL` hariç) — toplam **2.224 eğitim / 393 doğrulama (`val`)** örneği (`docs/bolme_raporu.json`). Üçüncü taraf eğitim verileri repoya kopyalanmaz, `training/acik_veri_hazirla.py` betiğiyle indirilir (`docs/veri_paketi_raporu.json`).
- **Test verisi:** `test-seti/goruntuler/<sinif>/` (`siniflar.txt` ile 4 sınıf × 30 = **120** kilitli TACO gerçek saha kırpımı: `92` TACO `CC BY 4.0` + `28` `CC (TACO)`, `0` `ODbL` / OpenLitterMap; tüm tekil lisans ve kaynak atıfları [test-seti/README.md](test-seti/README.md) içindedir). Eğitimde kullanılan `TrashNet` ve `taco_ek_egitim` ile `0 image_id` ve `0 dHash` yakın-kopya çakışması doğrulanmıştır.
- **Eğitim süreci:** Nesne-grubu bölme (`training/bolme.py`, `tohum=42`, 0 yakın-kopya) ve `src/onisleme.py` ile bit-birebir önişleme (`K-26 max_fark=0.0`). CUDA GPU ortamında toplam `270 sn` (`training/egit.py`): `5` epoch başlık ısıtma (`lr=1.5e-3`, `yigin=32`) + `16` epoch üst blok ince ayarı (`donuk_blok=10`, `lr_govde=6e-5`, `agirlik_azaltma=5e-4`, `label_smoothing=0.05`, `saha_orani=0.45`). En iyi model (`epoch 11`, `val dogruluk = %93,38`, `val makro_f1 = %92,27`) seçildi; ayrıntılar [docs/egitim_raporu.json](docs/egitim_raporu.json) ve [docs/ablasyon_raporu.md](docs/ablasyon_raporu.md) içindedir.
- **Belirsizlik:** Sıcaklık ölçekleme (`T = 0.757`, `ECE: 0.0491 -> 0.0284`) ve enerji skoru `E = -T·logsumexp(logit/T)` (`esik = -1.0159`, `%90` kapsam hedefi); yalnızca `val` setinde (`n=393`, `test-seti/` hariç) kalibre edilip `model/esik.json`'da tutulur (`docs/kalibrasyon_raporu.json`, [docs/guvenilirlik_egrisi.png](docs/guvenilirlik_egrisi.png)). O1 donanımında TIDL `val` logitleriyle son doğrulama yapılacaktır.
- **Hızlandırıcıya derleme:** TI `edgeai-tidl-tools` (`rel_11_00`, `SOC=am67a`, `onnxruntime_tidl 1.15.0`) ve `training/tidl_derle.py` ile `40` eğitim kalibrasyon karesi (`15` iterasyon) kullanılarak derlendi (`435 sn`, [docs/tidl_derleme_raporu.json](docs/tidl_derleme_raporu.json)). Kuantizasyon kıyaslaması (`val n=393`, FP32 `%93,38`):
  - Saf INT8 (`tensor_bits=8`, `50` iter): `%87,79` (`-5,60` puan kayıp, `3,80 MB`) — iç kapı (`≤%1,50`) dışı.
  - Karma INT8 + 11 hassas katman 16-bit (`15` iter): `%91,86` (`-1,53` puan kayıp, `4,94 MB`) — iç kapı sınırında red.
  - **Tam 16-bit TI yedek modu (`tensor_bits=16`, `15` iter, seçilen):** **`%93,38`** (**`0,00` puan kayıp**, `%100,0` FP32 top-1 uyumu, `5,89 MB`).
- **Hızlandırıcıda / CPU'da çalışan kısım:** `MobileNetV2` omurgasının tamamı (**`100 / 100` düğüm, `1` subgraph**) TI AM67A C7x DSP + MMA hızlandırıcısına derlenmiştir (**`CPU: 0` düğüm**). Yalnızca görüntü okuma, önişleme (`src/onisleme.py`) ve karar katmanı (`src/karar.py`) CPU'dadır. Değerlendirme, hızlandırıcı kullanımını `ek_metrikler.tidl_kullanildi` (`1.0`) ile raporlar.
- **Hazır model kullanıldıysa:** `torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2` (`torchvision`, **BSD-3-Clause** lisansı) başlangıç ağırlıkları olarak kullanılıp kendi veri setimizle ince ayar yapılmıştır.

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

Claude Code (Anthropic) ve Google Antigravity: repo iskeleti, değerlendirme/bölme/TIDL derleme ve birim test betiklerinin geliştirilmesine yardımcı olarak kullanılmıştır. Tüm kodlar ekip tarafından incelenir, CI/SonarCloud denetimlerinden geçirilir ve T3 Gemstone O1 üzerinde test edilir.

## Takım ve lisans

- **Takım:** `game-of-stones`
- **Takım Kaptanı:** `@ebubekirrcihangirr6060` (`KAP` / `REPO`)
- **Üyeler (görev dağılımı):** `@ebubekirrcihangirr6060` (kaptan, repo/CI ve TIDL derleme), `@GaziFe` (model eğitimi, ablasyon ve metrik/kalibrasyon), `@muhammedeminalan` (canlı yerel web demosu), `@Apoxtr` (donanım, saha veri paketi ve enerji ölçümü), `@Kadircelik-stack` (dokümantasyon ve başvuru). *(Kişisel veri kuralı gereği gerçek ad-soyad yazılmaz.)*
- **Danışman:** Akademik danışman (bilimsel metodoloji, ablasyon/kuantizasyon onayı ve son okuma; kişisel veri kuralı gereği ad-soyad yazılmaz).
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - TrashNet (`MIT`): yalnızca indirme betiğiyle alınır, repoya kopyalanmaz.
  - TACO (Pedro F. Proença & Pedro Simões, [arXiv:2003.06975](https://arxiv.org/abs/2003.06975), [pedropro/TACO](https://github.com/pedropro/TACO), kod MIT / veri seti ve etiketler [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)): `ODbL` (OpenLitterMap) ve `NC`/`SA` görselleri dışlanarak yalnızca `img.tacodataset.org` üzerindeki `CC BY 4.0` / `CC` görselleri kullanılır; eğitim/OOD kırpımları yalnızca `training/acik_veri_hazirla.py` ile indirilir, kilitli 120 test görselinin tekil lisans ve kaynak atıfları [test-seti/README.md](test-seti/README.md) içindedir.
  - `MobileNetV2` ImageNet ağırlıkları (`torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2`): **BSD-3-Clause** (`pytorch/vision`).
  - ONNX Runtime (`MIT`), NumPy (`BSD-3-Clause`), Pillow (`HPND`), OpenCV (`Apache-2.0`, yalnızca canlı demo), TI Edge AI / TIDL (TI lisansı, kartla gelir).
