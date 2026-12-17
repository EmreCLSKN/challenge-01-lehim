# Saha Düzeneği, O1 Kurulum ve Demo Video Rehberi (`G-09`, `G-28`, `G-35`, `G-39`)

Bu belge, Game of Stones (`takimlar/game-of-stones/`) takımında `SAHA` sorumluluğundaki fiziksel düzenek, kart kurulumu, enerji ölçümü ve tek plan demo video adımlarını tek yerde toplar.

> **Kapsam ve durum notu (`17 Ara 2026` güncellemesi):**
> - **Ön eleme kapsam dışı bırakılanlar (`#3`, `#35` kapalı):** Resmî forum onayları (`#1092`, `#1110`) uyarınca ön elemede fiziksel O1 kartı satın alma, Gem Imager kurulumu ve USB-C güç ölçer ile enerji ölçümü (`W × ms = mJ`) zorunlu değildir; final aşamasına ertelenmiştir (`training/enerji_olcum_raporla.py` ve aşağıdaki kurulum adımları final için korunur).
> - **Ön eleme aktif `SAHA` kapsamı:** Işık kutusu/kamera düzeneği ve `docs/duzenek.jpg` (`G-09`), `8–10` yeni demo nesnesi + canlı prova (`G-28`), uzaktan O1 ile iki aşamalı kesintisiz tek plan demo videosu (`G-39`, bkz. [video_senaryosu.md](video_senaryosu.md) Senaryo B) ve YouTube liste dışı yükleme (`G-43`). Bu belgede henüz kartta yapılmamış ölçümlere ait tahmini sayı yer almaz.
> - **İlgili belgeler:** Sınıf tanımları, adlandırma ve 4 açı çekim kuralları için [cekim_protokolu.md](cekim_protokolu.md); canlı demo ekranı ve eşik ayarları için [canli_tasarim.md](canli_tasarim.md); onaylı video akışı için [video_senaryosu.md](video_senaryosu.md); teslim maddeleri için [KONTROL-LISTESI.md](KONTROL-LISTESI.md) ve [GOREVLER.md](GOREVLER.md) kullanılır.

---

## 1. `G-09` — Işık Kutusu Montajı ve Taslak Düzenek Fotoğrafı

### Malzeme ve Montaj Kontrol Listesi
- [ ] Kapalı karton/plastik kutu (dış ortam ışığını kesecek boyut; büyük PET ve cam şişelerin dik sığabileceği yükseklik).
- [ ] İç yüzeylerde mat, desensiz, tek renk kaplama (canlı demo boş-kutu fark kapısı için parlamasız açık gri veya beyaz zemin).
- [ ] Sabit LED aydınlatma + difüzör (doğrudan parlama yerine ince mat beyaz kâğıt/pleksi ile yumuşak dağılım).
- [ ] Kamera sabitleme yuvası veya tripod (çekim boyunca açı ve mesafe kaymamalı; nesne kadrajın yaklaşık `%40–%75`'ini kaplamalı).
- [ ] Mümkünse kameranın otomatik pozlama (AE) ve otomatik beyaz dengesi (AWB) ayarları kilitlenir.

### Taslak Düzenek Fotoğrafı (`K-38`, `K-45`, `K-46`)
- [ ] Fotoğrafta ışık kutusu ve kamera (son sürümde O1 kartı da) açıkça görünür; yüz, el, 18 yaş altı kişi, plaka, telefon veya okunabilir kargo etiketi yoktur.
- [ ] `takimlar/game-of-stones/` klasöründen EXIF/üstveri temizliği uygulanır:

```bash
python3 training/saha_foto_hazirla.py tekil ham_duzenek.jpg --cikti docs/duzenek.jpg
```

---

## 2. `G-28` — Canlı Demo Nesneleri ve Güç Ölçer Hazırlığı *(Ekstra)*

### Demo İçin Ayrılan `8–10` Yeni Fiziksel Nesne (`K-36`)
Bu nesneler **eğitim ve kilitli test setinde hiç kullanılmaz**; ayrı bir kutuda saklanır:

| No | Kod | Sınıf / Grup | Nesne açıklaması (marka/hacim/renk) | Kutu içinde test edildi mi? | Sınıf / karar / güven *(prova)* |
|---:|---|---|---|---|---|
| 1 | `demo-pet-1` | `pet` | - | Hayır | - |
| 2 | `demo-pet-2` | `pet` | - | Hayır | - |
| 3 | `demo-cam-1` | `cam` | - | Hayır | - |
| 4 | `demo-cam-2` | `cam` | - | Hayır | - |
| 5 | `demo-metal-1` | `metal` | - | Hayır | - |
| 6 | `demo-metal-2` | `metal` | - | Hayır | - |
| 7 | `demo-kagit-1` | `kagit-karton` | - | Hayır | - |
| 8 | `demo-kagit-2` | `kagit-karton` | - | Hayır | - |
| 9 | `demo-ood-1` | `ood` *(sınıf dışı)* | - | Hayır | - |
| 10 | `demo-ood-2` | `ood` *(opsiyonel)* | - | Hayır | - |

### Güç Ölçüm Düzeneği
- [ ] `5–12V 5A` adaptör ve USB-C güç ölçer (veya gerilim/akım okuyan multimetre) seri bağlanarak voltaj düşümü olmadan kartı beslediği doğrulanır.
- [ ] Ölçüm sırasında LED ışık kutusu mümkünse kartın USB portundan değil ayrı beslemeden çalıştırılır (böylece yalnızca O1 kartının gücü ölçülür; aynı beslemeden alınıyorsa raporda `--not` ile açıkça yazılır).

---

## 3. `G-35` — Kendi O1 Kurulumu, Kamera Testi ve Enerji Ölçümü

### 3.1. Referans Ortam Kurulumu *(Çekirdek — `K-23`)*
Resmî adımlar için [T3 Gemstone Başlangıç Rehberi](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/getting-started) izlenir:
- [ ] Gem Imager ile O1 eMMC belleğine **T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04)** yazıldı.
- [ ] **`t3-gem-o1-edgeai 11.0`** paketi kuruldu ve `/opt/t3-edgeai-env` dosyası mevcut.
- [ ] **`k3-am67a-t3-gem-o1-edgeai-apps.dtbo`** (ve kullanılıyorsa kamera) overlay etkinleştirilip kart yeniden başlatıldı.

> **Uzaktan erişim kartı uyarısı (`K-46`):** Uzaktan paylaşılan O1 kartında sistem paketi veya overlay değiştirilmez; geçici dosyalar yalnızca `/tmp` altında tutulur ve iş bitince temizlenir.

### 3.2. Kart Üzerinde Doğrulama Komutları (`K-13`, `K-23`)

```bash
# 1) Kurulu Edge AI paket sürümlerini kontrol et
dpkg-query -W -f='${Package}: ${Status} | ${Version}\n' \
  t3-gem-o1-edgeai t3-edgeai-dev arm-tidl-j722s t3-onnxruntime

# 2) TIDLExecutionProvider etkinliğini doğrula (K-13)
sudo bash -c 'source /opt/t3-edgeai-env && python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"'

# 3) Kamera aygıtlarını listele
ls -la /dev/video*

# 4) Kilitli test setinde CPU vs. TIDL ölçümü (takimlar/game-of-stones/ içinden)
sudo bash -c 'source /opt/t3-edgeai-env && python3 training/o1_dogrula.py \
  --dizin test-seti/goruntuler \
  --rapor cikti/o1_cpu_tidl.json \
  --markdown-cikti cikti/o1_cpu_tidl.md'

# 5) Repo kökünden resmi, internetsiz değerlendirme koşusu (K-23)
sudo python3 olcum/calistir.py --takim game-of-stones
```

- [ ] `TIDLExecutionProvider` listede görünüyor.
- [ ] `calistir.py` çıktısında `durum == basarili`, `tidl_kullanildi == 1.0`, `internetsiz: true`.
- [ ] Canlı demo testi için [canli_tasarim.md](canli_tasarim.md) içindeki kamerayla canlı deneme listesi tamamlandı (O1'de `sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --kamera /dev/video2 --tidl-zorunlu'`; başlangıç satırında `saglayici=TIDLExecutionProvider` görülmeli; cv2'nin güvenli kurulumu ve MIPI CSI için GStreamer notu canli_tasarim.md "O1'de çalıştırma" bölümünde).

### 3.3. Enerji Ölçümü Protokolü (`W × ms = mJ`, `K-30` — *Ekstra*)
- **Birimler ve formüller:**
  - Toplam çıkarım enerjisi: `E_toplam (mJ) = P_yuk_ort (W) × t_ort (ms)` *(1 W × 1 ms = 1 mJ)*
  - Net (artımlı) çıkarım enerjisi: `E_net (mJ) = max(0, P_yuk_ort - P_bosta_ort) × t_ort (ms)`
  - 1.000 çıkarım enerjisi: `E_1000 (mWh) = E_toplam (mJ) / 3.6` *(1.000 × 1 mJ = 1 J; 1 mWh = 3.6 J)*
  - Verimlilik: `FPS / W = (1000 / t_ort) / P_yuk_ort`
- **Ölçüm adımları:**
  1. **Boşta (idle):** Hiçbir çıkarım çalışmazken en az 10 sn bekle, ardışık **3–5** watt okuması kaydet.
  2. **Yükte (CPU):** Yalnız CPU çıkarımı (`--cpu-izin` veya `ARTIFACTS_DIZINI=/tmp/yok bash degerlendir.sh`) kararlı çalışırken **3–5** watt okuması kaydet.
  3. **Yükte (TIDL):** `TIDLExecutionProvider` ile çıkarım kararlı çalışırken **3–5** watt okuması kaydet.
  4. **Rapor üret:** `takimlar/game-of-stones/` içinden [enerji_olcum_raporla.py](../training/enerji_olcum_raporla.py) çalıştır (`--o1-rapor` ile `gecikme_ort_ms` değerleri doğrudan okunur; bkz. [training/README.md](../training/README.md)):

```bash
python3 training/enerji_olcum_raporla.py \
  --o1-rapor cikti/o1_cpu_tidl.json \
  --bosta-watt 2.10 2.15 2.12 \
  --cpu-watt 4.80 4.90 4.85 \
  --tidl-watt 3.90 3.95 3.92 \
  --olcer "USB-C guc olcer" \
  --besleme "5V 5A" \
  --not "Isik kutusu LED ayri beslemede; ornek komut degerleri gercek olcumle degistirilir." \
  --cikti-json cikti/enerji_raporu.json \
  --cikti-md cikti/enerji_raporu.md
```

---

## 4. `G-39` — Tek Plan Demo Videosu (`30–90 sn`) ve Son `docs/duzenek.jpg`

> **Ön eleme çekim planı:** `17 Ara 2026` resmî forum onaylarına (`#1092`, `#1110`) göre ön elemede yerel kamera arayüzü + uzaktan O1 gerçek `TIDLExecutionProvider` çıktısını içeren **iki aşamalı kesintisiz tek plan** (`30–90 sn`) uygulanır; ayrıntılı saniye bazlı akış [video_senaryosu.md](video_senaryosu.md) **Senaryo B** içindedir. Aşağıdaki tablo final aşamasındaki fiziksel kart çekimi (**Senaryo A**) içindir.

### Çekim Öncesi Kontrol (`K-34`–`K-38`, `K-45`, `K-46`)
- [ ] Ön elemede yerel kamera arayüzü + uzaktan O1 `TIDLExecutionProvider` oturumu kesintisiz tek ekran kaydında; finalde kendi O1 kartı, ışık kutusu, kamera ve harici ekran **aynı kadrajda** açıkça görünüyor.
- [ ] Finalde fiziksel O1 kartında internet kapalıdır (gerekirse doğrudan Ethernet yedeği `G-40`); ön elemede uzaktan O1 oturumunda IP/port/parola/SSH anahtarı görünmez (`K-43`).
- [ ] `src/canli.py` boş kutuyla başlatıldı, ekranda `kutu boş` yazıyor ve sahte çerçeve çıkmıyor.
- [ ] Kadrajda yüz, 18 yaş altı kişi, plaka, kargo etiketi, kişisel tarayıcı sekmesi/bildirimi yok; ortam sessiz (ses kaydı gerekmiyorsa konuşmasız veya yalnızca sessiz akış).
- [ ] Ayrılmış `8–10` demo nesnesi (4 ana sınıf + 1 OOD) el altında sırayla dizili.

### Önerilen ~60 Saniyelik Fiziksel Kart Akışı *(Senaryo A — Final; Kesme / Hızlandırma Yok)*

| Zaman aralığı | Gösterilecek adım | Beklenen ekran durumu |
|---|---|---|
| `0–10 sn` | O1 kartı, ışık kutusu bağlantısı ve boş kutu ekranı | `kutu boş` |
| `10–18 sn` | 1. yeni nesne (`pet`) — koy, eli çek, karar bekle, çıkar | `DOA'ya uygun` (`pet`) *(veya gerçek çıktı)* |
| `18–26 sn` | 2. yeni nesne (`cam`) — koy, eli çek, karar bekle, çıkar | `DOA'ya uygun` (`cam`) *(veya gerçek çıktı)* |
| `26–34 sn` | 3. yeni nesne (`metal`) — koy, eli çek, karar bekle, çıkar | `DOA'ya uygun` (`metal`) *(veya gerçek çıktı)* |
| `34–42 sn` | 4. yeni nesne (`kagit-karton`) — koy, eli çek, karar bekle, çıkar | `mavi kutuya` (`kagit-karton`) *(veya gerçek çıktı)* |
| `42–52 sn` | 5. yeni nesne (`ood`, sınıf dışı) — koy, eli çek, bekle, çıkar | `emin değilim` *(veya gerçek çıktı)* |
| `52–60 sn` | Boş kutuya dönüş ve ekran/kart genel görünümü | `kutu boş` |

### Çekim Sonrası Kontrol
- [ ] Video süresi **`30 <= süre <= 90` sn** aralığında; hiçbir kesme, hızlandırma veya kurgu yapılmadı.
- [ ] Video YouTube'a **liste dışı (unlisted)** olarak `SAHA` (`G-43`) tarafından yüklendi; oturum açılmamış gizli sekmede oynatıldığı doğrulandı (`K-37`).
- [ ] Son düzenek fotoğrafı (`docs/duzenek.jpg`) `saha_foto_hazirla.py tekil` ile EXIF'siz üretildi ve `python3 olcum/kontrol.py --takim game-of-stones` komutu `0` hata / `0` uyarı verdi.
