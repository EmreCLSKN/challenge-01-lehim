# Görev Listesi — Game of Stones (Faz 1: 13–20 Aralık 2026)

## Rol kodları ve durum değerleri

- **Rol kodları (kişisel veri kuralı gereği gerçek ad kullanılmaz):**
  - `DAN`: Danışman (ML inceleme ve onay, en fazla ~1 sa/gün)
  - `REPO`: Repo, CI, TIDL derleme ve O1 doğrulama sorumlusu
  - `MET`: Matematik, veri bölme, eğitim ve metrik sorumlusu
  - `DEMO`: Canlı demo (yerel web ekranı) sorumlusu
  - `SAHA`: Donanım, ışık kutusu, saha verisi ve video sorumlusu
  - `DOK`: Dokümantasyon (`README.md`) ve başvuru (T3KYS) sorumlusu
  - `KAP`: Takım kaptanı (T3 iletişimi ve başvuru teslimi; yukarıdaki rollerden biri üstlenir)
- **Durum değerleri:** `Yapılacak` | `Sürüyor` | `Bitti` | `Engelli`

---

## Görev tablosu

| ID | Görev | Sorumlu | Tahmini süre (sa) | Son tarih | Bağımlı olduğu | Çıktı | Durum |
|---|---|---|---:|---|---|---|---|
| G-01 | Başlangıç toplantısı: Fikir v2 kapsamı, takım adı (`game-of-stones`), kaptan ve 5 forum hesabı kilidi | KAP | 0.5 | 2026-12-13 21:00 | — | Onaylı kapsam, takım adı ve 5 forum linki | Yapılacak |
| G-02 | `support@t3gemstone.org` adresine uzaktan erişim ve kargo teslim süresi e-postası gönderimi | KAP | 0.5 | 2026-12-13 21:30 | G-01 | Gönderilmiş uzaktan erişim ve kargo e-postası | Yapılacak |
| G-03 | O1 kart (12.500 TL), USB/MIPI kamera, 5–12V 5A adaptör siparişi ve ışık kutusu (~50 TL) malzeme temini | SAHA | 1.5 | 2026-12-13 22:00 | G-01 | Sipariş dekontu, takip linki ve kutu malzemesi | Yapılacak |
| G-04 | `t3gemstone/challenge-01` public fork, klasör adlandırma, `LICENSE` Copyright güncelleme ve Actions etkinleştirme | REPO | 1.5 | 2026-12-13 23:00 | G-01 | Canlı public fork, yeşil CI, `kontrol.py` 0 hata | Yapılacak |
| G-05 | Çekim protokolü (`<sinif>-<nesneid>_<n>.jpg`, 4 açı, EXIF temizliği, zor/OOD listesi) ve ilk eğitim reçetesi yazımı | MET | 1.5 | 2026-12-13 23:00 | G-01 | `docs/cekim_protokolu.md` | Yapılacak |
| G-06 | `src/canli.py` incelemesi ve kart içi hafif HTTP/MJPEG yerel web akışı arayüz tasarımı | DEMO | 1.5 | 2026-12-13 23:00 | G-01 | `docs/canli_tasarim.md` (arayüz tasarım notu) | Yapılacak |
| G-07 | T3KYS form alanları listesi, 5 `community.t3gemstone.org` profil linki ve danışman kaydı hazırlığı | DOK | 1.5 | 2026-12-13 23:00 | G-01 | 5 doğrulanmış forum linki + T3KYS alan listesi | Yapılacak |
| G-08 | Çekim protokolü, nesne-grubu bölme stratejisi ve 4 sınıf tanımının bilimsel incelemesi | DAN | 0.5 | 2026-12-13 23:30 | G-05 | Onaylı çekim protokolü geri bildirimi | Yapılacak |
| G-09 | Işık kutusu montajı, sabit LED aydınlatma, kamera sabitleme ve taslak düzenek fotoğrafı | SAHA | 1.5 | 2026-12-14 16:00 | G-03 | Kurulu ışık kutusu + taslak `docs/duzenek.jpg` | Yapılacak |
| G-10 | WSL2 Ubuntu 22.04 + Docker + `edgeai-tidl-tools` (`rel_11_00`, `SOC=am67a`) kurulumu | REPO | 2.0 | 2026-12-14 19:00 | G-04 | Çalışan `rel_11_00` TIDL Docker ortamı | Yapılacak |
| G-11 | TrashNet (MIT) indirme ve 4 sınıfa (`pet`, `cam`, `metal`, `kagit-karton`) eşleme betiği yazımı | MET | 1.5 | 2026-12-14 20:00 | G-04 | `training/veri_hazirla.py` | Yapılacak |
| G-12 | İlk tur TR ambalaj çekimi: ≥200 eğitim fotoğrafı (sınıf başı ≥15 farklı nesne × 3–4 açı, EXIF temiz) | SAHA | 2.5 | 2026-12-14 21:00 | G-05, G-09 | ≥200 etiketli ham fotoğraf (ortak Drive) | Yapılacak |
| G-13 | MobileNetV2 eğitim hiperparametreleri (katman dondurma, augmentasyon, epoch, öğrenme oranı) onayı | DAN | 1.0 | 2026-12-14 21:00 | G-08, G-11 | Onaylı eğitim reçetesi | Yapılacak |
| G-14 | Hazır ImageNet MobileNetV2 ONNX ile TIDL kuru derleme (1 subgraph doğrulaması, K1 kapısı) | REPO | 1.5 | 2026-12-14 22:00 | G-10 | `training/tidl_derle.py` + taslak `artifacts/` (1 subgraph) | Yapılacak |
| G-15 | PC web kamerasıyla çevrimdışı yerel web demo v1 (`src/canli.py`: görüntü, sınıf, 3 DOA kararı, ms/FPS) | DEMO | 2.5 | 2026-12-14 22:00 | G-06 | Çalışan yerel web demo v1 (`src/canli.py`) | Yapılacak |
| G-16 | `README.md` 9 bölüm iskeleti, üçüncü taraf lisans/atıf tablosu ve kullanılmayan TACO referanslarının temizlenmesi | DOK | 2.0 | 2026-12-14 22:00 | G-04 | Güncel `README.md` taslağı (TACO temiz) | Yapılacak |
| G-17 | İlk 200 fotoğrafta `training/bolme.py` kuru koşusu, sınıf dengesi ve dHash yakın-kopya doğrulaması | MET | 1.0 | 2026-12-14 22:30 | G-11, G-12 | Temiz kuru koşu `bolme_raporu.json` (`yakin_kopya == 0`) | Yapılacak |
| G-18 | İkinci tur saha çekimi: toplam ≥400 eğitim/doğrulama + ~120 ayrı fiziksel nesneden kilitli test fotoğrafı | SAHA | 2.5 | 2026-12-15 16:00 | G-12 | ≥400 eğitim/doğrulama + ~120 test fotoğrafı | Yapılacak |
| G-19 | Zor örnek (ezik, ıslak, etiketsiz) + 4 sınıf dışı OOD çekimi (≥40 foto), EXIF temizliği ve tam ham set devri | SAHA | 1.0 | 2026-12-15 18:00 | G-18 | ≥40 zor/OOD foto + tam ham set (≥560 foto) | Yapılacak |
| G-20 | `training/bolme.py` son bölme (sınıf dengesi + 0 yakın-kopya), `test-seti/` kilidi ve `siniflar.txt` eşlemesi (K2 kapısı) | MET | 1.5 | 2026-12-15 20:00 | G-17, G-19 | Kilitli `test-seti/` (~120 foto) + `bolme_raporu.json` (0 kopya) | Yapılacak |
| G-21 | Uzaktan O1'de `TIDLExecutionProvider` doğrulaması ve taslak MobileNetV2 ile `calistir.py` kuru koşusu (14.00 takip yedeği) | REPO | 2.5 | 2026-12-15 21:00 | G-02, G-14 | `tidl_kullanildi: 1.0` doğrulama logu + `dpkg` sürüm kaydı | Yapılacak |
| G-22 | Google Colab'da **Model A (yalnız TrashNet)** eğitimi ve kilitli test setinde baz metriklerin alınması | MET | 1.5 | 2026-12-15 22:00 | G-13, G-20 | `training/egit.py` + Model A baz metrik tablosu | Yapılacak |
| G-23 | `src/canli.py` web moduna hareket kapısı, 3 kare histerezis ve enerji/güven göstergesi eklenmesi + sahte ONNX testi | DEMO | 2.5 | 2026-12-15 22:00 | G-15 | Uçtan uca sahte ONNX ile testli `src/canli.py` | Yapılacak |
| G-24 | `README.md` veri seti niteliği bölümü ve ~60 sn tek plan demo video senaryosu taslağı | DOK | 2.0 | 2026-12-15 22:00 | G-16, G-19 | README veri bölümü + `docs/video_senaryosu.md` | Yapılacak |
| G-25 | Model A (TrashNet) baz sonuçlarının incelenmesi ve Model B fine-tune parametre onayı | DAN | 0.5 | 2026-12-15 23:00 | G-22 | Model B eğitim onayı | Yapılacak |
| G-26 | Google Colab'da **Model B (TrashNet + TR ambalaj)** eğitimi ve ham logitli `model/model.onnx` (`opset=13`, Softmax'sız) ihracı | MET | 2.0 | 2026-12-16 16:00 | G-20, G-25 | `model/model.onnx` + `siniflar.txt` eşleme testi | Yapılacak |
| G-27 | `val` setinde taslak sıcaklık `T` / enerji eşiği (`model/esik.json`) ve risk-kapsam eğrisi verisinin üretilmesi | MET | 1.5 | 2026-12-16 18:00 | G-26 | Taslak `model/esik.json` + risk-kapsam eğri verisi | Yapılacak |
| G-28 | Kargo takibi, canlı demo için eğitim/test dışı 8–10 yeni nesne ayırma ve USB-C güç ölçer/multimetre hazırlığı | SAHA | 1.5 | 2026-12-16 20:00 | G-03 | 8–10 demo nesnesi paketi + hazır güç ölçüm düzeneği | Yapılacak |
| G-29 | Model B için TIDL int8 PTQ derlemesi (`model/artifacts/`, 40 kalibrasyon karesi, gerekirse 16-bit hassas katman) | REPO | 2.0 | 2026-12-16 20:30 | G-21, G-26 | `model/artifacts/` (1 subgraph, `tempDir` temiz) | Yapılacak |
| G-30 | Metrik gerekçesi, 3'lü DOA karar tablosu ve ablasyon şablonunun `README.md`'ye işlenmesi | DOK | 1.5 | 2026-12-16 21:00 | G-24 | Tablo şablonları hazır `README.md` | Yapılacak |
| G-31 | Uzaktan O1'de Model B için INT8 `val` logitlerinin çıkarılması ve ilk CPU vs. TIDL hız/doğruluk farkı kontrolü (K3 ön kapısı) | REPO | 1.5 | 2026-12-16 22:00 | G-29 | INT8 `val` logitleri + FP32/INT8 fark raporu | Yapılacak |
| G-32 | Gerçek `model/model.onnx` ve taslak `model/esik.json` ile `src/canli.py` yerel web modunun PC'de sonlandırılması | DEMO | 2.0 | 2026-12-16 22:00 | G-23, G-27 | Son `src/canli.py` PR'ı | Yapılacak |
| G-33 | INT8 PTQ doğruluk kaybı (≤%1,5) incelemesi ve `esik.json` kalibrasyon yöntemi onayı | DAN | 1.0 | 2026-12-16 23:00 | G-27, G-31 | Model B + PTQ + kalibrasyon onayı | Yapılacak |
| G-34 | INT8 `val` logitleriyle son `model/esik.json` kalibrasyonu + commit; ablasyon, zor örnek/OOD raporu ve `docs/guvenilirlik_egrisi.png` | MET | 2.5 | 2026-12-17 18:00 | G-31, G-33 | Final `model/esik.json`, `docs/guvenilirlik_egrisi.png`, metrik tabloları | Yapılacak |
| G-35 | Kendi O1 kurulumu (Gem Imager: Minimal v2026.1 + `t3-gem-o1-edgeai 11.0` + overlay), kamera testi ve enerji ölçümü (W × ms = mJ) | SAHA | 2.5 | 2026-12-17 18:00 | G-09, G-28 | Hazır O1 kartı + çıkarım başı enerji verisi (mJ) | Yapılacak |
| G-36 | O1'de final `esik.json` ile internetsiz `calistir.py --takim game-of-stones` tam koşusu + CPU vs. TIDL katman/gecikme tablosu (K3 kesin kapısı) | REPO | 3.0 | 2026-12-17 22:00 | G-34 | `ozet.csv` (`basarili`, `tidl_kullanildi: 1.0`) + CPU/TIDL tablosu | Yapılacak |
| G-37 | O1 üzerinde `src/canli.py` yerel web ekranı yayını ve harici tarayıcıdan gecikmesiz akış testi | DEMO | 2.0 | 2026-12-17 22:00 | G-32, G-35 | O1'de çalışan canlı web ekranı + `cv2`/V4L2 doğrulama notu | Yapılacak |
| G-38 | Gerçek ölçüm tabloları, güvenilirlik eğrisi, CPU/TIDL kıyası ve enerji verisinin `README.md`'ye yerleştirilmesi | DOK | 2.0 | 2026-12-17 23:00 | G-30, G-34, G-35, G-36 | Sayıları dolu `README.md` | Yapılacak |
| G-39 | Kendi O1 (kart kadrajda görünür, K4/K5) + ışık kutusu + web ekranıyla 30–90 sn kesintisiz, kurgusuz demo videosu + son `docs/duzenek.jpg` | SAHA | 2.0 | 2026-12-18 18:00 | G-28, G-35, G-37 | Ham tek plan video (30–90 sn) + EXIF'siz `docs/duzenek.jpg` | Yapılacak |
| G-40 | Video çekimi sırasında O1 yerel web ekranı karar/FPS kararlılık desteği ve gerekirse doğrudan Ethernet yedeği (K5) | DEMO | 1.0 | 2026-12-18 18:00 | G-37 | Kayıtta kesintisiz çalışan web arayüzü | Yapılacak |
| G-41 | Kendi O1 kartında temiz `git clone` ile son `calistir.py` doğrulaması (dosya >50 MB ise HuggingFace + `model/indir.txt` SHA256 testi) | REPO | 2.0 | 2026-12-18 20:00 | G-35, G-36 | Kendi O1'de temiz `basarili` logu | Yapılacak |
| G-42 | `sonuc.json`, `ayrinti.json` ve `README.md` sayılarının birebir çapraz kontrolü ve tutarlılık onayı | MET | 1.5 | 2026-12-18 21:00 | G-38, G-41 | Tutarlılık doğrulama onayı | Yapılacak |
| G-43 | Videonun YouTube'a liste dışı (unlisted) yüklenmesi, gizli sekme testi, linkin `README.md`'ye eklenmesi ve tüm `TODO:`'ların sıfırlanması | DOK | 1.5 | 2026-12-18 22:00 | G-38, G-39 | Yayında YouTube URL + 0 `TODO:`'lu `README.md` | Yapılacak |
| G-44 | `main` dalında `kontrol.py` (0 hata, 0 uyarı), CI yeşil, sır/kişisel veri/EXIF taraması ve **20.00 kod dondurma** | REPO | 2.0 | 2026-12-19 20:00 | G-41, G-42, G-43 | Dondurulmuş `main` dalı (`kontrol.py` uygun, CI yeşil) | Yapılacak |
| G-45 | T3KYS başvuru formunun (5 forum linki, danışman bilgisi, public fork URL, YouTube URL) taslak olarak eksiksiz doldurulması | DOK | 1.5 | 2026-12-19 20:00 | G-07, G-43 | Teslime hazır eksiksiz T3KYS taslağı | Yapılacak |
| G-46 | `README.md` ve teknik raporun bilimsel/teknik son okuması | DAN | 1.0 | 2026-12-19 21:00 | G-42, G-43 | Son bilimsel ve teknik onay | Yapılacak |
| G-47 | Sıfır `git clone` + O1 kartta son duman testi, repo public ve YouTube liste dışı son doğrulaması | REPO | 1.5 | 2026-12-20 11:30 | G-44, G-46 | Teslime hazır doğrulanmış repo ve video | Yapılacak |
| G-48 | Başvuru formu (`https://mth.tc/T3GemstoneChallenge`, T3KYS) tek adım teslimi ve onay ekran görüntüsünün özel kanalda paylaşımı | KAP | 0.5 | 2026-12-20 12:00 | G-45, G-47 | T3KYS teslim alındı kanıtı (iç hedef 12.00) | Yapılacak |

---

## Kişi başı toplam yük

| Rol | Toplam saat | En yoğun gün |
|---|---:|---|
| REPO | 19.5 | 14 ve 16 Aralık (3.5 sa) |
| SAHA | 15.0 | 14 Aralık (4.0 sa) |
| MET | 14.5 | 16 Aralık (3.5 sa) |
| DOK | 12.0 | 14, 15 ve 17 Aralık (2.0 sa) |
| DEMO | 11.5 | 14 ve 15 Aralık (2.5 sa) |
| DAN | 4.0 | 14, 16 ve 19 Aralık (1.0 sa) |
| KAP | 1.5 | 13 Aralık (1.0 sa) |
| **Toplam** | **78.0** | **14 Aralık (15.5 sa)** |

---

## Kritik yol

- **Donanım ve Video Zinciri:** `G-01` → `G-03` → `G-09` → `G-12` → `G-18` → `G-19` → `G-35` → `G-37` → `G-39` → `G-43` → `G-44` → `G-47` → `G-48`
- **Model ve TIDL Zinciri:** `G-01` → `G-04` → `G-10` → `G-14` → `G-21` → `G-26` → `G-29` → `G-31` → `G-34` → `G-36` → `G-41` → `G-44` → `G-47` → `G-48`

---

## Yapmayacağımız şeyler

- Referans `t3gemstone/challenge-01` deposunu fork etmeden yeni repo açmak veya `takimlar/game-of-stones/` dışındaki dosyalara dokunmak.
- `README.md`'deki 9 şablon `##` başlığını silmek, `TODO:` / `[...]` kalıntısı bırakmak veya `LICENSE` metninde `Copyright` satırı dışını değiştirmek.
- Modeli Google Drive/GitHub Releases'a koymak ya da `model/indir.txt` içine alt klasör yolu yazmak (yalnızca HuggingFace/Kaggle `https` + SHA256).
- `degerlendir.sh` içinde internet isteyen kod, OpenCV (`cv2`), X11 (`cv2.imshow`), sabitsiz paket veya referans imajda olmayan `apt.txt` paketi bırakmak.
- TIDL derlemesini SDK 11.0 dışı sürümle yapmak, Windows CRLF (`\r\n`) ile `.sh` pushlamak veya `tidl_kullanildi == 1.0` görmeden teslim etmek.
- ONNX modelini sonunda `Softmax` katmanıyla dışa aktarmak (`src/karar.py` ham logit ister) veya `ek_metrikler` içine `NaN`/bool/metin yazmak.
- Çekirdek boru hattı `basarili` olmadan LogitNorm, QAT, Flutter Web veya servo motor gibi kapsam dışı işlere girmek.
- Fiziksel kart gelene kadar geliştirmeyi bekletmek (eğitim, TIDL ve `calistir.py` kuru koşuları uzaktan O1 ile erkenden kilitlenir).
- Uzaktan erişim kartında sistem paketi/overlay değiştirmek veya `/tmp` dışında kalıcı dosya bırakmak.
- Aynı fiziksel nesneyi hem train hem test setine sokmak, rastgele dosya adı kullanmak veya OOD örneklerini `test-seti/goruntuler/` içine koymak.
- Demo videosunu 30 sn altı / 90 sn üstü, kurgulu, "Özel" veya O1 üzerinde gerçek `TIDLExecutionProvider` çıktısını göstermeden çekmek *(17 Ara 2026 resmî forum onayı `#1092` / `#1110` uyarınca ön elemede yerel kamera + uzaktan O1 iki aşamalı kesintisiz tek plan geçerlidir; finalde fiziksel O1 kartı kadrajda görünür)*.
- Fotoğraflara/videoya yüz, ses, 18 yaş altı görüntü, EXIF GPS veya repoya gerçek ad-soyad, parola, API anahtarı ya da üçüncü taraf veri seti kopyalamak.
- Forum profil linklerini veya T3KYS başvuru formunu 20 Aralık akşamına bırakmak.
