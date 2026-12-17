# AzizVision Bağımsız Test Seti (`test-seti/`)

Bu klasör, `olcum/calistir.py` ve `takimlar/azizvision/degerlendir.sh` tarafından çevrimdışı değerlendirme ve 4’lü ablasyon için kullanılan test dizilerini içerir.

## Biçim ve Şema

- `meta.json`: Kare hızı (`20 FPS`), tahmin ufukları (`[0.5, 1.0, 2.0]` sn) ve şerit poligonları.
- `diziler/dizi_001..005/`: Her biri 80 adet `640x360` JPG kare (`0001.jpg`..`0080.jpg`, toplam **400 kare**, `<= 500` sınırı içinde) ve `etiketler.json` (yaya 17 COCO eklem yer gerçeği, araç kutuları ve TTC olay etiketleri).

## Senaryolar

| Dizi | Senaryo | Amaç |
|---|---|---|
| `dizi_001` | Kaldırımda normal yürüyüş ve durma | Yanlış alarm (FP) kontrolü |
| `dizi_002` | Yaklaşan aracın şeridine adım atma | Proaktif TTC erken uyarı |
| `dizi_003` | Kaldırım kenarında ani yön değişimi | Şeride ani dönüşte TTC tepkisi |
| `dizi_004` | Hızlanarak yaya geçidi geçişi | İvmeli hareket + Singer Kalman sönümleme |
| `dizi_005` | Çoklu yaya + araç geçişi | Çoklu takip ve seçici risk uyarısı |
| `dizi_101..124` | **Gerçek sokak yürüyüşleri** (JAAD test bölümü, 14 video, 1.803 kare @20 FPS) | Gerçek insan hareketi ve dedektör gürültüsü altında poz öngörüsü |

### Gerçek diziler (`dizi_101..124`)

- **Kaynak:** JAAD (Rasouli vd., ICCVW 2017) video klipleri, CC BY 4.0. Yalnız JAAD'in resmî `split_ids/default/test.txt` videolarından alınır. Bu videolar eğitimde de doğrulamada da (model ve Kalman parametresi seçimi) kullanılmamıştır.
- **Seçim kuralı** (sonuca bakılmadan sabitlendi, `training/gercek_test_seti_uret.py`): ego aracın tüm dizi boyunca durduğu anlar (sabit kamera), kalite filtresini geçen izler, 60–100 kare, video başına en fazla 2 dizi, deterministik sıralama.
- **Etiket:** Eklemler, kırpılmış yüksek çözünürlüklü yaya kutusunda `YOLOX-s-pose` ile çıkarılmış sözde etiketlerdir (`training/jaad_poz_cikar.py`). Klasörlerde yalnız `etiketler.json` bulunur; görüntü, yüz ya da kimlik bilgisi yoktur. Bu dizilerde araç ve TTC olayı olmadığından TTC metrikleri yalnız sentetik dizilerden hesaplanır.
- `degerlendir.sh`, `ek_metrikler` altında `sentetik_*` ve `jaad_gercek_*` metriklerini ayrı ayrı verir.

## Gizlilik, Lisans ve Eğitim Ayrımı (Şartname md. 5 ve md. 8)

- Eğitim verisi (`CMU MoCap` + `JAAD`, GitHub Release `data-v1`) ile **%0 örtüşme** vardır.
- Gerçek JAAD dizileri yalnız sayısal eklem koordinatlarıdır. JAAD eğitim/doğrulama videolarıyla video düzeyinde örtüşme yoktur.
- 400 karelik görüntülü paket tamamen sentetik geometrik sahnelerle (`training/sentetik_test_seti_uret.py`) üretilmiştir; hiçbir gerçek kişi, yüz, plaka veya 18 yaş altı birey içermez.
- Gerçek saha çekimi eklendiğinde tüm kareler `training/anonimlestir.py` ile yüz/plaka bulanıklaştırılarak aynı şemayla değiştirilebilir.
- Lisans: MIT (`takimlar/azizvision/LICENSE`).
