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

## Gizlilik, Lisans ve Eğitim Ayrımı (Şartname md. 5 ve md. 8)

- Eğitim verisi (`CMU MoCap` + `JAAD`, GitHub Release `data-v1`) ile **%0 örtüşme** vardır.
- Mevcut 400 karelik başlangıç paketi tamamen sentetik geometrik sahnelerle (`training/sentetik_test_seti_uret.py`) üretilmiştir; hiçbir gerçek kişi, yüz, plaka veya 18 yaş altı birey içermez.
- Gerçek saha çekimi eklendiğinde tüm kareler `training/anonimlestir.py` ile yüz/plaka bulanıklaştırılarak aynı şemayla değiştirilebilir.
- Lisans: MIT (`takimlar/azizvision/LICENSE`).
