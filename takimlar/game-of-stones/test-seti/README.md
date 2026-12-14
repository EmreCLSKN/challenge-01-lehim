# test-seti/

Jüri Heyeti'nin modeli internetsiz test etmesi için kilitlenen **120 görüntülük** (`pet: 30`, `cam: 30`, `metal: 30`, `kagit-karton: 30`) değerlendirme seti (şartname md. 5).

## Kaynaklar ve Lisans Kanıtları (`K-32`)

Tüm 120 test görüntüsü **TACO — Trash Annotations in Context** (`annotations.json`, `img.tacodataset.org`) etiketli nesne kutularından (bbox) üretilen tek-nesne kırpımlarıdır. Share-Alike riski taşıyan **OpenLitterMap (`ODbL 1.0`)** ve `NC`/`SA` görselleri betik tarafından otomatik olarak dışlanmıştır (`0` ODbL görseli):

- **TACO / Creative Commons (`120` görsel — `92` TACO `CC BY 4.0`, `28` `CC (TACO)`):** Pedro F. Proença & Pedro Simões (2020), *TACO: Trash Annotations in Context for Litter Detection* — [arXiv:2003.06975](https://arxiv.org/abs/2003.06975) · [github.com/pedropro/TACO](https://github.com/pedropro/TACO) (kod: MIT, veri seti/etiketler: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

## Doğrulama ve Gizlilik

- **Veri sızıntısı koruması (K-18):** Eğitimde kullanılan **TrashNet (`MIT`)** ve **TACO ek eğitim (`taco_ek_egitim`)** bölmeleri repoya kopyalanmaz (`training/acik_veri_hazirla.py` ile üretilir veya ekip ortak paketinden alınır). Kilitli test setiyle eğitim ve OOD setleri arasında **0 `image_id` çakışması** ve **0 çapraz `dHash` yakın-kopya** (`Hamming <= 5`) doğrulanmıştır.
- **Gizlilik ve EXIF (K-45, K-46):** Tüm 120 JPEG dosyasının EXIF/GPS/XMP/IPTC üst verileri silinmiştir; görseller gözle denetlenmiştir (yüz, çocuk veya kişisel veri içermez). OOD örnekleri `goruntuler/` altına konmaz (`K-19`).
- **Dosya adı kuralı (K-17):** Tümü `^[a-z0-9_-]+$` desenine ve `training/bolme.py` nesne-kimliği biçimine (`<sinif>-tc<image_id>_1.jpg`) uyar.

## Tekil Görsel Atıfları (120 Görüntü)

| Dosya | Sınıf | TACO Alt Kategori | `annotations.json` Lisansı | Kaynak URL |
|---|---|---|---|---|
| `cam-tc0000_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/33978196618.jpg |
| `cam-tc0010_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40888877173.jpg |
| `cam-tc0025_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939254645.jpg |
| `cam-tc0026_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939254875.jpg |
| `cam-tc0039_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855510951.jpg |
| `cam-tc0067_1.jpg` | `cam` | Glass jar | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855527831.jpg |
| `cam-tc0112_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48694150056.jpg |
| `cam-tc0192_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48693736598.jpg |
| `cam-tc0687_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855674961.jpg |
| `cam-tc0706_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32911562237.jpg |
| `cam-tc0793_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855759571.jpg |
| `cam-tc0797_1.jpg` | `cam` | Glass jar | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066320004.jpg |
| `cam-tc0838_1.jpg` | `cam` | Glass jar | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066361194.jpg |
| `cam-tc0839_1.jpg` | `cam` | Glass jar | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40889179093.jpg |
| `cam-tc1000_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803954422.jpg |
| `cam-tc1008_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803956702.jpg |
| `cam-tc1044_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939913575.jpg |
| `cam-tc1103_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47856232351.jpg |
| `cam-tc1122_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066784304.jpg |
| `cam-tc1160_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40889638173.jpg |
| `cam-tc1277_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46940074445.jpg |
| `cam-tc1335_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48580511707.jpg |
| `cam-tc1336_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48580365266.jpg |
| `cam-tc1337_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48580510502.jpg |
| `cam-tc1338_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48580510147.jpg |
| `cam-tc1339_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48580509912.jpg |
| `cam-tc1373_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48468030046.jpg |
| `cam-tc1389_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48421583837.jpg |
| `cam-tc1497_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48694319577.jpg |
| `cam-tc1499_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48701147541.jpg |
| `kagit-karton-tc0001_1.jpg` | `kagit-karton` | Meal carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803331152.jpg |
| `kagit-karton-tc0049_1.jpg` | `kagit-karton` | Egg carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32911405727.jpg |
| `kagit-karton-tc0058_1.jpg` | `kagit-karton` | Paper bag | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32911411497.jpg |
| `kagit-karton-tc0059_1.jpg` | `kagit-karton` | Paper bag | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803352692.jpg |
| `kagit-karton-tc0070_1.jpg` | `kagit-karton` | Other carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40888908063.jpg |
| `kagit-karton-tc0100_1.jpg` | `kagit-karton` | Corrugated carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803377832.jpg |
| `kagit-karton-tc0199_1.jpg` | `kagit-karton` | Corrugated carton | CC (TACO) | https://img.tacodataset.org/img/48694212912.jpg |
| `kagit-karton-tc0204_1.jpg` | `kagit-karton` | Corrugated carton | CC (TACO) | https://img.tacodataset.org/img/48694037636.jpg |
| `kagit-karton-tc0206_1.jpg` | `kagit-karton` | Corrugated carton | CC (TACO) | https://img.tacodataset.org/img/48694037361.jpg |
| `kagit-karton-tc0209_1.jpg` | `kagit-karton` | Corrugated carton | CC (TACO) | https://img.tacodataset.org/img/48694211097.jpg |
| `kagit-karton-tc0212_1.jpg` | `kagit-karton` | Corrugated carton | CC (TACO) | https://img.tacodataset.org/img/48694210407.jpg |
| `kagit-karton-tc0213_1.jpg` | `kagit-karton` | Corrugated carton | CC (TACO) | https://img.tacodataset.org/img/48693696003.jpg |
| `kagit-karton-tc0214_1.jpg` | `kagit-karton` | Corrugated carton | CC (TACO) | https://img.tacodataset.org/img/48693695908.jpg |
| `kagit-karton-tc0215_1.jpg` | `kagit-karton` | Corrugated carton | CC (TACO) | https://img.tacodataset.org/img/48694209992.jpg |
| `kagit-karton-tc0689_1.jpg` | `kagit-karton` | Meal carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32911552327.jpg |
| `kagit-karton-tc0692_1.jpg` | `kagit-karton` | Other carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/33978354478.jpg |
| `kagit-karton-tc0754_1.jpg` | `kagit-karton` | Paper bag | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939449615.jpg |
| `kagit-karton-tc0787_1.jpg` | `kagit-karton` | Meal carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855757651.jpg |
| `kagit-karton-tc0796_1.jpg` | `kagit-karton` | Other carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855760881.jpg |
| `kagit-karton-tc0821_1.jpg` | `kagit-karton` | Corrugated carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40889158193.jpg |
| `kagit-karton-tc0823_1.jpg` | `kagit-karton` | Other carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066341784.jpg |
| `kagit-karton-tc0824_1.jpg` | `kagit-karton` | Other carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803620622.jpg |
| `kagit-karton-tc0850_1.jpg` | `kagit-karton` | Normal paper | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/33978469938.jpg |
| `kagit-karton-tc0852_1.jpg` | `kagit-karton` | Paper bag | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855808451.jpg |
| `kagit-karton-tc0869_1.jpg` | `kagit-karton` | Other carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803646592.jpg |
| `kagit-karton-tc0870_1.jpg` | `kagit-karton` | Other carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32911713097.jpg |
| `kagit-karton-tc1165_1.jpg` | `kagit-karton` | Corrugated carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066807424.jpg |
| `kagit-karton-tc1179_1.jpg` | `kagit-karton` | Corrugated carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46940016965.jpg |
| `kagit-karton-tc1199_1.jpg` | `kagit-karton` | Paper cup | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40889665973.jpg |
| `kagit-karton-tc1450_1.jpg` | `kagit-karton` | Corrugated carton | CC (TACO) | https://img.tacodataset.org/img/48661293747.jpg |
| `metal-tc0020_1.jpg` | `metal` | Food Can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855508601.jpg |
| `metal-tc0021_1.jpg` | `metal` | Food Can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855508711.jpg |
| `metal-tc0022_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066069044.jpg |
| `metal-tc0029_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/33978206868.jpg |
| `metal-tc0034_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939256875.jpg |
| `metal-tc0041_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40888889263.jpg |
| `metal-tc0042_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32911404057.jpg |
| `metal-tc0044_1.jpg` | `metal` | Food Can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32911404467.jpg |
| `metal-tc0045_1.jpg` | `metal` | Food Can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32911404617.jpg |
| `metal-tc0046_1.jpg` | `metal` | Food Can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855512471.jpg |
| `metal-tc0055_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939264945.jpg |
| `metal-tc0068_1.jpg` | `metal` | Food Can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939272735.jpg |
| `metal-tc0085_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066092764.jpg |
| `metal-tc0098_1.jpg` | `metal` | Food Can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066101834.jpg |
| `metal-tc0715_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40889054403.jpg |
| `metal-tc0780_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939486395.jpg |
| `metal-tc0784_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066307114.jpg |
| `metal-tc0818_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939504865.jpg |
| `metal-tc0966_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32912014107.jpg |
| `metal-tc1021_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939901135.jpg |
| `metal-tc1028_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32912037837.jpg |
| `metal-tc1029_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32912038327.jpg |
| `metal-tc1056_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47856193371.jpg |
| `metal-tc1123_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32912110127.jpg |
| `metal-tc1148_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939986275.jpg |
| `metal-tc1253_1.jpg` | `metal` | Food Can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32912196167.jpg |
| `metal-tc1308_1.jpg` | `metal` | Drink can | CC (TACO) | https://img.tacodataset.org/img/48323686032.jpg |
| `metal-tc1395_1.jpg` | `metal` | Drink can | CC (TACO) | https://img.tacodataset.org/img/48421576012.jpg |
| `metal-tc1401_1.jpg` | `metal` | Drink can | CC (TACO) | https://img.tacodataset.org/img/48631087367.jpg |
| `metal-tc1483_1.jpg` | `metal` | Drink can | CC (TACO) | https://img.tacodataset.org/img/48700817128.jpg |
| `pet-tc0003_1.jpg` | `pet` | Clear plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803331492.jpg |
| `pet-tc0005_1.jpg` | `pet` | Other plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/33978200068.jpg |
| `pet-tc0012_1.jpg` | `pet` | Other plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803337262.jpg |
| `pet-tc0013_1.jpg` | `pet` | Clear plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066067064.jpg |
| `pet-tc0014_1.jpg` | `pet` | Other plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803337932.jpg |
| `pet-tc0015_1.jpg` | `pet` | Other plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939252345.jpg |
| `pet-tc0023_1.jpg` | `pet` | Other plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803340592.jpg |
| `pet-tc0043_1.jpg` | `pet` | Other plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939259475.jpg |
| `pet-tc0075_1.jpg` | `pet` | Clear plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40888909583.jpg |
| `pet-tc0076_1.jpg` | `pet` | Clear plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32911423797.jpg |
| `pet-tc0084_1.jpg` | `pet` | Other plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40888914233.jpg |
| `pet-tc0099_1.jpg` | `pet` | Other plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40888924973.jpg |
| `pet-tc0130_1.jpg` | `pet` | Clear plastic bottle | CC (TACO) | https://img.tacodataset.org/img/48693803663.jpg |
| `pet-tc0686_1.jpg` | `pet` | Other plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32911550337.jpg |
| `pet-tc0753_1.jpg` | `pet` | Clear plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40889079733.jpg |
| `pet-tc0794_1.jpg` | `pet` | Clear plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066317984.jpg |
| `pet-tc0840_1.jpg` | `pet` | Other plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855803151.jpg |
| `pet-tc1077_1.jpg` | `pet` | Clear plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40889605713.jpg |
| `pet-tc1096_1.jpg` | `pet` | Clear plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47856229231.jpg |
| `pet-tc1105_1.jpg` | `pet` | Other plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939966745.jpg |
| `pet-tc1120_1.jpg` | `pet` | Clear plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/33978931598.jpg |
| `pet-tc1121_1.jpg` | `pet` | Clear plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066783694.jpg |
| `pet-tc1131_1.jpg` | `pet` | Clear plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066789274.jpg |
| `pet-tc1155_1.jpg` | `pet` | Clear plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47804038842.jpg |
| `pet-tc1164_1.jpg` | `pet` | Clear plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/33978955328.jpg |
| `pet-tc1193_1.jpg` | `pet` | Clear plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066834024.jpg |
| `pet-tc1269_1.jpg` | `pet` | Other plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47856348611.jpg |
| `pet-tc1307_1.jpg` | `pet` | Clear plastic bottle | CC (TACO) | https://img.tacodataset.org/img/31761220157.jpg |
| `pet-tc1408_1.jpg` | `pet` | Other plastic bottle | CC (TACO) | https://img.tacodataset.org/img/48631087802.jpg |
| `pet-tc1467_1.jpg` | `pet` | Clear plastic bottle | CC (TACO) | https://img.tacodataset.org/img/48701177861.jpg |
