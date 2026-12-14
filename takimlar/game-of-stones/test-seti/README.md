# test-seti/

Jüri Heyeti'nin modeli internetsiz test etmesi için kilitlenen **120 görüntülük** (`pet: 30`, `cam: 30`, `metal: 30`, `kagit-karton: 30`) değerlendirme seti (şartname md. 5).

## Kaynaklar ve Lisans Kanıtları (`K-32`)

Tüm 120 test görüntüsü **TACO — Trash Annotations in Context** (`annotations.json`) etiketli nesne kutularından (bbox) üretilen tek-nesne kırpımlarıdır. Her görüntünün `annotations.json` içindeki gerçek `license` alanı aşağıda birebir korunmuştur:

- **OpenLitterMap & Contributors (`68` görsel):** `annotations.json` `license` alanı: `ODBL (c) OpenLitterMap & Contributors` — [Open Database License (ODbL 1.0)](https://opendatacommons.org/licenses/odbl/1-0/) · [openlittermap.com](https://openlittermap.com) (`olm-s3.s3.eu-west-1.amazonaws.com`).
- **TACO / Creative Commons (`52` görsel — `14` `CC`, `38` TACO derlemesi):** Pedro F. Proença & Pedro Simões (2020), *TACO: Trash Annotations in Context for Litter Detection* — [arXiv:2003.06975](https://arxiv.org/abs/2003.06975) · [github.com/pedropro/TACO](https://github.com/pedropro/TACO) (kod: MIT, veri seti/etiketler: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

## Doğrulama ve Gizlilik

- **Veri sızıntısı koruması (K-18):** Eğitimde kullanılan **TrashNet (`MIT`)** ve **TACO ek eğitim (`taco_ek_egitim`)** bölmeleri repoya kopyalanmaz (`training/acik_veri_hazirla.py` ile üretilir). Kilitli test setiyle eğitim setleri arasında **0 `image_id` çakışması** ve **0 çapraz `dHash` yakın-kopya** (`Hamming <= 5`) doğrulanmıştır.
- **Gizlilik ve EXIF (K-45, K-46):** Tüm 120 JPEG dosyasının EXIF/GPS/XMP/IPTC üst verileri silinmiştir; yüz, ses veya kişisel veri içermez. OOD örnekleri `goruntuler/` altına konmaz (`K-19`).
- **Dosya adı kuralı (K-17):** Tümü `^[a-z0-9_-]+$` desenine ve `training/bolme.py` nesne-kimliği biçimine (`<sinif>-tc<image_id>_1.jpg`) uyar.

## Tekil Görsel Atıfları (120 Görüntü)

| Dosya | Sınıf | TACO Alt Kategori | `annotations.json` Lisansı | Kaynak URL |
|---|---|---|---|---|
| `cam-tc0000_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/33978196618.jpg |
| `cam-tc0012_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803337262.jpg |
| `cam-tc0025_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939254645.jpg |
| `cam-tc0026_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939254875.jpg |
| `cam-tc0067_1.jpg` | `cam` | Glass jar | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855527831.jpg |
| `cam-tc0299_1.jpg` | `cam` | Glass bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/04/29/X5iqnF75houl1jkowxbPPLYgtVq2pEiMHoJNqVx8.jpeg |
| `cam-tc0369_1.jpg` | `cam` | Glass bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/07/05/5wrQyPMnIQHPksW0xTYd8fSCkvLsnjXFSoFy2L5v.jpeg |
| `cam-tc0460_1.jpg` | `cam` | Glass bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/08/10/SxvEOG2kH1srKAJDUCgaU1ml5TxChG1fN8vXKyJ9.jpeg |
| `cam-tc0468_1.jpg` | `cam` | Glass bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/09/07/5SeDJrh3kZ0Me00wyJEIDEY5L49LZip3OuE99rfI.jpeg |
| `cam-tc0539_1.jpg` | `cam` | Glass bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/700/EGesxEIpnYlkkKoJGqPxMiHycvlYhaWVZ5j5alOj.jpeg |
| `cam-tc0540_1.jpg` | `cam` | Glass bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/700/GTlX6yKUDeVu5q9vKln6hi9NsP5hbeA3tLrWdIW5.jpeg |
| `cam-tc0582_1.jpg` | `cam` | Glass bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/764/J0Ors1rts9CKkJrW4gQOJvgQliw5s1ZFITm74uMw.jpeg |
| `cam-tc0597_1.jpg` | `cam` | Glass bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/764/nk6kkJjUVtD58kaq1G7JKHZtHhsFQ40QZribBtuX.jpeg |
| `cam-tc0605_1.jpg` | `cam` | Glass bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/764/1n6cV3FHEyCsGtLO2jrHReiDW6gfJYFKS3LPDvO5.jpeg |
| `cam-tc0651_1.jpg` | `cam` | Glass bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/10/30/nbuKLysZAnbRsXrehCklCbbryXVsb2TFhfoSzV2e.jpeg |
| `cam-tc0685_1.jpg` | `cam` | Glass bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/09/08/5cFkc7QtoCLrBvfMwwsY5VHbjZBJVic9zk2qlj7W.jpeg |
| `cam-tc0706_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32911562237.jpg |
| `cam-tc0793_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855759571.jpg |
| `cam-tc0838_1.jpg` | `cam` | Glass jar | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066361194.jpg |
| `cam-tc0839_1.jpg` | `cam` | Glass jar | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40889179093.jpg |
| `cam-tc1000_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803954422.jpg |
| `cam-tc1008_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803956702.jpg |
| `cam-tc1160_1.jpg` | `cam` | Glass bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40889638173.jpg |
| `cam-tc1335_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48580511707.jpg |
| `cam-tc1336_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48580365266.jpg |
| `cam-tc1337_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48580510502.jpg |
| `cam-tc1338_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48580510147.jpg |
| `cam-tc1373_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48468030046.jpg |
| `cam-tc1389_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48421583837.jpg |
| `cam-tc1497_1.jpg` | `cam` | Glass bottle | CC (TACO) | https://img.tacodataset.org/img/48694319577.jpg |
| `kagit-karton-tc0001_1.jpg` | `kagit-karton` | Meal carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803331152.jpg |
| `kagit-karton-tc0049_1.jpg` | `kagit-karton` | Egg carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32911405727.jpg |
| `kagit-karton-tc0058_1.jpg` | `kagit-karton` | Paper bag | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/32911411497.jpg |
| `kagit-karton-tc0059_1.jpg` | `kagit-karton` | Paper bag | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803352692.jpg |
| `kagit-karton-tc0100_1.jpg` | `kagit-karton` | Corrugated carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803377832.jpg |
| `kagit-karton-tc0204_1.jpg` | `kagit-karton` | Corrugated carton | CC (TACO) | https://img.tacodataset.org/img/48694037636.jpg |
| `kagit-karton-tc0206_1.jpg` | `kagit-karton` | Corrugated carton | CC (TACO) | https://img.tacodataset.org/img/48694037361.jpg |
| `kagit-karton-tc0209_1.jpg` | `kagit-karton` | Corrugated carton | CC (TACO) | https://img.tacodataset.org/img/48694211097.jpg |
| `kagit-karton-tc0213_1.jpg` | `kagit-karton` | Corrugated carton | CC (TACO) | https://img.tacodataset.org/img/48693696003.jpg |
| `kagit-karton-tc0214_1.jpg` | `kagit-karton` | Corrugated carton | CC (TACO) | https://img.tacodataset.org/img/48693695908.jpg |
| `kagit-karton-tc0254_1.jpg` | `kagit-karton` | Other carton | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/04/18/PGIfCEn9zpZbmmYq9Awjh1Dwiw6tpQSI6R5dnqKw.jpeg |
| `kagit-karton-tc0305_1.jpg` | `kagit-karton` | Other carton | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/03/25/k9LpyfVAzuRMxBcZoEwP36TI160wQmYN6PHxJeYB.jpeg |
| `kagit-karton-tc0381_1.jpg` | `kagit-karton` | Normal paper | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/07/13/PL5IyeUwj7Lb58A19cO8geQkmmrCM1Or686PzgHE.jpeg |
| `kagit-karton-tc0399_1.jpg` | `kagit-karton` | Normal paper | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/03/29/D9Y4QPI6NghHxY25QeUk04RUcBFBRlUBOpelgkvT.jpeg |
| `kagit-karton-tc0455_1.jpg` | `kagit-karton` | Corrugated carton | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/04/18/nH5P1qsKPprnAnN0Es0ewk0giMe1An7QRavhyBdC.jpeg |
| `kagit-karton-tc0472_1.jpg` | `kagit-karton` | Other carton | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/09/07/NCVLkVkn08Q3bM3sEKEOiUJ8jvbGag1KxuPg3UFp.jpeg |
| `kagit-karton-tc0479_1.jpg` | `kagit-karton` | Other carton | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/09/20/eSkr49ELHroS42V2mgHOJRpEn2pWzHHzNrzSQeX0.jpeg |
| `kagit-karton-tc0503_1.jpg` | `kagit-karton` | Paper cup | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/10/27/upVrsonKEnGuATDyWBax4uu9sqbPj29QVKGQqEKw.jpeg |
| `kagit-karton-tc0518_1.jpg` | `kagit-karton` | Other carton | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/09/24/sglIowaDHyetwZZjoYRB7moqR3zHhrBz5MGMx61m.jpeg |
| `kagit-karton-tc0521_1.jpg` | `kagit-karton` | Other carton | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/11/05/Keax3rWcOyeKELZxyZvdL4cgtYYf0qFkGuPgyzvk.jpeg |
| `kagit-karton-tc0754_1.jpg` | `kagit-karton` | Paper bag | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939449615.jpg |
| `kagit-karton-tc0787_1.jpg` | `kagit-karton` | Meal carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855757651.jpg |
| `kagit-karton-tc0820_1.jpg` | `kagit-karton` | Corrugated carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40889157373.jpg |
| `kagit-karton-tc0821_1.jpg` | `kagit-karton` | Corrugated carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40889158193.jpg |
| `kagit-karton-tc0823_1.jpg` | `kagit-karton` | Other carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066341784.jpg |
| `kagit-karton-tc0850_1.jpg` | `kagit-karton` | Normal paper | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/33978469938.jpg |
| `kagit-karton-tc0852_1.jpg` | `kagit-karton` | Paper bag | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855808451.jpg |
| `kagit-karton-tc0869_1.jpg` | `kagit-karton` | Other carton | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803646592.jpg |
| `kagit-karton-tc1199_1.jpg` | `kagit-karton` | Paper cup | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40889665973.jpg |
| `kagit-karton-tc1450_1.jpg` | `kagit-karton` | Corrugated carton | CC (TACO) | https://img.tacodataset.org/img/48661293747.jpg |
| `metal-tc0005_1.jpg` | `metal` | Food Can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/33978200068.jpg |
| `metal-tc0021_1.jpg` | `metal` | Food Can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855508711.jpg |
| `metal-tc0022_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066069044.jpg |
| `metal-tc0034_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939256875.jpg |
| `metal-tc0068_1.jpg` | `metal` | Food Can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939272735.jpg |
| `metal-tc0075_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40888909583.jpg |
| `metal-tc0098_1.jpg` | `metal` | Food Can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47066101834.jpg |
| `metal-tc0249_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/04/18/d5i1aibOuHTAsrPTMsOYCZrcHcIlyN62LijHu6a0.jpeg |
| `metal-tc0309_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/08/08/jC7mIEj0Q1TEXNHCXJahUqhIEqPjGwBpTmN5BsRK.jpeg |
| `metal-tc0319_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/04/13/656GdKw6pywKLWJTHhC7Jlk72f5ZH55u49M94NDA.jpeg |
| `metal-tc0324_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/04/13/JslvpcPtajXykA3fz6hs5592F2oqRyZ9cpLYeoas.jpeg |
| `metal-tc0354_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/08/28/zGSwGdiiq3gIybROf1HU71pBu6ry2VftipIDjzlO.jpeg |
| `metal-tc0377_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/07/13/6KznAc1i8oqtNsBhMt9jGaZstNw9LMjg73OV1ZIN.jpeg |
| `metal-tc0378_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/07/13/En9fAOM6gMuB2OdTQAZm1HrUlQjsfXzBEmXI2VZY.jpeg |
| `metal-tc0428_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/05/05/uDr6txuRRKBSV9UpZLP8ZdEHVPmHuxQ05Rsalb1u.jpeg |
| `metal-tc0438_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/05/05/KZmAacU0Ys2XPmG4IAzJFPDVwSBO95MkgvE2IKXi.jpeg |
| `metal-tc0446_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/04/17/V7S7kC38l2su711JnuA7ny903oROYMue4lR9aLdc.jpeg |
| `metal-tc0483_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/09/20/cHh1GNgWOouPPlPkGnA6WKqGruLShzjl9jnQYqRx.jpeg |
| `metal-tc0489_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/09/04/OQbTQ4L7ov6EgcOMOruR7kdodyjV9IN96EVSPzuH.jpeg |
| `metal-tc0495_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/10/20/UWaxrCrKikB1Xzt86AwAKcCJ0bFLV7OiffX9fSQm.jpeg |
| `metal-tc0525_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/12/02/lfkSqW2Rty5f3ClVo0gpzW3ktQdUeGhftSPjcA6a.jpeg |
| `metal-tc0537_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/700/HVABDNzfuiYXJWKiZuNaAHbOVruTlSIZkgE4NypW.jpeg |
| `metal-tc0548_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/700/k45jnW0YOJHY4sLyGsR7uXcSM2DDeYdY8iKkYNIb.jpeg |
| `metal-tc0570_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/700/GlZPJi0OK5hFWLsKGmsCU9T9eRp6FvvBl960Zgxy.jpeg |
| `metal-tc0580_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/764/2vvwiCyQbPf9mw08Zso64cprLCQQDvv01k7LHYt0.jpeg |
| `metal-tc0636_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/10/30/OMt9Imf1wcU4fAcLdzwojqxT1mEvFDBbqz2sHZ4O.jpeg |
| `metal-tc0666_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/10/27/xe9orYAnqEvy9AEUavMfYoxtT27PUWorV3Mnpmru.jpeg |
| `metal-tc0679_1.jpg` | `metal` | Drink can | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/09/26/SXSEeE3SX9446rtxa8xgI2DpCsMPbCyhwrqUBvEy.jpeg |
| `metal-tc0715_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40889054403.jpg |
| `metal-tc0818_1.jpg` | `metal` | Drink can | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/46939504865.jpg |
| `pet-tc0014_1.jpg` | `pet` | Other plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47803337932.jpg |
| `pet-tc0099_1.jpg` | `pet` | Other plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/40888924973.jpg |
| `pet-tc0222_1.jpg` | `pet` | Other plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/1048/YjUri6Yy6qV6JQuy7FSg4qJGfvjDBtYz6Ld0W1s6.jpeg |
| `pet-tc0235_1.jpg` | `pet` | Other plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/1043/GT9QQVorw1u1OkGEPJcZmM4ti3kp4hVYP8FMRB7e.jpeg |
| `pet-tc0237_1.jpg` | `pet` | Other plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/1043/LrnhyQKzpgHndB5I5XVTWh1t20cmsDkjhOShFWfQ.jpeg |
| `pet-tc0295_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/08/09/RpiPgVm4PukVyfLcpLegcgsHiVzyTYxYqUdOoord.jpeg |
| `pet-tc0313_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/08/08/vQjykKRIF1U4SCZJsQVCDS1DqNHIUTFCfO5yXADu.jpeg |
| `pet-tc0314_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/08/09/pmq4LPMp24sIDgDtHsT35ZBakjZSh7azbhePhuO6.jpeg |
| `pet-tc0380_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/07/13/JMk6XOQaECF6enF59z7cLFlhuedKzgucu0iw0kkJ.jpeg |
| `pet-tc0394_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/07/13/KEH02hdjJnGRgBkM12GkUwgDr4QE1m29hLAL178V.jpeg |
| `pet-tc0395_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/07/13/yPrzUi7fDe7YqBuzo4Xm7I2OajULEKn6rAuC5mXX.jpeg |
| `pet-tc0429_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/05/05/RLrzTqx0eGgZVQvaksvl84QuRR5vDF1bIX5j9jBE.jpeg |
| `pet-tc0443_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/05/05/Gb5sE4mb3DZWXHF5WGmY9mFadmwLx95UuZsLAngj.jpeg |
| `pet-tc0444_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2019/04/17/0fb36NSU5KbLHR2pGlVkzb3k5a87u7fzBGemYvNk.jpeg |
| `pet-tc0487_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/10/20/jBeYE4Wpn4QCr3ae93lPE3Zw4cep79bRZtyhcCf2.jpeg |
| `pet-tc0493_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/10/06/Kzj1YLhfJSJ3zA9gcIaowfQoqtseC9k4lSHJy7Ol.jpeg |
| `pet-tc0494_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/10/06/6pfV9U9ltKWx76dMSj0uopUQeb8XWs9jTE04DahQ.jpeg |
| `pet-tc0496_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/10/27/GLdhVMaaokyM8ASH1y4saegMggB5rApniT1o5AdY.jpeg |
| `pet-tc0507_1.jpg` | `pet` | Other plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/10/30/vkzRz14QkToDSyri2I1BfZqzakk5IErV24iYJheX.jpeg |
| `pet-tc0508_1.jpg` | `pet` | Other plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/09/03/NCDFL8tKGjwTwv4hwV7W76KTAtWWxs8vBxdC5NE1.jpeg |
| `pet-tc0514_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/09/10/Hvs8MNxDjBRH5NvKGAMyfWPXB03VswOBFccl8iER.jpeg |
| `pet-tc0516_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/09/21/4KrU8sgOlTWDdUxc6CrzHgdUEpcB5Rt2vAMpeXfm.jpeg |
| `pet-tc0520_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/11/05/KFuIhqKsf3Fn4ysIq1KdIrmeniG4PlkVLPiTv7Hg.jpeg |
| `pet-tc0524_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/12/02/8tNQ24xZJggwCpDLcUPf39Q4V9WSA72JILsRN1TV.jpeg |
| `pet-tc0538_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/700/My8Xh2NV2pGr0wTCZnobpYDZaIpiH2VPTmbyxLsU.jpeg |
| `pet-tc0650_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/10/30/TcZ0wQGfNnPAQPVz5ckhYjQ7Th7DNsWvAA7LOWNt.jpeg |
| `pet-tc0654_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/10/30/TDnMeqRXg7B4sayyCPdFhQWaHfHMsGtubhwUxq55.jpeg |
| `pet-tc0658_1.jpg` | `pet` | Clear plastic bottle | ODBL (c) OpenLitterMap & Contributors | https://olm-s3.s3.eu-west-1.amazonaws.com/2018/10/30/MYN6gB0AivkEk8Qg676qnsxS4V2nEDHGKW60OSxz.jpeg |
| `pet-tc0840_1.jpg` | `pet` | Other plastic bottle | TACO (CC BY 4.0 / arXiv:2003.06975) | https://img.tacodataset.org/img/47855803151.jpg |
| `pet-tc1307_1.jpg` | `pet` | Clear plastic bottle | CC (TACO) | https://img.tacodataset.org/img/31761220157.jpg |
