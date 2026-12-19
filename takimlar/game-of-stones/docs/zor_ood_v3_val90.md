# Zor Örnek ve OOD Değerlendirme Raporu (`G-34` / `K-19`)

- **Sağlayıcı:** `CPUExecutionProvider` | **Sıcaklık (`T`):** `0.782` | **Enerji Eşiği:** `-3.0593`
- **Referans `val` enerji eşlemesi:** `val_logit_npz`
- **Not (`K-19` / `K-25`):** Tüm zor örnek ve OOD görselleri `test-seti/goruntuler/` dışındadır. Uzaktan/kendi O1 kartında `#31` sonrası nihai TIDL `esik.json` ile aynı betik yeniden çalıştırılarak son kart metrikleri güncellenebilir.

## 1. Zor Örnekler (`n = 40`, TACO kırık/küçük/uzak saha nesneleri)

| Metrik | Değer |
|---|---:|
| 4-Sınıf Top-1 Doğruluk (tümü) | **%62.50** |
| 4-Sınıf Makro-F1 (tümü) | **%61.57** |
| DOA / Mavi Kutu Karar Doğruluğu (2'li, eşiksiz) | **%80.00** |
| "Emin değilim" Red Oranı | %62.50 (25/40) |
| Kabul Edilenlerde 4-Sınıf Doğruluk | **%93.33** (15/40) |
| Kabul Edilenlerde DOA Doğruluğu | **%93.33** |
| Hata Ayırma AUROC (Enerji) | `0.8613` |

### Sınıf Bazlı Zor Örnek Dökümü

| Sınıf | Adet | Doğruluk | Red Oranı | Kabul Doğruluğu | Ort. Enerji |
|---|---:|---:|---:|---:|---:|
| `pet` | 10 | %100.00 | %40.00 | %100.00 | -3.1811 |
| `cam` | 10 | %50.00 | %60.00 | %100.00 | -2.6913 |
| `metal` | 10 | %50.00 | %90.00 | %100.00 | -2.2345 |
| `kagit-karton` | 10 | %50.00 | %60.00 | %75.00 | -2.902 |

### TACO Kategori Bazlı Zor Örnek Dökümü

| TACO Kategorisi | Adet | Doğruluk | Red Oranı | Kabul Doğruluğu |
|---|---:|---:|---:|---:|
| Clear plastic bottle | 10 | %100.00 | %40.00 | %100.00 |
| Drink can | 10 | %50.00 | %90.00 | %100.00 |
| Glass bottle | 8 | %62.50 | %50.00 | %100.00 |
| Other carton | 3 | %66.67 | %66.67 | %100.00 |
| Broken glass | 2 | %0.00 | %100.00 | - |
| Normal paper | 2 | %0.00 | %100.00 | - |
| Paper cup | 2 | %0.00 | %50.00 | %0.00 |
| Corrugated carton | 1 | %100.00 | %0.00 | %100.00 |
| Drink carton | 1 | %100.00 | %0.00 | %100.00 |
| Paper bag | 1 | %100.00 | %100.00 | - |

## 2. 4 Sınıf Dışı (OOD) Değerlendirme (`n = 197`)

| Grup | Adet | Red Oranı (`emin değilim`) | Yanlış DOA Kabulü | Yanlış Mavi Kutu | ID vs. OOD AUROC | Ort. Enerji |
|---|---:|---:|---:|---:|---:|---:|
| `ood_seti` | 60 | **%91.67** | %3.33 | %5.00 | `0.9711` | -1.8135 |
| `trashnet_ood` | 137 | **%41.61** | %19.71 | %38.69 | `0.8155` | -3.3434 |
| **Birleşik OOD** | **197** | **%56.85** | **%14.72** | %28.43 | **`0.8629`** | -2.8775 |

### TACO Saf OOD Kategori Dökümü (`ood_seti`)

| OOD Kategorisi | Adet | Red Oranı | Yanlış DOA Kabulü | En Sık Kabul Tahmini | Ort. Enerji |
|---|---:|---:|---:|---|---:|
| Crisp packet | 8 | %100.00 | %0.00 | - | -1.827 |
| Disposable plastic cup | 8 | %87.50 | %12.50 | `cam` | -2.0473 |
| Plastic straw | 8 | %100.00 | %0.00 | - | -1.4671 |
| Single-use carrier bag | 8 | %100.00 | %0.00 | - | -1.248 |
| Styrofoam piece | 8 | %75.00 | %0.00 | `kagit-karton` | -2.1646 |
| Aluminium foil | 6 | %83.33 | %16.67 | `metal` | -2.2456 |
| Rope & strings | 6 | %100.00 | %0.00 | - | -1.4944 |
| Foam cup | 3 | %100.00 | %0.00 | - | -2.1412 |
| Food waste | 3 | %100.00 | %0.00 | - | -1.5377 |
| Squeezable tube | 2 | %50.00 | %0.00 | `kagit-karton` | -2.6517 |

