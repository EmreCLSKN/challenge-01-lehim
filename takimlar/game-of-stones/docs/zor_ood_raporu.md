# Zor Örnek ve OOD Değerlendirme Raporu (`G-34` / `K-19`)

- **Sağlayıcı:** `CPUExecutionProvider` | **Sıcaklık (`T`):** `0.757` | **Enerji Eşiği:** `-1.0159`
- **Referans `val` enerji eşlemesi:** `val_logit_npz`
- **Not (`K-19` / `K-25`):** Tüm zor örnek ve OOD görselleri `test-seti/goruntuler/` dışındadır. Uzaktan/kendi O1 kartında `#31` sonrası nihai TIDL `esik.json` ile aynı betik yeniden çalıştırılarak son kart metrikleri güncellenebilir.

## 1. Zor Örnekler (`n = 40`, TACO kırık/küçük/uzak saha nesneleri)

| Metrik | Değer |
|---|---:|
| 4-Sınıf Top-1 Doğruluk (tümü) | **%60.00** |
| 4-Sınıf Makro-F1 (tümü) | **%58.17** |
| DOA / Mavi Kutu Karar Doğruluğu (2'li, eşiksiz) | **%72.50** |
| "Emin değilim" Red Oranı | %42.50 (17/40) |
| Kabul Edilenlerde 4-Sınıf Doğruluk | **%78.26** (23/40) |
| Kabul Edilenlerde DOA Doğruluğu | **%82.61** |
| Hata Ayırma AUROC (Enerji) | `0.8125` |

### Sınıf Bazlı Zor Örnek Dökümü

| Sınıf | Adet | Doğruluk | Red Oranı | Kabul Doğruluğu | Ort. Enerji |
|---|---:|---:|---:|---:|---:|
| `pet` | 10 | %90.00 | %30.00 | %100.00 | -1.6574 |
| `cam` | 10 | %30.00 | %70.00 | %66.67 | -0.8799 |
| `metal` | 10 | %50.00 | %40.00 | %50.00 | -1.0852 |
| `kagit-karton` | 10 | %70.00 | %30.00 | %85.71 | -2.331 |

### TACO Kategori Bazlı Zor Örnek Dökümü

| TACO Kategorisi | Adet | Doğruluk | Red Oranı | Kabul Doğruluğu |
|---|---:|---:|---:|---:|
| Clear plastic bottle | 10 | %90.00 | %30.00 | %100.00 |
| Drink can | 10 | %50.00 | %40.00 | %50.00 |
| Glass bottle | 8 | %37.50 | %62.50 | %66.67 |
| Other carton | 3 | %66.67 | %33.33 | %100.00 |
| Broken glass | 2 | %0.00 | %100.00 | - |
| Normal paper | 2 | %100.00 | %50.00 | %100.00 |
| Paper cup | 2 | %0.00 | %50.00 | %0.00 |
| Corrugated carton | 1 | %100.00 | %0.00 | %100.00 |
| Drink carton | 1 | %100.00 | %0.00 | %100.00 |
| Paper bag | 1 | %100.00 | %0.00 | %100.00 |

## 2. 4 Sınıf Dışı (OOD) Değerlendirme (`n = 197`)

| Grup | Adet | Red Oranı (`emin değilim`) | Yanlış DOA Kabulü | Yanlış Mavi Kutu | ID vs. OOD AUROC | Ort. Enerji |
|---|---:|---:|---:|---:|---:|---:|
| `ood_seti` | 60 | **%25.00** | %16.67 | %58.33 | `0.6688` | -1.7778 |
| `trashnet_ood` | 137 | **%37.96** | %16.79 | %45.26 | `0.7532` | -1.4518 |
| **Birleşik OOD** | **197** | **%34.01** | **%16.75** | %49.24 | **`0.7275`** | -1.5511 |

### TACO Saf OOD Kategori Dökümü (`ood_seti`)

| OOD Kategorisi | Adet | Red Oranı | Yanlış DOA Kabulü | En Sık Kabul Tahmini | Ort. Enerji |
|---|---:|---:|---:|---|---:|
| Crisp packet | 8 | %12.50 | %25.00 | `kagit-karton` | -1.9917 |
| Disposable plastic cup | 8 | %37.50 | %12.50 | `kagit-karton` | -1.2858 |
| Plastic straw | 8 | %25.00 | %0.00 | `kagit-karton` | -1.8851 |
| Single-use carrier bag | 8 | %25.00 | %12.50 | `kagit-karton` | -1.2838 |
| Styrofoam piece | 8 | %12.50 | %12.50 | `kagit-karton` | -2.6126 |
| Aluminium foil | 6 | %16.67 | %66.67 | `pet` | -1.5519 |
| Rope & strings | 6 | %33.33 | %0.00 | `kagit-karton` | -2.2552 |
| Foam cup | 3 | %66.67 | %0.00 | `kagit-karton` | -1.4713 |
| Food waste | 3 | %0.00 | %33.33 | `kagit-karton` | -1.7965 |
| Squeezable tube | 2 | %50.00 | %0.00 | `kagit-karton` | -0.7763 |

