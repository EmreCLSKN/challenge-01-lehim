# Zor Örnek ve OOD Değerlendirme Raporu (`G-34` / `K-19`)

- **Sağlayıcı:** `CPUExecutionProvider` | **Sıcaklık (`T`):** `0.782` | **Enerji Eşiği:** `-2.6968`
- **Referans `val` enerji eşlemesi:** `val_logit_npz`
- **Not (`K-19` / `K-25`):** Tüm zor örnek ve OOD görselleri `test-seti/goruntuler/` dışındadır. Uzaktan/kendi O1 kartında `#31` sonrası nihai TIDL `esik.json` ile aynı betik yeniden çalıştırılarak son kart metrikleri güncellenebilir.

## 2. 4 Sınıf Dışı (OOD) Değerlendirme (`n = 197`)

| Grup | Adet | Red Oranı (`emin değilim`) | Yanlış DOA Kabulü | Yanlış Mavi Kutu | ID vs. OOD AUROC | Ort. Enerji |
|---|---:|---:|---:|---:|---:|---:|
| `ood_seti` | 60 | **%90.00** | %5.00 | %5.00 | `0.9715` | -1.8135 |
| `trashnet_ood` | 137 | **%24.09** | %27.01 | %48.91 | `0.8182` | -3.3434 |
| **Birleşik OOD** | **197** | **%44.16** | **%20.30** | %35.53 | **`0.8649`** | -2.8775 |

### TACO Saf OOD Kategori Dökümü (`ood_seti`)

| OOD Kategorisi | Adet | Red Oranı | Yanlış DOA Kabulü | En Sık Kabul Tahmini | Ort. Enerji |
|---|---:|---:|---:|---|---:|
| Crisp packet | 8 | %100.00 | %0.00 | - | -1.827 |
| Disposable plastic cup | 8 | %87.50 | %12.50 | `cam` | -2.0473 |
| Plastic straw | 8 | %100.00 | %0.00 | - | -1.4671 |
| Single-use carrier bag | 8 | %100.00 | %0.00 | - | -1.248 |
| Styrofoam piece | 8 | %75.00 | %0.00 | `kagit-karton` | -2.1646 |
| Aluminium foil | 6 | %66.67 | %33.33 | `metal` | -2.2456 |
| Rope & strings | 6 | %100.00 | %0.00 | - | -1.4944 |
| Foam cup | 3 | %100.00 | %0.00 | - | -2.1412 |
| Food waste | 3 | %100.00 | %0.00 | - | -1.5377 |
| Squeezable tube | 2 | %50.00 | %0.00 | `kagit-karton` | -2.6517 |

