# training/

Eğitim, ONNX'e dönüştürme ve TIDL derleme betikleri. Hepsi PC'de (WSL2 Ubuntu) çalışır; kartta yalnızca
`src/` kullanılır. Eğitim verisi repoda yok, `veri_indir.sh` ile indirilir.

| Betik | Ne yapar | Ortam |
|---|---|---|
| `pc_kurulum.sh` | İki sanal ortamı sabit sürümlerle kurar: `venv-egitim` (PyTorch, CUDA) ve `venv-tidl` (TI edgeai-tidl-tools 11_00_06_00, AM67A) | — |
| `veri_indir.sh` | VisA veri setini ve EfficientAD öğretmen ağırlıklarını indirir | — |
| `visa_hazirla.py` | VisA'nın resmî bölünmesiyle eğitim / doğrulama / test klasörlerini 256×256 hazırlar | venv-egitim |
| `ortak.py` | Model tanımları: EfficientAD-S, TIDL dostu otokodlayıcı, tek grafikte birleşik model | venv-egitim |
| `egit.py` | Öğrenci ve otokodlayıcıyı eğitir (`--ae tidl`), FP32 AUROC ölçer, `paket.pt` yazar | venv-egitim |
| `onnx_aktar.py` | Paketi tek bir ONNX grafiğine aktarır, TIDL uyumlu hale getirir, eşdeğerliği denetler | venv-egitim |
| `tidl_derle.py` | ONNX'i TIDL için derler (8/16 bit, CPU'ya bırakılacak katmanlar) ve PC öykünmesinde paralel ölçer | venv-tidl |
| `sadakat.py` | TIDL haritalarını FP32 haritalarıyla karşılaştırır (korelasyon, tavana dayanma) | venv-tidl |
| `metrik.py` | AUROC ve harita büyütme (yalnız numpy) | ikisi de |
| `gece.sh` | Uçtan uca zincir: veri → eğitim → ONNX → TIDL 8/16 bit → özet | — |
| `k5.sh` | Var olan bir ONNX'i 16 ve 8 bit derleyip ölçer, sadakat ölçütlerini çıkarır | — |
| `kategoriler.sh` | Başka VisA kategorilerini (ör. pcb2–4) aynı ayarlarla eğitir, 8 bit derler ve ölçer | — |
| `esik_hesapla.py` | Karar eşiğini yalnızca sağlam doğrulama görüntülerinden, TIDL yoluyla hesaplar (`model/esik.json`) | venv-tidl |

Teslim edilen model şu ayarlarla üretildi:

```bash
bash pc_kurulum.sh && bash veri_indir.sh
AE=tidl YALNIZ_EGITIM=1 bash gece.sh         # veri + eğitim + ONNX (~50 dk, RTX 4060 Laptop)
CIKTI=~/t3/ciktilar/pcb1_tidl BITLER=8 EK=_skorarm KALIBRASYON=10 ITERASYON=3 \
  CPU_KATMAN="/Concat,/Add,/Add_1,/Mul,/toplayici/Conv" bash k5.sh ~/t3/ciktilar/pcb1_tidl/model.onnx
```
