# training/

Eğitim, ONNX'e dönüştürme ve TIDL derleme betikleri. Hepsi PC'de (WSL2 Ubuntu) çalışır; kartta yalnızca
`src/` kullanılır. Eğitim verisi repoda yok, `veri_indir.sh` ile indirilir.

| Betik | Ne yapar | Ortam |
|---|---|---|
| `pc_kurulum.sh` | İki sanal ortamı sabit sürümlerle kurar: `venv-egitim` (PyTorch, CUDA) ve `venv-tidl` (TI edgeai-tidl-tools 11_00_06_00, AM67A) | — |
| `veri_indir.sh` | VisA veri setini ve EfficientAD öğretmen ağırlıklarını indirir | — |
| `visa_hazirla.py` | VisA'nın resmî bölünmesiyle eğitim / doğrulama / test klasörlerini 256×256 hazırlar | venv-egitim |
| `ortak.py` | Model tanımları: EfficientAD-S, TIDL dostu otokodlayıcı, tek grafikte birleşik model | venv-egitim |
| `egit.py` | Öğrenci ve otokodlayıcıyı eğitir (`--ae tidl`; `--artirma`: küçük kayma/dönme/ölçek artırması), FP32 AUROC ölçer, `paket.pt` yazar | venv-egitim |
| `onnx_aktar.py` | Paketi tek bir ONNX grafiğine aktarır, TIDL uyumlu hale getirir, eşdeğerliği denetler | venv-egitim |
| `kart_uyumlu.py` | Kartın TIDL çalışma zamanında yanlış hesaplanan evrişimleri (adım 1, 4×4) birebir eşdeğer 5×5 biçimlere çevirir, çevrilemeyenleri CPU listesine ekler, CPU'da eşdeğerliği denetler | venv-tidl |
| `tidl_derle.py` | ONNX'i TIDL için derler (8/16 bit, CPU'ya bırakılacak katmanlar, C7x yazılım sürümü) ve PC öykünmesinde paralel ölçer | venv-tidl |
| `sadakat.py` | TIDL haritalarını FP32 haritalarıyla karşılaştırır (korelasyon, tavana dayanma) | venv-tidl |
| `metrik.py` | AUROC ve harita büyütme (yalnız numpy) | ikisi de |
| `gece.sh` | Uçtan uca zincir: veri → eğitim → ONNX → TIDL 8/16 bit → özet | — |
| `k5.sh` | Var olan bir ONNX'i 16 ve 8 bit derleyip ölçer, sadakat ölçütlerini çıkarır | — |
| `kategoriler.sh` | Başka VisA kategorilerini (ör. pcb2–4) aynı ayarlarla eğitir, 8 bit derler ve ölçer | — |
| `veri_topla.py` | Kamerayla kendi veri setimizi toplar: sağlam / hatalı (türüyle) kayıt, fareyle hata maskesi, kart numarası; protokol `VERI_TOPLAMA.md` | Windows ya da Linux, OpenCV |
| `kendi_hazirla.py` | Toplanan veriyi kart numarasına göre eğitim / doğrulama / test olarak ayırır (test kartları eğitime girmez), 256×256; `--dogrulama-kartlari` ile doğrulama ayrı bir karttan, `--yumusatma` ile küçültme öncesi yumuşatma | venv-egitim |
| `esik_hesapla.py` | Karar eşiğini yalnızca sağlam doğrulama görüntülerinden, TIDL yoluyla hesaplar (`model/esik.json`) | venv-tidl |

Teslim edilen model şu ayarlarla üretildi:

```bash
bash pc_kurulum.sh && bash veri_indir.sh
AE=tidl YALNIZ_EGITIM=1 bash gece.sh         # veri + eğitim + ONNX (~50 dk, RTX 4060 Laptop)
# Kart uyumlu dönüşüm + TIDL 8 bit (kalibrasyon 1 kare × 3 iterasyon, C7x yazılımı 11_00_00_00)
source ~/t3/venv-tidl/bin/activate
export TIDL_TOOLS_PATH=~/t3/edgeai-tidl-tools/tools/AM67A/tidl_tools LD_LIBRARY_PATH=$TIDL_TOOLS_PATH
C=~/t3/ciktilar/pcb1_tidl
python kart_uyumlu.py --onnx $C/model.onnx --cikti $C/kart/model.onnx \
    --cpu-katman "/Concat,/Add,/Add_1,/Mul,/toplayici/Conv"
python tidl_derle.py --onnx $C/kart/model.onnx --veri ~/t3/data/hazir/pcb1 --cikti $C/kart/tidl_8bit \
    --bit 8 --kalibrasyon 1 --iterasyon 3 --cpu-katman "$(cat $C/kart/cpu_katman.txt)"
python esik_hesapla.py --model $C/kart --veri ~/t3/data/hazir/pcb1
# $C/kart/{model.onnx, tidl_8bit/ (yalnız .bin ve .txt), esik.json} -> ../model/
```

`gece.sh` aynı zinciri uçtan uca çalıştırır (`05b_kart`, `06_tidl_8bit`). `k5.sh` ve `kategoriler.sh`
dönüşümsüz derler: sonuçları PC öykünmesinde geçerlidir, kartta doğru çalışmaz (bkz. ana README
"Kartta doğrulama").

**Neden `kart_uyumlu.py`:** PC öykünmesinde doğru çalışan derleme kartta görüntü AUROC 0.15 verdi.
Kartın TIDL çalışma zamanı (C7x yazılımı 11_00_00_00) adım 1 evrişimleri yalnızca tek çekirdekte ve
dolgu 0 ya da (k-1)/2 iken doğru hesaplıyor. Dönüştürülmüş modelde 1'den fazla kalibrasyon karesi
11_00_06_00 derleyicisini çökertiyor (segfault); 1 kare × 3 iterasyon başarımı düşürmedi.
