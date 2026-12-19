# model/

Model dosyaları repoda değildir. `indir.txt`'deki tek arşiv HuggingFace'ten indirilir, SHA256 özeti doğrulanır ve `kurulum.sh` onu `model/canli/` altına açar.

| Yol (kurulumdan sonra) | İçerik |
|---|---|
| `canli/336x336/zincir.json` | Parçaların sırası, girişler, sınıflar, eşik |
| `canli/336x336/zincir_yedek.json` | Yedek (sıralı) motorun yerleşimi |
| `canli/336x336/*.npz` | Konum tabloları, metin gömülümleri, çözücünün sabitleri |
| `canli/ortak/*`, `canli/336x336/*` | TIDL 11_00_00_00 ile derlenmiş 44 parça: `bas`, `k00`-`k21` görüntü kodlayıcı, `son`, `d*` DETR kodlayıcı, `c*` sorgu çözücü |

**Lisans:** Dosyalar Meta'nın SAM3 ağırlıklarından türetilmiştir ve [SAM License](SAM_LICENSE.txt) koşullarına tabidir (repodaki MIT lisansına değil). Lisans metni arşivin içinde de vardır.

Parçalar yalnız TIDL 11.0.0 (t3-gem-o1-edgeai 11.0) ile çalışır.
