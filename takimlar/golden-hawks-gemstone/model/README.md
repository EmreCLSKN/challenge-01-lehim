# model/

`yolox-nano-lite-person-vehicle/`, EdgeAI-ModelMaker'ın derleme çıktısıdır ve kartta `/opt/model_zoo`
altındaki modellerle aynı yapıdadır. Tüm dosyalar repodadır (toplam ~16 MB); indirme gerekmez, bu yüzden
`indir.txt` yoktur.

| Dosya | İçerik |
|---|---|
| `model/model.onnx` | Eğitilmiş YOLOX-nano-lite (~2,24 M parametre), giriş `1×3×416×416` float, çıkış `dets (1×200×5)` ve `labels (1×200)` |
| `model/model.prototxt` | YOLOX kutu çözümleme ve NMS'nin TIDL'de çalışması için meta-mimari tanımı |
| `model/model_qparams.prototxt` | 8 bit niceleme (quantization) parametreleri |
| `artifacts/subgraph_0_tidl_net.bin`, `subgraph_0_tidl_io_1.bin` | C7x/MMA hızlandırıcısı için derlenmiş ağ |
| `artifacts/allowedNode.txt`, `onnxrtMetaData.txt` | Hangi ONNX düğümlerinin hızlandırıcıya verildiği (tek TIDL alt grafiği) |
| `artifacts/*.svg`, `*_netLog.txt`, `*layer_info.txt` | Derleme raporları: katman listesi, MAC sayısı, çalışma zamanı görselleştirmesi |
| `param.yaml` | Ön/son işleme ve oturum ayarları (`src/dedektor.py` bunları okur) |
| `dataset.yaml` | Sınıflar: `1 person`, `2 vehicle` |
| `config.yaml` | ModelMaker'ın yazdığı paket bilgisi |

`param.yaml` içindeki `/content/...` yolları derlemenin yapıldığı Colab ortamına aittir; çalışma
sırasında kullanılmaz. Kod yalnızca göreli `model_path` ve `artifacts_folder` alanlarını kullanır.
