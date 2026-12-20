# training/

Eğitim bilgisayarda yapılır (`torch`, `torchvision`, `pyarrow`, `opencv-python`, `onnx`, `onnxruntime`). Kartta bu adımların hiçbiri gerekmez. Komutlar takım klasöründen çalıştırılır.

1. [FoodSeg103](https://huggingface.co/datasets/EduardoPacheco/FoodSeg103) parquet dosyalarını indirip hazırlayın. `<veri>/foodseg` ve `<veri>/parcalar` oluşur.
   ```bash
   python training/foodseg_hazirla.py --parquet <parquet-klasoru> --cikti <veri>
   ```
2. Sentetik tepsileri üretin.
   ```bash
   python training/sentetik_tepsi.py --parcalar <veri>/parcalar --cikti <sentetik> --adet 6000
   ```
3. Eğitin. İnce ayar için komuta `--devam <agirlik.pt> --adim 2500 --lr 2e-4` eklenir.
   ```bash
   python training/egit.py --sentetik <sentetik> --foodseg <veri>/foodseg --cikti <egitim> --adim 6000
   ```
4. ONNX'e çevirin.
   ```bash
   python training/onnx_aktar.py --agirlik <egitim>/en_iyi.pt --cikti model
   ```
5. TIDL ile derleyin (aşağıdaki ortamda).
   ```bash
   export TIDL_TOOLS_PATH=<tidl_tools> LD_LIBRARY_PATH=<tidl_tools>
   python3 training/tidl_derle.py --model-dizini model --kalibrasyon <egitim-goruntuleri>
   ```

## TIDL derleme ortamı

- x86-64 Ubuntu 22.04 (Windows'ta WSL olur). TI araçları kartta çalışmaz.
- TI [edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools) 11.0, `SOC=am67a`, araç sürümü 11_00_06_00.
- Kalibrasyon görüntüleri eğitim verisinden seçilir, `test-seti/` kullanılmaz.
