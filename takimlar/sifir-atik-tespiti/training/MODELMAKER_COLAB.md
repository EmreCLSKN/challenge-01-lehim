# YOLOX-S-lite: ModelMaker ile eğitim ve TIDL derleme (Colab)

1. Veriyi COCO'ya çevir: `python yolo_to_coco.py --veri /content/veri --cikti /content/dataset` (4 sınıf için `--sinif-sayisi 4`)
2. ModelMaker kurulumu: Python 3.10 ortamı + `git clone --depth 1 -b r11.0 https://github.com/t3gemstone/edgeai-tensorlab.git`,
   `cd edgeai-tensorlab/edgeai-modelmaker && ./setup_gpu.sh`
3. `modelmaker_config.yaml` dosyasını kopyala, `./run_modelmaker.sh AM67A /content/modelmaker_config.yaml` ile çalıştır.
4. Çıktı (`data/projects/sifir_atik/run/<tarih>/yolox_s_lite/`): `training/` (ONNX), `compilation/` (artifacts). Bunlar karta kopyalanır.
