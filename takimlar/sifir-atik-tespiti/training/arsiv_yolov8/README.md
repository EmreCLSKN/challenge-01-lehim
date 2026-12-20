# Eğitim ve TIDL Derleme Notu

0. Veri: `python veri_hazirla.py --cikti /content/veri --test-seti /content/test-seti` (TACO, CC BY 4.0) `data.yaml` ve `test-seti/` üretir; `test-seti/` içeriğini repoya kopyalayın.
1. `data.yaml` hazır değilse hazırlayın; 5 sınıf sırası: plastik, kagit, cam, metal, organik.
2. Colab'da GPU'yu açın ve `pip install ultralytics onnx onnxsim onnxslim` komutunu çalıştırın.
3. `python egit_colab.py --data data.yaml --epochs 100` ile eğitin; betik mAP@0.5 değerini yazdırır.
4. Aynı komut sonunda `model/sifir_atik_320.onnx` dosyasını (opset 11, simplify) üretir.
5. SiLU yerine ReLU denemek için `egit_colab.py` içindeki `Conv.default_act` satırının yorumunu kaldırın.
6. PC'de SDK 11.0 ortamını (`TIDL_TOOLS_PATH` ayarlı) etkinleştirin.
7. 20-100 adet kalibrasyon görüntüsünü `kalibrasyon/` klasörüne koyun (eğitim dışı örnekler).
8. `python tidl_derle.py --model model/sifir_atik_320.onnx --kalibrasyon-klasor kalibrasyon/ --artifacts artifacts/` komutunu çalıştırın.
9. `DOĞRULA:` ile işaretli provider seçeneklerini SDK örnekleriyle karşılaştırın, sonra derleme raporunu okuyun.
10. `artifacts/` çıktısındaki alt graf bilgisini README ana dosyasındaki "Model" bölümüne işleyin.
