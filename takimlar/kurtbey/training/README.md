# Veri üretimi, eğitim ve derleme

Tüm adımlar PC'de çalışır, kart gerekmez. Kartta yalnızca derlenmiş model çalışır (bkz. ana README).

## 1. Simülasyonla veri üretimi (Ubuntu 24.04 + Gazebo Harmonic)

```bash
sudo apt install gz-harmonic python3-gz-transport13 python3-gz-msgs10 python3-pil
cd training/sim
bash tam_veri_paralel.sh          # 120 eğitim odası x 30 kare + 50 test odası x 9 kare
python3 kutu_ciz.py --veri ~/t3/veri/egitim --cikti kontrol.jpg --adet 12   # gözle kontrol
```

- `ev_dunyasi.py`: Verilen tohumla rastgele bir oda (SDF) üretir: boyut, renkler, ışık, mobilya, 1-2 vana, 1-2 pencere+perde, 1-2 lamba. Durumlar (açık/kapalı) rastgeledir.
- `veri_uret.py`: Gazebo'yu ekransız başlatır, kamerayı drone'un uçabileceği noktalara taşır (vanalara yakından, lamba ve perdelere farklı açılardan bakar), görüntüyle `boundingbox_camera` kutularını zaman damgasıyla eşler ve YOLO biçiminde yazar.
- Eğitim odaları 0-119, test odaları 10000-10049, demo odaları 20001-20004 tohumlarıyla üretilir. Böylece kümeler birbirine karışmaz.

### Dokulu odalar (2. veri turu)

İlk model, dokulu ve eşyalı bir "vitrin evinde" (`sim/vitrin_evi.py`) dikey çizgili duvar kâğıdını ve mutfak fayansını "perde kapalı" sandı. Bu yüzden ikinci veri turunda odalara gerçekçi dokular ve etiketsiz yanıltıcı eşyalar eklendi:

```bash
python3 veri_uret.py --dokulu --cikti ~/t3/veri/dokulu_egitim --oda-baslangic 30000 --oda-sayisi 100 --kare 24 --onek degitim
python3 veri_uret.py --dokulu --cikti ~/t3/veri/dokulu_test   --oda-baslangic 40000 --oda-sayisi 30  --kare 9  --onek dtest
```

- `dokular.py`: Parke, fayans, tek ve iki renkli çizgili duvar kâğıdı, motifli kâğıt, halı, ahşap, kumaş ve tablo dokularını numpy ile üretir (internetten doku indirilmez).
- `ev_dunyasi.py --dokulu`: Duvar ve zemine rastgele doku verir; etiketli nesnelerden uzak duvar parçalarına kitaplık, mutfak tezgâhı + fayans, radyatör, tablo, saksı bitkisi, TV ünitesi, halı ve kumaş koltuk ekler. Eğitim odaları 30000–30099, test odaları 40000–40029 tohumlarıyla üretilir.
### Zor örnekler (3. veri turu)

İkinci turdan sonra vitrin evinde kalan hatalar: lambanın yanındaki saksı bitkisi "ışık kapalı", yastıklı koltuk "perde açık", vananın arkasındaki mutfak fayansı "perde kapalı" sanılıyordu. Üçüncü turda bu eşyalar etiketli nesnelerin hemen yanına konuldu:

```bash
python3 veri_uret.py --bitkili --cikti ~/t3/veri/bitkili_egitim --oda-baslangic 31000 --oda-sayisi 40 --kare 24 --onek begitim
python3 veri_uret.py --bitkili --cikti ~/t3/veri/bitkili_test   --oda-baslangic 41000 --oda-sayisi 15 --kare 9  --onek btest
python3 veri_uret.py --zor     --cikti ~/t3/veri/zor_egitim     --oda-baslangic 32000 --oda-sayisi 80 --kare 24 --onek zegitim
python3 veri_uret.py --zor     --cikti ~/t3/veri/zor_test       --oda-baslangic 42000 --oda-sayisi 15 --kare 9  --onek ztest
```

- `ev_dunyasi.py --bitkili`: `--dokulu`ya ek olarak lambaların yanına saksı bitkisi ve lambaya benzeyen eşyalar (portmanto, vazo, süs) koyar.
- `ev_dunyasi.py --zor`: `--bitkili`ye ek olarak vanaların arkasına fayans paneli (bazen altında tezgâh ve dolap) ve odaya 1–2 yastıklı kumaş koltuk koyar; yastıkların çoğu perde kumaşına benzeyen açık renklerdedir.
- Eğitim: `zor_ince_ayar.py` (2. turun modelinden, tüm veriyle 12 epoch, 2e-4'ten 1e-5'e kosinüs). Yalnız bitkili odalarla yapılan 4 epoch'luk ara deneme vitrin evinde kötüleştiği için kullanılmadı.

- `vitrin_evi.py`: Demo için elle tasarlanmış salon + mutfak; altı sınıfın hepsi aynı odadadır. Eğitimde ve testte kullanılmaz. PX4 uçuşu: `DUNYA=vitrin_evi.py bash sim/px4/px4_ev_ucus.sh 0 <cikti>`.

## 2. COCO biçimine çevirme

```bash
python3 training/yolo_to_coco.py --veri ~/t3/veri/egitim --cikti ~/t3/veri/ev_durum_coco
```

## 3. Eğitim + TIDL derleme (Ubuntu 22.04, T3 edgeai-tensorlab)

```bash
git clone https://github.com/t3gemstone/edgeai-tensorlab
cd edgeai-tensorlab
python3.10 -m venv ../venv-edgeai && source ../venv-edgeai/bin/activate
TIDL_TOOLS_VERSION=11.0 ./setup_cpu.sh
cd edgeai-benchmark && TIDL_TOOLS_VERSION=11.0 download-tidl-tools && cd ..
# ÖNEMLİ: download-tidl-tools 11.00.08.00 araçlarını indirir, ama referans kartın C7x yazılımı
# 11_00_00_00'dır ve yeni araçlarla derlenen model kartta "Node kernel init failed" ile yüklenmez.
# Bu yüzden araçlar kartla aynı sürümle değiştirildi (eskisi yedeklenir):
P=tools/tidl_tools_package/AM67A
mv $P/tidl_tools $P/tidl_tools_11_00_08_00
curl -L https://software-dl.ti.com/jacinto7/esd/tidl-tools/11_00_00_00/TIDL_TOOLS/AM67A/tidl_tools.tar.gz | tar xz -C $P
cp $P/tidl_tools_11_00_08_00/version.yaml $P/tidl_tools/ && sed -i "s/release_id: .*/release_id: '11_00_00_00'/" $P/tidl_tools/version.yaml
# Not: download-tidl-tools standart onnxruntime'ı kaldıramazsa:
#   pip uninstall -y onnxruntime && pip install --force-reinstall --no-deps <onnxruntime_tidl-1.15.0 whl adresi>
cd edgeai-modelmaker
TIDL_TOOLS_VERSION=11.0 ./run_modelmaker.sh AM67A <repo>/takimlar/kurtbey/training/config_ev_durum.yaml
```

Çıktı: `data/projects/ev_durum/run/ev_durum/yolox_nano_lite/compilation/.../` altında ONNX model, `param.yaml` ve TIDL artefaktları. Bu klasör `model/` altına kopyalanır.

## 4. PX4 ile otonom uçuş simülasyonu (demo kareleri)

```bash
# Gerekenler: PX4-Autopilot (make px4_sitl_default), MAVSDK-Python (mavsdk<4)
bash training/sim/px4/px4_ev_ucus.sh 20001 ~/t3/veri/px4_ucus/oda_20001   # tek oda
bash training/sim/px4/demo_ucuslari.sh                                     # 4 oda + demo klasörü
```

- `modeller/x500_ev`: PX4 x500 gövdesine öne bakan, 15° aşağı eğik kamera eklenmiş drone modeli.
- `px4/ucus.py`: MAVSDK ile offboard konum kontrolü. Şarj istasyonundan kalkar, her nesnenin önüne gidip ona döner ve bekler, istasyona dönüp iner.
- `px4/kaydedici.py`: Drone kamerası, yer gerçeği kutuları ve drone'u dışarıdan izleyen takip kamerasını kaydeder.
- `px4/demo_hazirla.py`: Kayıtlardan yerde bekleme kısımlarını kesip tek bir demo klasörü oluşturur.

## Kesilen eğitime devam ve yalnızca derleme

Bizim eğitimimiz 24. epoch'ta bellek yetersizliğinden (WSL, 7,6 GB) kesildi. mmengine'in `--resume` seçeneği öğrenme oranı planını yanlış yükledi (lr 6e-4 yerine 2e-6), bu yüzden kalan 16 epoch, 24. epoch ağırlıklarından ayrı bir yapılandırmayla eğitildi: `devam_egitimi.py` (kosinüs 6e-4 → 1e-4, 11 epoch; ardından 5 epoch sabit 1e-4; mozaik/mixup kapalı; veri yükleyici işçi sayısı 2).

```bash
cd edgeai-tensorlab/edgeai-mmdetection
CUDA_VISIBLE_DEVICES=-1 python3 tools/train.py <calisma>/devam_egitimi.py   # sonunda model.onnx + model.prototxt yazar
```

Ardından `model.onnx` ve `model.prototxt`, modelmaker'ın `training/` klasörüne kopyalanıp `config_derleme.yaml` (eğitim kapalı, derleme açık) ile yalnızca TIDL derlemesi çalıştırıldı:

```bash
TIDL_TOOLS_VERSION=11.0 ./run_modelmaker.sh AM67A config_derleme.yaml
```

Derleme günlüğündeki sürüm tablosunda `TIDL Tools Version` ve `C7x Firmware Version` satırlarının ikisi de `11_00_00_00` olmalıdır. Kartta `onnxruntime` hızlandırıcıyı başlatamazsa sessizce CPU'ya düşer; `src/cikarim.py` bu durumda `cihaz` alanına "CPU (TIDL baslatilamadi)" yazar.
