# Donanım ve canlı kullanım

Anten → RTL2832U tabanlı RTL-SDR → USB → T3 Gemstone O1 → terminalde kelime ve uyarı zamanı.

[Canlı alıcı](../src/dsp.py) varsayılan 1,024 MS/s IQ akışını seçilen frekansa göre merkeze kaydırır. NFM yolunda süzme ve örnek azaltma ile önce 256 kS/s, ardından 32 kS/s elde edilir. FM demodülasyonundan sonra 6–10 kHz gürültü gücü kapıyı kontrol eder (varsayılan eşik 0,4). Geri vurgu ve 300–3400 Hz ses süzgecinden sonra model için 16 kHz mono ses üretilir. WFM yayın yolunda demodülasyon 256 kS/s'de yapılır ve NFM gürültü kapısı kullanılmaz.

## Kartta çalıştırma

Komutları [takım klasöründe](../README.md) çalıştırın. TIDL için root yetkisi ve kartın Edge AI ortamı gerekir. Resmî ölçüm ortamı otomatik yükler. Elle çalıştırırken gerekirse önce `sudo -s`, ardından `source /opt/t3-edgeai-env` çalıştırın ve aynı kabukta aşağıdaki komutları `sudo` olmadan kullanın.

### Canlı RF

```bash
sudo apt install rtl-sdr
sudo python3 src/live.py --mode nfm --freq 446.00625 --display
sudo python3 src/live.py --mode wfm --freq 95.3 --display
```

Frekanslar MHz cinsinden örnektir. Yalnızca dinleme yetkiniz olan kanalları kullanın. `--center` alıcının merkezini, `--sample-rate` IQ örnek hızını, `--gain` kazancı, `--squelch` NFM kapısını değiştirir.

### Dosyadan IQ

```bash
sudo python3 src/live.py --mode nfm --freq 446.00625 --center 445.85625 --sample-rate 1024000 --file demo_nfm_cn20.cu8 --display
```

Bu örnekte giriş, sıralı işaretsiz 8 bit I ve Q örneklerinden oluşur. Frekans ve hız kaydın ayarlarıyla eşleşmelidir. Dosya depoya dahil değildir. Doğrudan dosya okuma gerçek zaman hızını garanti etmez. Demo düzeneğinde ayrı bir oynatıcı örnekleri kayıt hızında `--file /dev/stdin` üzerinden besler. Alarmdaki `+t`, girişin başından pencerenin sonuna kadar geçen süredir.

### Mikrofon ve ham ses

```bash
sudo apt install alsa-utils
python3 src/live.py --list-devices
sudo python3 src/live.py --input mic --mic-rate 16000 --display
sudo python3 src/live.py --input mic --channel-sim nfm --cn 12 --display
sudo python3 src/live.py --input stdin --display < ses.s16le
```

Mikrofon için ALSA `arecord` gerekir. `--audio-device` aygıtı seçer. Mikrofon hızı 16 kHz'in pozitif katı olmalıdır. Standart giriş başlıksız 16 kHz mono s16le bekler. `--energy-gate` ses seviyesine göre kapı uygular. `--channel-sim nfm` ve `--channel-sim wfm` ses girişinde yazılımsal kanal benzetimidir.

## Alarm ve değerlendirme

`--sensitive` hassas modu, `--verbose` pencere dökümünü, `--bell` terminal zilini açar. `--led AD` yazılabilir bir kart LED'ini yaklaşık bir saniye yakar. `MIPI_SWITCH_*` girişlerini kullanmayın. Varsayılan olarak ses kaydedilmez. `--alarm-record`, `--record-seconds` ve `--full-record` seçeneklerini yalnızca izinli kayıtlarla kullanın. Tüm seçenekler için `python3 src/live.py --help` çalıştırın.

```bash
sudo bash degerlendir.sh
sudo bash degerlendir.sh --sensitive
bash degerlendir.sh --cpu
```

Elle çalıştırmada çıktılar varsayılan olarak `cikti/` altına yazılır. Her çalıştırma aynı adlı sonuçların üzerine yazar. Bilgisayarda CPU karşılaştırması için ayrı bir ortamda `pip install numpy onnxruntime` yeterlidir. Kartta TI paketini koruyun. TIDL sağlayıcısı veya derleme dosyaları yoksa uygulama CPU'ya geçebilir.
