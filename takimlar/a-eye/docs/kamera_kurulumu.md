# Kamera (IMX708), Donanım ISP ve TIDL Çalıştırma Notları

Bu belge, Wasteye'nin **T3 Gemstone O1** kartında gerçek zamanlı (~30 FPS) ve kararlı çalışması için kamera ISP kurulumu ile TIDL 11.0 kritik kontrollerini özetler.

> `olcum/calistir.py --takim a-eye` ile yapılan değerlendirme için kamera bağlantısı gerekmez; yalnızca canlı uygulama (`src/canli.py`) kamera kullanır.

---

## 1. Raspberry Pi Camera Module 3 (Sony IMX708) ISP Kurulumu

Wasteye canlı sistemde kamera görüntüsünü CPU yerine doğrudan TI'ın donanım ISP'si (`tiovxisp`) ve donanım ölçekleyicisinden (`tiovxmultiscaler`) geçirerek `512×288` boyutunda alır:

```text
v4l2src (/dev/video-imx708-cam0, 1536×864 RGGB10 @ 60 FPS)
  → tiovxisp (dcc_viss.bin + dcc_2a.bin)
  → NV12 → videorate (30 FPS)
  → tiovxmultiscaler (512×288)
  → videoconvert (BGR) → appsink → OpenCV RGB → C7x TIDL
```

Kurulum kaynakları:
1. Resmî T3 [`camera-isp-sdk` IMX708 sensör tanımı](https://github.com/t3gemstone/camera-isp-sdk/tree/main/sensors/imx708) ve [O1 ISP kurulum belgesi](https://docs.t3gemstone.org/tr/boards/o1/isp/installation).
2. Geliştirme kartında kullanılan topluluk paketi: [`muozka/gemstone-o1-imx708`](https://github.com/muozka/gemstone-o1-imx708).

### Alternatif Girişler (ISP Gerekmeden)

`src/canli.py` aynı C7x modelini standart USB web kamerası ya da kayıtlı video dosyasıyla da çalıştırabilir:

```bash
# USB kamera (/dev/video0)
sudo su -c 'source /opt/t3-edgeai-env && python3 src/canli.py --model-dizini model --kaynak 0'

# Video dosyası (gerçek zaman hızında oynatır)
sudo su -c 'source /opt/t3-edgeai-env && python3 src/canli.py --model-dizini model --kaynak ornek.mp4'
```

---

## 2. T3-GEM-O1 Üzerinde TIDL 11.0 Kritik Kontrolleri

Yarışma forumunda da belgelenen (#984, #1068) üç kritik nokta Wasteye kodunda doğrudan ele alınmıştır:

1. **`sudo python3` ortam kaybı koruması:**
   - Doğrudan `sudo python3 ...` çağrıldığında `sudo` güvenlik gereği `LD_LIBRARY_PATH` ve `PYTHONPATH` değişkenlerini siler; `TIDLExecutionProvider` sessizce kaybolur.
   - Bu yüzden canlı uygulama mutlaka `sudo su` + `source /opt/t3-edgeai-env` (veya `sudo su -c 'source /opt/t3-edgeai-env && ...'`) ile başlatılır.
   - `src/cikarim.py`, `--saglayici tidl` istendiğinde sessizce CPU'ya düşmek yerine açık hata vererek yanlış ölçümü engeller.
2. **C7x Firmware Başlık Uyumu (`0x20250429`):**
   - Model `edgeai-tidl-tools` `11_00_06_00` ve `advanced_options:c7x_firmware_version = 11_00_00_00` ile derlenmiştir.
   - Karttaki 11.0 paketiyle uyum tek komutla doğrulanabilir:
     ```bash
     python3 -c "import struct; print(hex(struct.unpack('<I', open('model/artifacts/subgraph_0_tidl_net.bin','rb').read(4))[0]))"
     # Beklenen çıktı: 0x20250429
     ```
3. **TIOVX `DDR_SHARED_MEM` Temizliği ve Servis Çakışması:**
   - `Segmentor.kapat()` çıkışta `self.oturum = None; gc.collect()` çalıştırarak ardışık çalıştırmalarda paylaşımlı bellek sızıntısını önler.
   - `sistem/wasteye.service`, `Conflicts=kamera-sunucu.service` ve `KillSignal=SIGINT` ayarlarıyla kamerayı aynı anda iki sürecin açmasını ve TI ISP kilitlenmesini önler.
