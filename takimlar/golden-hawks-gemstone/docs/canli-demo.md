# Canlı demo: kurulum, çalıştırma ve sorun giderme

Canlı insan ve araç tespiti (T3 Gemstone O1 + Raspberry Pi Camera V2). Kart USB-C ile bilgisayara
bağlıdır; bilgisayar karta hem güç verir hem de USB ağı (`192.168.7.2`) üzerinden görüntüyü alır.
Kartta `t3-gem-o1-edgeai` paketi kurulu olmalıdır. Bilgisayar şarja takılı olsun: kart gücünü ondan alır.

## Kamera kablosunu takmak

1. Kart **kapalı** olsun: kartta `sudo poweroff`, sonra USB-C'yi çıkarın.
2. Kablo "Camera Cable Standard-Mini" olmalı ("Display Cable" değil).
3. İnce uç kartın **J11** soketine (Ethernet'e uzak olan, CSI0). Bakır uçlar soketin beyaz kısmına baksın.
   Kilidi iki yandan eşit kapatın.
4. Geniş uç kameraya; bakır uçlar kameranın devre kartına baksın.
5. Kameradaki küçük sensör konnektörüne bastırın. Kabloyu kıvırmayın.
6. USB-C'yi takın, 2 dakika bekleyin.

## Yol A: tek komutla, Mac'te http://localhost:8000 (önerilen)

Takım klasöründe (`takimlar/golden-hawks-gemstone/`) Terminal'de:

```bash
bash mac-izle.sh --kaydet
```

Ne yapar:

- Klasörü karta gönderir (`~/deprem-canli`, SSH şifresi bir kez sorulur),
- kartta kamerayı hazırlar ve modeli başlatır (sudo şifresi sorulabilir),
- 15 sn sonra tarayıcıda `http://localhost:8000` adresini açar. İlk kare 30-60 sn sürebilir; sayfa
  boş kalırsa biraz bekleyip yenileyin.

Durdurmak: aynı Terminal'de **Ctrl+C (bir kez)**. Kayıtlar otomatik olarak `kayitlar-karttan/`
klasörüne iner. Sadece izlemek için (kayıtsız): `bash mac-izle.sh`

## Yol B: elle

```bash
# Bilgisayarda
ssh -L 8000:localhost:8000 gemstone@192.168.7.2
# Kartta
cd ~/deprem-canli
sudo ./calistir.sh --kaydet
# Bilgisayarın tarayıcısında: http://localhost:8000  (ya da http://192.168.7.2:8000)
```

## İnternet paylaşımı (SOS ağı)

Model bir insan görünce Wi-Fi erişim noktası (`ACIL_SOS`) açılır ve 5 dakika boyunca **kesintisiz**
açık kalır; model kişiyi sonraki karelerde kaçırsa da süre işler. Süre dolunca kamerada insan varsa
yeni 5 dakika hemen başlar; yoksa erişim noktası kapanır ve bir sonraki insan görülünce yeniden açılır.

Ekranda:

| Görünüm | Anlamı |
|---|---|
| Yeşil çerçeve + Wi-Fi simgesi | internet paylaşılan insan |
| Mavi çerçeve | araç |
| Sol üstte `Wi-Fi AP ACIL_SOS: ACIK (gercek\|simulasyon)` | erişim noktasının durumu |

Kartta `wlan0` yoksa (Wi-Fi sürücüsü yüklü değilse) erişim noktası **simüle edilir** ve ekranda
`simulasyon` yazar; `wlan0` varsa `nmcli` ile gerçekten açılır.

## Güneş altında (çatı) parlaklık

Görüntü beyaza patlıyor ya da mora dönüyorsa otomatik pozlama yetmiyor demektir. Elle pozlamayla başlatın:

```bash
bash mac-izle.sh --kaydet --pozlama 150
```

Tarayıcıda görüntünün altında iki kaydırma çubuğu çıkar:

- **Pozlama süresi:** düşürdükçe görüntü kararır (güneşli açık hava ~50-300, iç ortam ~1000-1700).
- **Kazanç (ISO):** güneş altında en düşükte (0) bırakın; yükseltmek gürültü ekler.

Doğru değeri bulunca bir sonraki çalıştırmada doğrudan o değerle başlatın: `--pozlama 120 --kazanc 0`.

## Seçenekler (iki yolda da aynı)

| Seçenek | Açıklama |
|---|---|
| `--kaydet` | kutulu görüntüyü `kayitlar/` klasörüne MP4 olarak kaydet |
| `--kaydet video.mp4` | belirli bir dosyaya kaydet |
| `--ham-kaydet 2` | 2 sn'de bir kutusuz (ham) kareyi `kayitlar/ham-<tarih>/` altına JPEG olarak kaydet (test seti için) |
| `--pozlama 150` | elle pozlama (güneş altında); verilmezse otomatik |
| `--kazanc 0` | elle analog kazanç (ISO), `--pozlama` ile birlikte |
| `--paylasim-suresi 60` | erişim noktasının kesintisiz açık kalacağı süre, saniye (varsayılan 300 = 5 dk) |
| `--ssid ACIL_SOS` | erişim noktasının adı |
| `--sifre ...` | erişim noktasının şifresi (en az 8 karakter); verilmezse NetworkManager rastgele üretir, açılışta ve ekranda gösterilir |
| `--esik 0.3` | daha düşük güvenli tespitleri de göster (varsayılan 0.4) |
| `--hizlandirici cpu` | modeli yalnızca CPU'da çalıştır (karşılaştırma için) |
| `--genislik 640 --yukseklik 480` | kameradan alınan görüntü boyutu (varsayılan 1280x720) |
| `--kaynak 3` | CSI kamera yerine USB kamera (`/dev/video3` gibi). Bu kartta `/dev/video0` ve `/dev/video1` kamera **değil**. |

İlk satırda `çalıştıran: TIDLExecutionProvider` yazmalı (model hızlandırıcıda).

## Sorun çıkarsa

| Mesaj | Çözüm |
|---|---|
| `Kamera (IMX219) cevap vermiyor` | yukarıdaki kablo adımlarını uygulayın, kartı yeniden başlatın |
| `IPC: ERROR ... IPC init failed` | kartı yeniden başlatın: `sudo reboot` |
| `Eski kopya 20 sn'de kapanmadı` | kartı yeniden başlatın: `sudo reboot` |
| Mac'te `8000 portu dolu` | `PORT=8001 bash mac-izle.sh` (adres: `http://localhost:8001`) |

**Asla `kill -9` ya da Ctrl+Z kullanmayın:** hızlandırıcı yarım açık kalır ve kart yeniden
başlatılmadan model açılmaz. Durdurmak için Ctrl+C yeterli.
