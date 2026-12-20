# WireGuardia: Uç Cihazda Ağ Saldırı Tespit Sistemi

T3-GEM-O1 bir Wi-Fi erişim noktası olarak çalışır, bağlı istemcilerin tüm trafiğini kendi üzerinden yönlendirir ve kaynak IP başına 1 saniyelik trafik özniteliklerinden oluşan 10 saniyelik dizileri C7x/MMA hızlandırıcısında çalışan bir 1B CNN ile sınıflandırır. Port taramalarını, SYN/UDP/ICMP sel (flood) saldırılarını ve kaba kuvvet (brute force) denemelerini canlı olarak tespit eder; sonuçlar kartın kendi web panelinden izlenir.

## Problem ve Kullanım Senaryosu

Ev, küçük ofis ve laboratuvar ağları saldırı tespiti için genellikle ya pahalı kurumsal cihazlara ya da trafiği dışarıya yansıtan bulut servislerine dayanır. Trafiği dışarı göndermek gizlilik sorunları doğurur, sürekli bant genişliği tüketir ve internet bağlantısı koptuğunda ağı korumasız bırakır. Bu projede tespitin tamamı kart üzerinde çalışır:

- Kart, kablolu Ethernet portu internete çıkış (uplink) olarak kalırken Wi-Fi erişim noktası (AP) olarak çalışır. Hem internete giden trafik hem de cihazlar arası trafik karttan geçer; switch mirror/SPAN portuna gerek yoktur.
- Yalnızca paket başlıkları (ilk 128 bayt) okunur. Paket içerikleri (payload) asla saklanmaz ve cihaz dışına gönderilmez. Web paneli, kartın kendi HTTP sunucusu tarafından parola korumalı olarak sunulur.
- Her saniye, aktif her kaynak IP için bir karar üretilir. Saldırı başladıktan birkaç saniye içinde panelde uyarı görünür.
- Model C7x/MMA hızlandırıcısında çalıştığı için ARM çekirdekleri paket yakalama ve öznitelik çıkarımı için boş kalır. İnternet bağlantısı olmasa da tespit devam eder.

Tespit edilen sınıflar: `normal`, `port_scan` (dikey/yatay; SYN, TCP connect, UDP, FIN/NULL/XMAS/ACK bayrak taramaları, yavaş taramalar ve yerel ARP ile cihaz keşfi), `syn_flood`, `udp_flood`, `icmp_flood`, `brute_force` (aynı servise art arda hızlı kısa oturumlar, parola deneme örüntüsü).

Kararlar **kaynak IP başına** verilir: saldırıya yanıt veren kurban cihaz (ör. SYN-ACK/RST, echo reply veya ICMP unreachable gönderen) saldırgan olarak işaretlenmez.

## Donanım Kurulumu

- **Kart:** T3-GEM-O1 (TI AM67A/J722S): 4x Cortex-A53, 2x C7x DSP + MMA, 4 GB RAM.
- **Ağ:** Kartın dahili Wi-Fi'si (Realtek RTL8822CS, SDIO, `rtw88` sürücüsü) erişim noktası olarak çalışır (`src/network/ap_up.sh`, NetworkManager `shared` modu, 10.42.0.0/24). Dahili gigabit Ethernet (`am65-cpsw`) üst bağlantı/internet çıkışı olarak kullanılır.
- **Harici sensör veya kamera kullanılmaz.** Kartın dahili sıcaklık sensörleri panelde gösterilir.

```
 [telefon / dizüstü / IoT]  ──Wi-Fi──►  T3-GEM-O1 (AP, NAT)  ──Ethernet──►  modem / internet
                                              │
                                   wlan0 üzerinde başlık yakalama
                                              │
                        1 sn pencere → IP başına 23 öznitelik → 10 sn dizi
                                              │
                            1B CNN (TIDL, C7x/MMA)  →  web paneli (SSE)
```

## Kurulum ve Çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulumdan sonra uygulama internet bağlantısı olmadan tamamen çevrimdışı çalışır.

```bash
# Kurulum: ek Python veya apt paketi gerekmez (numpy ve onnxruntime-tidl Edge AI paketiyle gelir).
sudo apt install t3-gem-o1-edgeai       # referans imajda önceden kurulu
# /boot/uEnv.txt içindeki overlays= satırına k3-am67a-t3-gem-o1-edgeai-apps.dtbo ekleyip yeniden başlatın.

# (İsteğe bağlı) Kartı Wi-Fi AP olarak yapılandırın; kablolu bağlantı korunur, 90 sn içinde onaylanmazsa geri alınır.
printf 'AP_SSID=<ag-adi>\nAP_PASSWORD=<parola>\n' > ap.env && chmod 600 ap.env
sudo bash src/network/ap_up.sh ap.env
sudo touch /run/wireguardia_ap_ok             # Wi-Fi ve SSH çalışıyorsa 90 sn içinde onaylayın

# Canlı izleme paneli (model TIDL ile C7x üzerinde; yalnızca CPU için --cpu verin)
sudo python3 src/server.py --iface wlan0 --model model          # http://127.0.0.1:8080
# Uzaktan erişim için: --host 0.0.0.0 --port <port> --auth-file <kullanici:parola dosyası>
# (dahili giriş sayfasını açar; başarısız denemeler kilitlenir ve kaydedilir)

# Kayıttan oynatma (root gerekmez)
python3 src/server.py --pcap test-set/samples/port_scan_001.pcap --loop --model model

# test-set/ üzerinde değerlendirme (depo kökünden; evaluate.sh çalıştırır)
bash evaluate.sh
```

**Kart üzerinde üretim kurulumu (Docker):** Karta yalnızca üretim dosyaları konur: `wireguardia` imajı (`src/` + `model/` içindeki çalışma zamanı dosyaları), `compose.yaml`, panel kimlik bilgileri ve AP betikleri. Eğitim, test ve demo kodu karta kopyalanmaz. TIDL/TIOVX çalışma zamanı imaja gömülmez; sürümlerin C7x firmware'iyle uyumlu kalması için kartın kendi kütüphaneleri salt okunur olarak bağlanır (TI'ın `edgeai-gst-apps` konteynerinde kullanılan yaklaşımla aynı). Konteyner host ağını kullanır, açılışta otomatik başlar ve `docker stop` (SIGTERM) ile düzgün kapanır. Docker, iptables'a dokunmayacak şekilde yapılandırılmıştır; böylece AP istemcilerinin NAT/yönlendirmesi bozulmaz.

```bash
python tools/deploy.py install-docker   # tek seferlik: karta Docker + Compose kurar
python tools/deploy.py ap               # kartı Wi-Fi AP olarak kurar (kablolu çıkış korunur)
python tools/deploy.py start wlan0      # imajı kartta derler ve panel konteynerini başlatır
python tools/deploy.py status | stop    # durum / durdurma
```

Wi-Fi arayüzü düşerse (AP yeniden başlatma, sürücü yeniden yükleme) yakalama otomatik olarak yeniden bağlanır; kesintiler panelde bir uyarı bandı olarak gösterilir.

**Demo düzeni:** Kart AP'yi açar. AP'ye bağlı bir dizüstü bilgisayar saldırıları başlatırken başka bir bilgisayar panelden (`http://<kart>:<port>`) uyarıları izler. Saldırı hedefi **kartın kendisi** (`10.42.0.1`) ya da kart üzerinden yönlendirilen bir hedef olmalıdır. AP'de istemci izolasyonu kapalıdır (açılması `rtw88` sürücüsünü kilitliyor); bu yüzden iki Wi-Fi istemcisi arasındaki unicast trafik doğrudan sürücü içinde iletilir ve kartın ağ yığınından geçmez.

**Depo yapısı**

| Dizin | İçerik |
|---|---|
| `src/` | Kartta çalışan uygulama: yakalama, öznitelik çıkarımı, dedektör (TIDL/CPU), web paneli, değerlendirme |
| `model/` | `ids_cnn.onnx`, `preprocessing.json`, `tidl_artifacts/` (C7x/MMA için derlenmiş) |
| `test-set/` | Değerlendirme için 80 anonimleştirilmiş pcap örneği |
| `training/` | Laboratuvar trafiği üretimi, veri seti oluşturma, eğitim, test seti hazırlama, TIDL derleme |
| `demo/` | Kart üzerinde izole laboratuvarda canlı saldırı demosu ve doğrulama betikleri |
| `docker/` | `board/`: kart için üretim imajı. PC tarafı: eğitim, TIDL derleme (tidl_tools 11_00_06_00), kartsız panel demosu |
| `board/` | Kart yazılımı düzeltmeleri: kernel yamaları (`am65-cpsw`, `rtw88`), `tun.ko` derlemesi, kilitlenme/reset teşhis araçları |
| `tools/` | Docker ile karta kurulum (`deploy.py`), yarışma teslim paketi hazırlama (`package.py`) |

**PC'de (Docker):** Eğitim ve TIDL derleme kart gerektirmez ve sürümü sabitlenmiş konteyner imajlarıyla tekrarlanabilir:

```bash
docker compose -f docker/compose.yaml run --rm train python3 training/dataset.py <pcap dizinleri> --output data/train.npz
docker compose -f docker/compose.yaml run --rm train python3 training/train.py data/train.npz --output data/model
docker compose -f docker/compose.yaml up -d tidl && bash training/tidl_compile.sh data/train.npz wireguardia-tidl
docker compose -f docker/compose.yaml up --build panel     # kartsız panel: pcap oynatma + CPU, http://localhost:8080
```

**Kart üzerinde laboratuvar demosu (geliştirme amaçlı, karta ayrıca kopyalanır):** Kartın içinde izole bir laboratuvar kurar, paneli laboratuvar arayüzüne bağlar ve her sınıftan bir saldırıyı normal trafikle dönüşümlü olarak sırayla çalıştırır. Saldırılar kesinlikle laboratuvar ağının (10.99.0.0/24, varsayılan rota yok) içinde kalır.

```bash
sudo bash demo/attack_demo.sh              # panel: http://<ZeroTier adresi>:8090
sudo touch /run/wireguardia_demo_start     # saldırı dizisini başlatır
```

## Model

- **Mimari:** 1B evrişimli sinir ağı (zaman ekseni boyunca). Girdi NCHW `[1, 23, 1, 10]`: kanallar boyunca 23 öznitelik, genişlik boyunca son 10 saniye. Ardından 5 adet `Conv(1x3) + BatchNorm + ReLU` bloğu (96 kanal, zamansal genişletme (dilation) 1-1-2-4-1, alıcı alan 19 sn), sonunda `GlobalAveragePool` ve 6 sınıf için `Gemm` (toplam ~119 bin parametre).
- **Öznitelikler (kaynak IP başına, 1 sn):** paket ve bayt sayıları, paket boyutu ortalaması ve standart sapması, farklı hedef IP / hedef port / kaynak port sayıları, TCP/UDP/ICMP oranları, SYN, SYN-ACK, RST ve FIN sayıları, SYN oranı, IP'ye gelen RST sayısı, tek bir hedef porta açılan en fazla yeni bağlantı sayısı. Saldırganı yanıt verenden ayırmak için: giden ICMP echo request / echo reply / "unreachable" sayıları, IP'ye gelen "unreachable" sayısı, ARP sayısı ve ne ACK ne SYN bayrağı taşıyan TCP paketleri (bayrak taramaları). Ön işleme CPU'da yapılır: `z = (log1p(x) - mean) / std`.
- **Model formatı:** ONNX (opset 13). Hızlandırıcı dosyaları (`model/tidl_artifacts/`), 8 bit kuantize.
- **Model dosyaları:** `model/ids_cnn.onnx`, `model/preprocessing.json` (sınıflar, öznitelik sırası, normalizasyon), `model/tidl_artifacts/`.
- **Görev tipi:** Çok sınıflı sınıflandırma (zaman serisi / ağ akışı), kaynak IP başına saniyede bir karar.
- **Değerlendirme metriği ve gerekçesi:** Birincil metrik kayıt düzeyinde (örnek düzeyinde) **makro-F1**'dir. Sınıflar dengesizdir ve herhangi bir saldırı türünü kaçırmak eşit derecede maliyetlidir; doğruluk (accuracy) ise baskın sınıftaki performansı abartır. Makro-F1 her sınıfın F1 değerini eşit ağırlıklandırır. Ek olarak **normal kayıtlardaki yanlış alarm oranı** (bir IDS'e kullanıcı güveni için kritik) ve sınıf başına duyarlılık (recall) raporlanır. Örnek düzeyinde karar kuralı: kayıt boyunca en az 2 pencerede uyarı tetikleyen en sık saldırı sınıfı seçilir; yoksa `normal`. Bu, panelin canlı uyarı davranışıyla aynıdır.
- **Eğitim verisi:** İki kaynaktan etiketli pcap kayıtları (yalnızca başlıklar):
  1. **İzole laboratuvar** (`training/lab_generate.sh`), kart üzerinde çalışır. İki Linux ağ isim alanından (network namespace) oluşur: saldırgan `10.99.0.2` ve kurban `10.99.0.1` + `10.99.0.10-40` "sunucular"; yalnızca bir veth çifti ile bağlıdır ve varsayılan rota yoktur; üretilen trafik karttan çıkıp LAN'a veya internete ulaşamaz.
     - Saldırılar standart ağ test araçlarıyla üretilir. `nmap`: SYN, connect, UDP, FIN/NULL/XMAS/ACK bayrak taramaları, `-T2` yavaş tarama, dikey ve yatay taramalar, ARP ile cihaz keşfi; 20-3000 pps hız sınırları. `hping3`: açık ve kapalı portlara SYN/UDP flood, ICMP flood; 200-10000 pps. Kaba kuvvet, sahte bir SSH banner servisine saniyede 3-40 kısa oturum açan bir betiktir. Exploit kodu veya gerçek kimlik bilgisi kullanılmaz.
     - Laboratuvardaki "normal" trafik rastgeleleştirilmiş kullanıcı profilleriyle üretilir: web gezintisi (1-12 sunucu üzerinde HTTP sayfa + alt kaynak istekleri), DNS benzeri sorgular, ping, büyük dosya indirmeleri ve görüntülü görüşmeyi taklit eden sürekli UDP akışları.
     - Kurban arayüzünde **her iki yön** de kaydedilir. Etiketler dosya adlarından gelir ve yalnızca saldırgan IP'nin dizilerine uygulanır; kurban ve sunuculardan gelen trafik (saldırılara verdikleri yanıtlar dahil) `normal` olarak etiketlenir.
  2. **Gerçek kullanıcı trafiği (normal):** Bir takım üyesinin bilgisayarındaki tarayıcı trafiği (YouTube, haber siteleri, sosyal medya, dosya indirmeleri) SOCKS proxy üzerinden karttan geçirilip kartta kaydedildi. Yalnızca kartın kendi IP trafiği tutuldu: LAN'daki diğer cihazların yayın (broadcast) paketleri, VPN tünelleri ve diğer AP istemcilerinin akışları dışarıda bırakıldı (`training/real_capture.py`).
  - Boyut: 72 laboratuvar kaydı (~40 dk) + 3 gerçek trafik kaydı (15 dk), toplam 13.340 dizi. Dağılım: `normal` 11.383, `port_scan` 894, `syn_flood` 246, `udp_flood` 245, `icmp_flood` 247, `brute_force` 325.
  - Ham veri seti paylaşılmamaktadır (gerçek trafik ziyaret edilen sunucu adreslerini içerir). Laboratuvar kısmı sağlanan betiklerle yeniden üretilebilir.
- **Test verisi:** `test-set/` 80 adet 10 saniyelik pcap içerir: 32 `normal` (23 gerçek kullanıcı trafiği, 9 laboratuvar), 16 `port_scan` ve `syn_flood`, `udp_flood`, `icmp_flood`, `brute_force` sınıflarının her birinden 8.
  - Laboratuvar test örnekleri, eğitimde kullanılmayan **ayrı bir laboratuvar oturumundan** (farklı rastgele hız ve parametrelerle) gelir. Gerçek trafik örnekleri eğitimden hariç tutulan ayrı zaman aralıklarından alınmıştır. Hiçbiri eğitimde kullanılmamıştır.
  - Format "diğer"dir (`samples/*.pcap`, `labels.csv` (`file,label`), `classes.txt`).
  - Anonimleştirme (`training/build_test_set.py`): yalnızca Ethernet/IP/TCP/UDP/ICMP/ARP başlıkları tutulur, içerikler silinir ve MAC adresleri sabit sahte değerlerle değiştirilir. Laboratuvar dışındaki tüm IPv4 adresleri tutarlı biçimde `198.18.0.0/15` (RFC 2544 kıyaslama aralığı) içine eşlenir; böylece ziyaret edilen siteler tespit edilemez. Öznitelikler yalnızca farklı adresleri saydığı için sınıflandırma davranışı değişmez.
- **Eğitim süreci:** PC'de (WSL2 Ubuntu 24.04, RTX 3050) PyTorch 2.14 ile eğitildi.
  - Ayarlar: 60 epoch, AdamW (lr `2e-3`, weight decay `1e-4`), kosinüs öğrenme oranı planı, sınıf ağırlıklı çapraz entropi, girdiye Gauss gürültüsü ile veri artırma (sigma = 0.05).
  - Eğitim/doğrulama ayrımı **kayıt (dosya) bazlıdır** ve sınıflara göre tabakalıdır: her sınıftaki kayıtların %25'i doğrulamaya ayrılır, böylece aynı kayda ait diziler iki küme arasında sızmaz. En yüksek doğrulama makro-F1 değerine (0.9996) sahip kontrol noktası kaydedilir.
  - Eğitim birkaç dakika sürer. Model sıfırdan eğitilmiştir; önceden eğitilmiş model kullanılmamıştır.
- **Hızlandırıcı derlemesi:** PC'de Docker içinde TI `edgeai-tidl-tools` ve onnxruntime `TIDLCompilationProvider` ile derlendi (`training/tidl_compile.py`).
  - Ayarlar: `tensor_bits=8`, `accuracy_level=1`, eğitim setinden sınıf dengeli 64 örnekle kalibre edildi.
  - Araç sürümü kartın TIDL çalışma zamanıyla eşleşmelidir. `t3-gem-o1-edgeai` 11.0, `0x20250429` ağ sürümünü bekler; bu da **11_00_06_00**'a karşılık gelir. 11_00_08_00 ile derlenen ağlar C7x'te "Network version" hatasıyla reddedilir.
  - ONNX dışa aktarımından sonra şekil çıkarımı (shape inference) çalıştırılmalıdır; aksi halde TIDL tüm katmanları "Unknown input dimension" hatasıyla reddeder. `train.py` bunu otomatik yapar.
- **Hızlandırıcı / CPU iş bölümü:**
  - Hızlandırıcıda (C7x DSP + MMA, TIDL, 8 bit): **modelin tüm katmanları** — 5x `Conv(1x3)` (BatchNorm, Conv içine katlanmış), 5x `ReLU`, `GlobalAveragePool`, `Flatten` ve `Gemm`; `allowedNode.txt`'ye göre 13/13 düğüm tek bir TIDL alt grafiği oluşturur. Float'tan int'e veri dönüşümü de hızlandırıcıda çalışır (`add_data_convert_ops=3`).
  - CPU'da (ARM Cortex-A53): paket yakalama (`AF_PACKET`), başlık ayrıştırma, 1 saniyelik pencerelerle öznitelik çıkarımı, IP başına dizi oluşturma, `log1p` + standardizasyon, softmax ve güven eşiği uygulama ve web paneli.
- **Kullanılan önceden eğitilmiş model:** Yok.

## Sonuçlar

Sonuçlar, kart üzerinde (çevrimdışı) `bash evaluate.sh` ile `test-set/` (80 örnek) üzerinde üretilen `results.json` dosyasından alınmıştır.

| Metrik | Değer |
|---|---|
| makro-F1 (örnek düzeyinde, 6 sınıf) | 1.000 |
| FPS (çıkarım/sn, tekli çıkarım) | 623 |
| Gecikme ortalama / p95 (ms) | 1.60 / 1.83 |

Tüm yardımcı metrikler ideal değerlere ulaştı: doğruluk, sınıf başına duyarlılık ve CPU-TIDL karar uyumu 1.0; normal örneklerde yanlış alarm oranı 0. **Kurban yanlış alarm oranı** da 0'dır: hiçbir saldırı kaydında saldırgan dışındaki bir IP (ör. saldırıya yanıt veren kurban) uyarı tetiklemedi. Değerlendirmede 760 pencere işlendi ve 2.143 çıkarım yapıldı; toplam değerlendirme süresi 163 sn. Uçtan uca işleme hızı (pcap okuma + öznitelik + çıkarım) saniyede 9,5 penceredir. Test seti ~10.000 pps çift yönlü flood saldırıları içerir ve darboğaz Python'daki başlık ayrıştırmadır; buna rağmen işleme hızı canlı gereksinimin (saniyede 1 pencere) 9 katıdır.

**Canlı saldırı testi:** Test seti tek başına panelin canlı davranışını kanıtlamaz. Bu nedenle teslim edilen `src/server.py` kart üzerindeki laboratuvar arayüzünü **canlı** dinlerken, saldırgandan sırayla normal trafik ve saldırılar gönderildi (14 dk, TIDL). Kararlar panelin canlı SSE akışından IP bazında okundu:

| Senaryo | Sonuç |
|---|---|
| Eğitimde görülen 9 saldırı varyantı (SYN/FIN/yavaş tarama, ARP keşfi, açık/kapalı porta SYN, UDP/ICMP flood, kaba kuvvet) | 9/9 doğru sınıf, ilk uyarı 0,7-3,4 sn içinde |
| Görülmemiş 5 varyant | 3 doğru (Maimon taraması, 25.000 pps SYN flood, 1400 baytlık UDP flood); artan portlu UDP flood `port_scan` olarak sınıflandırıldı; ICMP timestamp (tip 13) flood kaçırıldı |
| Saldırgan olmayan IP'lerde uyarı (kurban, sunucular) | 2 (14 dk boyunca) |
| Saldırgan normal trafiğe döndükten 12 sn sonra hâlâ aktif olan uyarılar | 14 normal fazdan 1'inde, 2 pencere boyunca |

**Doğrulama sırasında bulunan ve düzeltilen hata:** İlk model de çevrimdışı test setinde 1.0 aldı, ancak bu canlı testte kurban yanıtları üzerinde 219 yanlış alarm üretti. Kök neden, laboratuvar kayıt betiğinin kurban arayüzünde yalnızca gelen paketleri kaydetmesiydi; model kurban yanıtlarını (SYN-ACK/RST, echo reply, ICMP unreachable) hiç görmemişti, oysa canlı panel her iki yönü de görür. Kayıtlar her iki yönü kaydedecek şekilde düzeltildi, kurban trafiği `normal` olarak etiketlendi ve saldırganı yanıt verenden ayıran 6 öznitelik eklendi. Yanlış alarmlar 219'dan 2'ye düştü ve bu gerilemeyi yakalamak için değerlendirme betiğine "kurban yanlış alarm oranı" metriği eklendi.

**Yorum:** Laboratuvar saldırıları gerçek saldırı araçlarını (`nmap`, `hping3`) yansıtır ve öznitelik uzayında normal trafikten net biçimde ayrışır; bu yüzden kusursuz çevrimdışı test skoru gerçek dünya performansı için bir üst sınır olarak okunmalıdır. Gerçek kullanıcı trafiğinde (YouTube, gezinti, indirmeler) yanlış alarm oluşmadı, ancak bu tek bir kullanıcıdan ~25 dakikalık veriyi kapsar. Panel, sınıf olasılığı %60'ın altındaki saldırı tahminlerini bastırır. Bilinen sınırlamalar:
- Kararlar kaynak IP başınadır. Çok sayıda kaynaktan gelen dağıtık saldırılar veya kaynak adresi sahtelenmiş flood saldırıları kaynak başına düşük hızlı görünebilir ve tespit edilemeyebilir.
- Görülmemiş ICMP tiplerini (ör. timestamp istekleri) kullanan flood saldırıları kaçırılabilir. Artan hedef portlara yönelik UDP flood saldırıları UDP taramalarına çok benzer ve `port_scan` olarak raporlanır.
- Yalnızca IPv4/IPv6 başlıkları ve ARP incelenir; uygulama katmanı saldırıları (ör. web exploitleri) kapsam dışıdır.

Hızlandırıcı / CPU karşılaştırması (kart üzerinde, aynı model, tek kaynak IP dizisi, 1.000 çıkarımın ortalaması):

| Çalıştırma | Gecikme (ms/çıkarım) | ARM CPU süresi (ms/çıkarım) | Test makro-F1 |
|---|---|---|---|
| TIDL, C7x/MMA, 8 bit | 1.01 | 0.57 | 1.000 |
| CPU, onnxruntime, 1 iş parçacığı | 1.80 | 1.79 | 1.000 |
| CPU, onnxruntime, varsayılan (4 çekirdek) | 1.02 | 3.93 | 1.000 |

Hızlandırıcı tekli çıkarımı tek iş parçacıklı CPU'dan 1,8 kat daha hızlı çalıştırır. 4 çekirdekli CPU ile aynı gerçek sürede biterken ARM CPU süresini 3-7 kat azaltır; bu da yoğun trafik altında paket yakalama ve öznitelik çıkarımına pay bırakır. 8 bit kuantizasyon test setindeki hiçbir kararı değiştirmedi (CPU-TIDL uyumu 1.0). Not: `results.json`'daki gecikmeler Python dedektör çağrısı etrafında ölçülür; yukarıdaki tablo ise doğrudan `onnxruntime` çağrılarını ölçer.

Çok küçük bir modelde (32 kanal, 3 blok) TIDL çağrı ek yükü (~1 ms) baskın geliyordu ve tek iş parçacıklı CPU 0,24 ms'de bitiriyordu. Bu nedenle model, doğruluktan ödün vermeden hızlandırıcının avantajlı olduğu bir genişliğe (96 kanal, 5 blok) büyütüldü.

## Demo Videosu

[[YouTube bağlantısı]](https://youtu.be/puXW_maFrec)

Video hem kart üzerindeki laboratuvar demosunu (`demo/attack_demo.sh`) hem de gerçek bir düzeneği gösterir: kart, AP'ye bağlı bir telefon (normal gezinti ve video) ve AP'ye bağlı ayrı bir dizüstü bilgisayar. Port taramaları ve flood saldırıları dizüstü bilgisayardan yalnızca kendi cihazlarımıza (kart ve telefonumuz) karşı başlatılır. Panel, saldırganın IP'si için uyarının birkaç saniye içinde belirdiğini ve saldırı durunca kaybolduğunu gösterir. Test seti kullanılmaz; canlı trafik eğitim ve test verilerinden bağımsızdır.

## Yarışma Sürecinde Yapılan Katkılar

Bu yarışma için geliştirilmiştir. Geliştirme sırasında kart yazılımında bulunan sorunlar düzeltildi ve upstream ile paylaşıldı:

- **Ethernet sürücüsü (`am65-cpsw`) kernel panic:** 1705-2024 bayt arasındaki çerçeveler `skb_over_panic`'e yol açıyor ve LAN'daki bir cihaz bu boyut aralığında çerçeve gönderdiğinde kartı dakikalar içinde yeniden başlatıyordu. `ramoops` ile yakalandı; upstream düzeltmesi (CVE-2025-38545) T3 kerneline geri taşındı ve `t3gemstone/linux`'a PR olarak gönderildi.
- **Dahili Wi-Fi (`rtw88`) AP modu:** SSID'nin kaybolmasına neden olan AP beacon kaybı, upstream düzeltmesi kernel modüllerine geri taşınarak giderildi.
- **Eksik TUN/TAP modülü:** Kernel yapılandırmasında `CONFIG_TUN=m` olmasına rağmen `tun.ko` imaja dahil edilmemişti; bu da VPN yazılımlarını (ZeroTier, WireGuard-go, OpenVPN) "could not open TUN/TAP device" hatasıyla bozuyordu. Kartın yapılandırmasına göre çapraz derlendi ve `updates/` altına kuruldu.
- **TIDL/TIOVX kilitlenmesi:** Hızlandırıcıyı kullanan bir süreci SIGTERM ile sonlandırmak (ör. `systemctl stop`) TIOVX'in süreçler arası semaforunu (`/dev/shm/sem.tiovxsem*`) kilitli bırakıyor, hızlandırıcıyı açan sonraki her süreç yeniden başlatmaya kadar `futex` içinde süresiz takılıyordu. `src/server.py` ve `src/evaluate.py`, SIGTERM'i yakalayıp devam eden çıkarımı bitirdikten sonra düzgünce çıkacak şekilde düzeltildi.

## Kullanılan Yapay Zekâ Araçları

Kodlama, kernel ve sürücü sorunlarının ayıklanması, TIDL derleme sorunlarının teşhisi ve dokümantasyon yazımında yapay zekâ destekli kodlama araçlarından yararlanıldı.

## Takım ve Lisans

- **Takım:** Sümer Teknoloji 
- **Takım Kaptanı:** @EnesErdogans
- **Üyeler:** tolgahannkeles, CamperJoe98, Jaeger0000
  
