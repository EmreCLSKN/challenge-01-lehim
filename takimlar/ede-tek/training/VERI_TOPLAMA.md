# Kendi veri setimiz: toplama protokolü

Ürün: **HC-SR04 ultrasonik mesafe sensörü kartı**, 10 adet. VisA pcb1 de HC-SR04 kartlarından oluşur. Bu
sayede VisA ile eğitilmiş modelin bizim kameramızda ne kadar çalıştığı (alan kayması) ve kendi verimizle
eğitimin ne kazandırdığı doğrudan ölçülebilir.

## Düzenek

- **Kamera:** Logitech C270 (720p, sabit odak), karta dik, **40–50 cm** yükseklikte. Sabit odak yakında
  bulanık; araçtaki `netlik` değeri en yüksek olacak yüksekliği bulun ve sabitleyin.
- **Işık:** sabit, yumuşak, yansımasız (LED panel ya da ışık kutusu). Gün ışığı ve tavan lambası değişkendir;
  mümkünse kapatın. Arka plan mat ve tek renk.
- **Fikstür:** kart her seferinde aynı yere ve aynı yönde otursun (L-köşe ya da çerçeve).
- **Kamera ayarları:** araçta `c` tuşuyla kamera ayar penceresini açın. Otomatik pozlama ve otomatik beyaz
  dengesini kapatıp değerleri sabitleyin. Ayarlar oturumlar arasında değişmesin; değerleri not edin.

## Araç

Kurulum (bir kez, Windows; yapıldı): `%USERPROFILE%\t3-kamera\venv` (Python 3.13, opencv-python 4.10.0.84,
numpy 2.1.3).

```powershell
& "$env:USERPROFILE\t3-kamera\venv\Scripts\python.exe" training\veri_topla.py --kamera 1 --cikti "$env:USERPROFILE\t3-kamera\veri" --kart 1
```

- `--kamera 0` dizüstünün kendi kamerası olabilir; C270 genellikle `1`. Araç açılışta çözünürlüğü yazar.
- Yeşil çerçeve inceleme bölgesidir (VisA pcb1 ile aynı en/boy oranı). `w a z d` ile kaydırın, `b` / `k` ile
  büyütüp küçültün. Kart çerçeveyi kenarlarda biraz boşlukla doldursun.
- Tuşlar: `s` sağlam · `1`–`6` hatalı (1 bükük pin, 2 eksik pin, 3 yabancı cisim, 4 eksik parça, 5 hasar,
  6 diğer) · `n` / `p` kart numarası · `o` otomatik sağlam kayıt · `u` geri al · `q` çık.
- Hatalı kayıtta görüntü donar: hatalı bölgeyi fareyle dikdörtgenle işaretleyin, **Enter**. Birden çok
  dikdörtgen çizilebilir; `Backspace` sonuncuyu siler; `Esc` maskesiz kaydeder (sonra işaretlenmeli).
- Tam kare `ham/` altına, maske `maske/` altına, her kayıt `kayit.csv`'ye yazılır. Repoya yalnızca kırpılmış
  bölge girer. Kaydederken el ve yüz kadrajda olmasın (şartname md. 8).

## Telefonla çekim (C270 yerine, 2 Aralık 2026'dan itibaren)

C270 görüntüleri ince hatalar için yetersiz kaldı (kart ~260 px, bulanık, yeşil kayma). Telefon (Redmi
Note 10S, 4624x3472) ile kart ~1400 px genişliğinde, net ve renk nötr.

- **Düzenek:** telefon kutunun üstünde, kamera aşağı, ~26 cm. Zemin: yazısız mat beyaz karton/kâğıt yığını.
  Kart L-bant köşelerine dayanır, pinler aşağıda. Işık: ikinci telefonun feneri, önünde peçete, kutunun
  üst duvarına/tavanına çevrili; ortam ışığı tüm çekim boyunca aynı.
- **Pro mod (hepsi elle, değişmez):** WIDE lens, 64 MP kapalı, RAW kapalı, 3:4, titreşim önleme 50 Hz,
  ISO 100, **S 1/40**, **WB ~3500K** (zemin ekranda nötr), odak elle (F, odak yardımcısıyla), 2 sn
  zamanlayıcı. Filigran/AI/HEIF kapalı.
- **Aktarım:** USB "Dosya aktarımı", `DCIM\Camera`'dan şu düzene kopyalanır:
  `%USERPROFILE%\t3-kamera\telefon\kartNN\<tür>\*.jpg` (tür: `saglam` ya da aşağıdaki hata türleri).
- **İçe aktarma:** `telefon_aktar.py` yönü (telefon düz yatınca dosya dikey/ters kaydedilebilir) ve kart
  kaymasını referansa göre düzeltir, bölgeyi VisA pcb1 geometrisinde kırpar, hatalılar için maske ekranını
  açar; çıktı `veri_topla.py` biçimindedir (`kendi_hazirla.py` değişmeden çalışır). `onizleme/` altındaki
  256x256 kırpımlara göz atın; eşleşme <0.25 uyarısı düzenek bozulmuş demektir.

```powershell
& "$env:USERPROFILE\t3-kamera\venv\Scripts\python.exe" training\telefon_aktar.py --giris "$env:USERPROFILE\t3-kamera\telefon" --cikti "$env:USERPROFILE\t3-kamera\veri_telefon"
```

## Toplama planı

| Kartlar | Rol | Görüntü |
|---|---|---|
| 1–7 | Eğitim + doğrulama | Kart başına ~30 sağlam: kartı fikstürden çıkarıp yeniden takarak, küçük konum farklarıyla (otomatik kayıt `o` + kartı arada oynatmak pratik) → ~210 sağlam |
| 8–10 | **Yalnız test** | Kart başına ~20 sağlam (~60) + toplam ~90 hatalı, maskeleriyle |

Toplam test ~150 görüntü; VisA pcb1'in 200 görüntüsüyle birlikte test seti 500 sınırının altında kalır.
Test kartlarının hiçbir görüntüsü eğitime girmez (`kendi_hazirla.py --test-kartlari 8,9,10`).

**Hata türleri (HC-SR04):** önce geri alınabilir olanlar, kartı bozmadan tekrar tekrar üretilebilir:
- `bukuk_pin`: bir ya da iki header pinini eğmek (sonra düzeltilebilir)
- `yabanci_cisim`: kartın üstüne küçük vida, kablo ucu, lehim damlası, tel kırpıntısı
- `eksik_parca`: kristali ya da bir dönüştürücüyü küçük mat bantla örtmek (eksik parça benzetimi)
- `diger`: leke, toz, parmak izi

Kalıcı hatalar yalnızca 1–2 kartta: `eksik_pin` (pin kesmek), `hasar` (çizik, kırık köşe). Her türden
farklı konumlarda örnek toplayın; aynı hatayı aynı yerde çok kez çekmeyin.

## Sonra

```bash
python kendi_hazirla.py --veri /mnt/c/Users/<kullanici>/t3-kamera/veri --ad hcsr04 --test-kartlari 8,9,10 \
    --cikti ~/t3/data/hazir
```

İlk deney: VisA pcb1 modeli bu test setinde (alan kayması). Ardından `egit.py --veri ~/t3/data/hazir/hcsr04
--ae tidl` ile kendi modelimiz, aynı TIDL ayarlarıyla derleme ve eşik.
