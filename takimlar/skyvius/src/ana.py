"""Canlı drone takip ve uyarı uygulaması.

Akış: kamera/video -> tespit (model) -> takip (kimlik + filtre) -> analiz (yaklaşma, bölge) -> ekran.

Örnek:
  python ana.py --model model.pt --kaynak 0 --bolge 0.6,0,1,1
Kartta (root; derlenmiş model KLASÖRÜ verilir, .pt değil):
  sudo -E bash -c 'source /opt/t3-edgeai-env; python3 ana.py \
      --model ../model/meta8_n --kaynak kamera --gosterme'
Tuşlar: q / ESC = çıkış
"""
import argparse
import glob
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time

import cv2

# Windows konsolu Türkçe karakterleri bozmasın / çökmesin diye çıktıyı UTF-8 yap
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from analiz import Bolge, alarm_nedenleri, esige_kalan_sure, yaklasma_hesapla
from takipciler import takipci_adlari, takipci_olustur
from tespit import UltralyticsTespitci

YESIL, KIRMIZI, GRI, MAVI, TURUNCU, BEYAZ = (0, 200, 0), (0, 0, 255), (150, 150, 150), (255, 150, 0), (0, 165, 255), (255, 255, 255)


def arguman_al():
    p = argparse.ArgumentParser(description="Drone tespit + takip + yaklaşma/bölge uyarısı")
    p.add_argument("--model", required=True,
                   help=".pt model dosyası (bilgisayar) ya da derlenmiş model KLASÖRÜ (kart: TIDL)")
    p.add_argument("--kaynak", default="kamera",
                   help="'kamera' (otomatik bul), /dev/videoN, kamera numarası ya da video dosyası")
    p.add_argument("--imgsz", type=int, default=640, help="modelin giriş boyutu (kare bu boyuta küçültülüp modele verilir)")
    p.add_argument("--cozunurluk", default="1280x720", help="kameradan istenen çözünürlük GENxYUK")
    p.add_argument("--ayna-kapali", action="store_true",
                   help="kamera görüntüsünü aynalama (varsayılan: kamerada ayna gibi, sağ-sol çevrilir). "
                        "Aynalama 720p'de ~9 ms/kare; gökyüzüne bakan kamerada gereksiz, kapatmak ~3 FPS kazandırır.")
    p.add_argument("--esik", type=float, default=0.25,
                   help="güvenilir tespit eşiği. Düşük skorları da kullanan takipçide (ör. ByteTrack) "
                        "tespitçi daha düşük eşikle çalışır, ayrımı takipçi yapar")
    p.add_argument("--takipci", default="bytetrack_fo", choices=takipci_adlari(),
                   help="takip algoritması (varsayılan bytetrack_fo; bkz. ../docs/GELISTIRME.md)")
    p.add_argument("--bolge", default=None, help="yasak bölge, oranla: x1,y1,x2,y2 (ör. 0.6,0,1,1)")
    p.add_argument("--ttc-esik", type=float, default=2.0, help="çarpışma süresi bundan kısaysa alarm (sn)")
    p.add_argument("--kenar-esik", type=float, default=0.0,
                   help="kutu kenarı (√(gen x yük), piksel) bu değere ulaşana kadar kalan süreyi göster "
                        "(alan eşiği A için √A verin; 0 = kapalı)")
    p.add_argument("--min-buyume", type=float, default=0.15,
                   help="kutunun göreli büyüme hızı (1/sn, (ds/dt)/s) bundan küçükse TTC ve eşiğe kalan "
                        "süre gösterilmez: benzer hızla gidiliyor demektir. 0,15 ≈ TTC 6,7 sn'den uzun")
    p.add_argument("--kalibrasyon", default=None,
                   help="kamera kalibrasyonu (.npz: K, bozulma, cozunurluk). Varsayılan: "
                        "kamerada src/kalibrasyon_see3cam_1280x720.npz, videoda kapalı; 'yok' = kapalı. Kare boyutu "
                        "kalibrasyonunkiyle aynı değilse kendiliğinden kapanır")
    p.add_argument("--alarm-bandi", action="store_true",
                   help="alarmda ekranın altına büyük kırmızı ALARM bandı çiz (varsayılan: kapalı, "
                        "alarm yalnızca kutunun kırmızıya dönmesiyle gösterilir)")
    p.add_argument("--alarm-siniflari", default="drone", help="alarm üretecek sınıf adları, virgülle")
    p.add_argument("--pencere", type=int, default=10, help="filtre penceresi (kare)")
    p.add_argument("--gereken", type=int, default=6, help="onay için pencerede gereken görülme")
    p.add_argument("--kaydet", default=None, help="işlenmiş videoyu bu dosyaya yaz (.mp4)")
    p.add_argument("--gosterme", action="store_true", help="pencere açma (test için)")
    p.add_argument("--yayin", type=int, default=0, metavar="PORT",
                   help="işlenmiş görüntüyü yerel ağda tarayıcıya yayınla (MJPEG, ör. 8080; 0 = kapalı). "
                        "Şifresizdir: yalnızca güvendiğiniz ağda kullanın")
    p.add_argument("--hdmi", action="store_true",
                   help="görüntüyü HDMI monitöre doğrudan yaz (/dev/fb0; masaüstü olmayan Minimal imaj için, "
                        "pencere açılmaz)")
    p.add_argument("--hdmi-aygit", default="/dev/fb0", help="ekran belleği aygıtı")
    p.add_argument("--hdmi-sysfs", default=None, help=argparse.SUPPRESS)  # test için
    p.add_argument("--max-kare", type=int, default=0, help="bu kadar kareden sonra dur (0 = sınırsız)")
    # --- kart / kamera ---
    p.add_argument("--kamera-fps", type=float, default=60.0, help="kameradan istenen kare hızı")
    p.add_argument("--bicim", default="UYVY", choices=["MJPG", "UYVY", "YUYV"],
                   help="kamera piksel biçimi. Kartta UYVY daha hızlı (OpenCV MJPG'yi CPU'da çözüyor); "
                        "UYVY'nin yüksek kare hızları İÇİN KAMERA USB 3.0'DA OLMALI, USB 2.0'da 15 fps'e düşer.")
    p.add_argument("--pozlama", type=int, default=312,
                   help="manuel pozlama (v4l2 exposure_time_absolute). Otomatik pozlama FPS'i kırar.")
    p.add_argument("--otomatik-pozlama", action="store_true",
                   help="pozlamayı kameraya bırak (görüntü aydınlık ama FPS düşer)")
    p.add_argument("--kazanc", type=int, default=None, help="kamera gain (1..40), karanlıkta parlaklık için")
    p.add_argument("--cpu", action="store_true", help="TIDL yerine CPU'da çalıştır (karşılaştırma)")
    p.add_argument("--tek-is-parcacigi", action="store_true",
                   help="boru hattını kapat: okuma, tespit ve çizim aynı iş parçacığında "
                        "(karşılaştırma / hata ayıklama için; kartta ~8 FPS yavaşlatır)")
    return p.parse_args()


def kamera_bul():
    """USB (uvcvideo) yakalama düğümünü bulur; Wave5 VPU kodek düğümlerini atlar."""
    for yol in sorted(glob.glob("/dev/video*")):
        try:
            with open(f"/sys/class/video4linux/{os.path.basename(yol)}/name") as f:
                ad = f.read().strip()
        except OSError:
            continue
        if "VPU" in ad or "decoder" in ad.lower() or "encoder" in ad.lower():
            continue
        try:
            cik = subprocess.run(["v4l2-ctl", "-d", yol, "--list-formats"],
                                 capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        if "Video Capture" in cik and "[0]" in cik:
            return yol, ad
    return None, None


def kamera_ayarla(yol, a):
    """FPS tavanını kaldırmak için v4l2 kontrolleri. Pozlama İKİ AYRI komutla verilmeli."""
    if not shutil.which("v4l2-ctl"):
        print("  uyarı: v4l2-ctl yok, kamera kontrolleri ayarlanamadı")
        return
    if a.otomatik_pozlama:
        kontrol = ["auto_exposure=0"]
    else:
        kontrol = ["auto_exposure=1", f"exposure_time_absolute={a.pozlama}"]
    if a.kazanc is not None:
        kontrol.append(f"gain={a.kazanc}")
    for k in kontrol:
        subprocess.run(["v4l2-ctl", "-d", yol, "-c", k], capture_output=True, text=True)
    gen, yuk = (int(v) for v in a.cozunurluk.lower().split("x"))
    subprocess.run(["v4l2-ctl", "-d", yol,
                    f"--set-fmt-video=width={gen},height={yuk},pixelformat={a.bicim}",
                    f"--set-parm={a.kamera_fps:g}"], capture_output=True, text=True)


def kaynak_ac(kaynak, a):
    kamera = kaynak in ("kamera", "") or kaynak.isdigit() or kaynak.startswith("/dev/video")
    if not kamera:
        return cv2.VideoCapture(kaynak), False

    if kaynak in ("kamera", ""):
        yol, ad = kamera_bul()
        if yol is None:
            raise SystemExit("USB kamera bulunamadı (/dev/video*)")
        print(f"Kamera: {yol} ({ad})")
    else:
        yol = kaynak if kaynak.startswith("/dev/") else f"/dev/video{kaynak}"
        print(f"Kamera: {yol}")

    if sys.platform == "win32":
        cap = cv2.VideoCapture(int(kaynak) if kaynak.isdigit() else 0, cv2.CAP_DSHOW)
    else:
        kamera_ayarla(yol, a)
        cap = cv2.VideoCapture(yol, cv2.CAP_V4L2)
    gen, yuk = (int(v) for v in a.cozunurluk.lower().split("x"))
    # Sıra önemli: önce boyut, SONRA MJPG (tersinde DirectShow MJPG'yi yok sayıyor).
    if a.bicim == "MJPG":
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, gen)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yuk)
    cap.set(cv2.CAP_PROP_FPS, a.kamera_fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap, True


YAZI = 0.5  # yazı boyutu; kare genişliğine göre main() içinde ayarlanır


def etiket_yaz(kare, metin, x, y, renk):
    kalinlik = max(1, round(YAZI * 2))
    (g, y_), _ = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, YAZI, kalinlik)
    cv2.rectangle(kare, (x, y - y_ - 8), (x + g + 4, y), renk, -1)
    cv2.putText(kare, metin, (x + 2, y - 5), cv2.FONT_HERSHEY_SIMPLEX, YAZI, BEYAZ, kalinlik, cv2.LINE_AA)


def main():
    global YAZI
    a = arguman_al()
    if a.hdmi:
        a.gosterme = True  # masaüstü yok: pencere açma, görüntü HDMI'ya gider
    if os.path.isdir(a.model):
        from tespit_tidl import TidlTespitci
        tespitci = TidlTespitci(a.model, esik=a.esik, cpu=a.cpu)
        print(f"Tespitçi: TIDL / {'CPU' if a.cpu else 'C7x hızlandırıcı'}"
              f" | {tespitci.tur} {tespitci.S}x{tespitci.S}"
              f" | kanal {'RGB' if tespitci.rgb else 'BGR'}")
        a.imgsz = tespitci.S
    else:
        tespitci = UltralyticsTespitci(a.model, imgsz=a.imgsz, esik=a.esik)
        print("Tespitçi: Ultralytics (.pt)")
    isimler = tespitci.isimler
    ad_to_no = {v: k for k, v in isimler.items()}
    alarm_siniflari = {ad_to_no[s.strip()] for s in a.alarm_siniflari.split(",") if s.strip() in ad_to_no}
    print("Model sınıfları:", isimler, "| alarm sınıfları:", [isimler[s] for s in alarm_siniflari])

    bolge = Bolge.metinden(a.bolge) if a.bolge else None

    cap, kamera = kaynak_ac(a.kaynak, a)
    if not cap.isOpened():
        raise SystemExit(f"Kaynak açılamadı: {a.kaynak}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    kaynak_gen, kaynak_yuk = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Kaynak çözünürlüğü: {kaynak_gen}x{kaynak_yuk} | model girişi (imgsz): {a.imgsz}")

    # Yaklaşma hesabı için açısal boyut: kamera dönüp drone kenara kayınca oluşan sahte
    # büyümeyi (perspektif + lens bozulması) siler. Kalibrasyon yalnızca aynı kamera/lens/kipte geçerli.
    boyut_olcer = None
    if a.kalibrasyon is None and not kamera:
        print("Kalibrasyon: video kaynağında kapalı (kayıt başka kameradan olabilir); "
              "aynı kameranın kaydıysa --kalibrasyon ile verin")
    elif a.kalibrasyon != "yok":
        from kalibrasyon import VARSAYILAN, AcisalBoyut
        kal = AcisalBoyut(a.kalibrasyon or VARSAYILAN)
        if kal.uygun_mu(kaynak_gen, kaynak_yuk):
            boyut_olcer = kal
            print(f"Kalibrasyon: {kal.yol} | yaklaşma açısal boyutla hesaplanıyor")
        else:
            print(f"UYARI: kalibrasyon {kal.cozunurluk[0]}x{kal.cozunurluk[1]} için, kaynak "
                  f"{kaynak_gen}x{kaynak_yuk}: kullanılmıyor, yaklaşma piksel boyutuyla hesaplanıyor")
    else:
        print("Kalibrasyon: kapalı, yaklaşma piksel boyutuyla hesaplanıyor")

    takipci = takipci_olustur(a.takipci, pencere=a.pencere, gereken=a.gereken, skor_esik=a.esik,
                              boyut_olcer=boyut_olcer)
    # Düşük skorlu tespitleri de kullanan takipçi için tespitçi eşiği indirilir.
    tespitci.esik = min(a.esik, getattr(takipci, "dusuk_esik", a.esik))
    print(f"Takipçi: {a.takipci} | tespitçi eşiği {tespitci.esik:.2f}, güvenilir tespit eşiği {a.esik:.2f}")
    yazici = None
    pencere_adi = "drone takip  (f: tam ekran, q: cikis)"
    if not a.gosterme:
        # WINDOW_NORMAL: pencere fareyle büyütülüp küçültülebilir, görüntü pencereye ölçeklenir.
        cv2.namedWindow(pencere_adi, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(pencere_adi, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    tam_ekran = False
    yayin = None
    if a.yayin:
        from canli_yayin import KareYayini
        yayin = KareYayini(a.yayin)
    hdmi = None
    if a.hdmi:
        from hdmi_ekran import Hdmi
        hdmi = Hdmi(a.hdmi_aygit, a.hdmi_sysfs)

    # perf_counter: mikrosaniye hassasiyetli saat. time.monotonic() Windows'ta 15.6 ms
    # adımlarla ilerler; kısa süreler 0 ölçülüp FPS binlerce görünüyordu.
    saat = time.perf_counter
    kare_no, baslangic = 0, saat()
    fps, model_ms, onceki = 0.0, 0.0, None
    alarmdaki = set()  # şu an alarmda olan izlerin iç numaraları
    alarm_olayi = 0  # alarmın başladığı an sayısı (aynı iz için kesintisiz alarm 1 sayılır)
    onaylanan = {}  # kimlik -> sınıf

    # --- Boru hattı -------------------------------------------------------------
    # Kamera okuması kare başına ~35 ms sürüyor, tespit ~24 ms. Aynı iş parçacığında
    # bunlar toplanır (59 ms -> 17 FPS); ayrı iş parçacıklarında uzun olan belirler
    # (35 ms -> 28 FPS). Model tavanı 95 FPS olduğu için kayıp tamamen buradaydı.
    #
    # Kamerada kuyruk dolarsa EN ESKİ kare atılır: canlı uyarı sisteminde bayat kare
    # işlemek gecikme demektir, atmak daha doğrudur. Video dosyasında hiç kare atılmaz
    # (kuyruk dolunca okuyucu bekler), yoksa videonun bir kısmı hiç işlenmemiş olurdu.
    boru = not a.tek_is_parcacigi
    okuma_kuyrugu = queue.Queue(maxsize=4)
    dur = threading.Event()
    dusen = {"okuma": 0, "kayit": 0}

    def okuyucu():
        sayac = 0
        try:
            while not dur.is_set():
                ok, img = cap.read()
                if not ok:
                    break
                # Zaman damgası YAKALAMA anında alınır: kuyrukta beklemek yaklaşma
                # hesabını kaydırmasın (TTC, kutu boyutunun zamana göre değişimi).
                z = saat() - baslangic if kamera else sayac / video_fps
                sayac += 1
                # Aynalama burada YAPILMAZ: cv2.flip 720p'de ~9 ms sürüyor ve okuma
                # zaten boru hattının en yavaş halkası. Ana iş parçacığına bırakılıyor.
                while not dur.is_set():
                    try:
                        okuma_kuyrugu.put((img, z), timeout=0.2)
                        break
                    except queue.Full:
                        if not kamera:
                            continue          # video: bekle, kare atma
                        try:                  # kamera: en eskiyi at, tazesini koy
                            okuma_kuyrugu.get_nowait()
                            dusen["okuma"] += 1
                        except queue.Empty:
                            pass
        finally:
            try:
                okuma_kuyrugu.put(None, timeout=1.0)
            except queue.Full:
                pass

    okuma_th = None
    if boru:
        okuma_th = threading.Thread(target=okuyucu, daemon=True)
        okuma_th.start()

    # --- Kayıt da ayrı iş parçacığında: mp4 kodlama CPU'da, boru hattını kırmasın ---
    kayit_kuyrugu = queue.Queue(maxsize=8)
    kayit_durum = {"yazilan": 0}

    def yazici_isi():
        yz = None
        while True:
            e = kayit_kuyrugu.get()
            if e is None:
                break
            img, en, boy = e
            if yz is None:
                yz = cv2.VideoWriter(a.kaydet, cv2.VideoWriter_fourcc(*"mp4v"),
                                     video_fps if not kamera else 20.0, (en, boy))
            yz.write(img)
            kayit_durum["yazilan"] += 1
        if yz is not None:
            yz.release()

    kayit_th = None
    if a.kaydet and boru:
        kayit_th = threading.Thread(target=yazici_isi, daemon=True)
        kayit_th.start()

    # Ctrl+C: döngüden düzgün çık (kamera bırakılır, kayıt kapanır, HDMI ekranı temizlenir, özet yazılır).
    # İkinci Ctrl+C hemen çıkar.
    durdurma = {"istek": False}

    def _durdur(*_):
        if durdurma["istek"]:
            raise KeyboardInterrupt
        durdurma["istek"] = True
        print("\nDurduruluyor...", flush=True)

    signal.signal(signal.SIGINT, _durdur)
    signal.signal(signal.SIGTERM, _durdur)

    while True:
        if durdurma["istek"]:
            break
        if boru:
            e = okuma_kuyrugu.get()
            if e is None:
                break
            kare, zaman = e
            if kamera and not a.ayna_kapali:
                # Ayna görüntüsü: sağ-sol çevrilir. Modelden ÖNCE yapılır ki kutular,
                # yasak bölge ve sağ/sol yönleri ekranda görülenle aynı olsun.
                # Maliyeti ~9 ms/kare (720p); gerekmiyorsa --ayna-kapali ile kapatın.
                kare = cv2.flip(kare, 1)
            t0 = saat()
        else:
            ok, kare = cap.read()
            if not ok:
                break
            if kamera and not a.ayna_kapali:
                # Ayna görüntüsü: sağ-sol çevrilir. Modelden ÖNCE yapılır ki kutular,
                # yasak bölge ve sağ/sol yönleri ekranda görülenle aynı olsun.
                kare = cv2.flip(kare, 1)
            t0 = saat()
            # Kamerada gerçek zaman; video dosyasında kare numarasından hesaplanan zaman
            # (işlem videodan yavaş olsa da analiz videonun kendi zamanına göre yapılır).
            zaman = t0 - baslangic if kamera else kare_no / video_fps
        yuk, gen = kare.shape[:2]
        YAZI = 0.5 * gen / 640

        tespitler = tespitci(kare)
        model_sure = saat() - t0
        model_ms = model_sure * 1000 if model_ms == 0 else 0.9 * model_ms + 0.1 * model_sure * 1000
        izler = takipci.guncelle(tespitler, zaman)

        if bolge is not None:
            x1, y1, x2, y2 = bolge.piksel(gen, yuk)
            cv2.rectangle(kare, (x1, y1), (x2, y2), TURUNCU, 2)
            etiket_yaz(kare, "YASAK BOLGE", x1, y1 + 22, TURUNCU)

        simdi_alarmda, alarm_metinleri = set(), []
        for iz in izler:
            if iz.kayip > 0:
                continue  # bu karede görülmeyen izi çizme
            ad = isimler.get(iz.sinif, str(iz.sinif))
            x1, y1, x2, y2 = (int(v) for v in iz.kutu)
            if not iz.onayli:
                cv2.rectangle(kare, (x1, y1), (x2, y2), GRI, 1)  # aday: ince gri
                continue
            onaylanan[iz.kimlik] = ad
            yk = yaklasma_hesapla(iz.gecmis)
            nedenler = alarm_nedenleri(iz, yk, bolge, gen, yuk, alarm_siniflari, a.ttc_esik)
            if nedenler:
                simdi_alarmda.add(iz.ic_kimlik)
                alarm_metinleri.append(f"#{iz.kimlik} {'+'.join(nedenler)}")
            renk = KIRMIZI if nedenler else (YESIL if iz.sinif in alarm_siniflari else MAVI)
            cv2.rectangle(kare, (x1, y1), (x2, y2), renk, 2)
            metin = f"#{iz.kimlik} {ad} {iz.skor:.2f}"
            # Kutu göreli olarak --min-buyume'den yavaş büyüyorsa (benzer hızla gidiyoruz) süre
            # hesaplanmaz/gösterilmez; yalnızca durum yazılır. Göreli büyüme (ds/dt)/s, piksel
            # hızından bağımsızdır: uzak küçük kutu da yakın büyük kutu da aynı ölçüyle değerlendirilir.
            sure_goster = yk is not None and yk.oran >= a.min_buyume
            if yk is not None:
                ttc_metin = ""
                if yk.ttc is not None and sure_goster:
                    ttc_metin = f" ~{yk.ttc:.0f}s" if yk.tur == "yavas" else f" {yk.ttc:.1f}s"
                metin += f" | {'yavas ' if yk.tur == 'yavas' else ''}{yk.durum}{ttc_metin}"
                if yk.manevra:  # genişlik ve yükseklik farklı hızda değişiyor: dönüş / eğilme
                    metin += " | manevra"
            if a.kenar_esik > 0:
                g_, y_ = boyut_olcer(iz.kutu) if boyut_olcer is not None else (x2 - x1, y2 - y1)
                simdiki = (max(g_, 1) * max(y_, 1)) ** 0.5
                kalan = esige_kalan_sure(yk if sure_goster and yk.tur == "hizli" else None,
                                         simdiki, a.kenar_esik)
                if kalan is not None:
                    metin += " | esik asildi" if kalan == 0.0 else f" | esige {kalan:.1f}s"
            etiket_yaz(kare, metin, x1, max(y1, 20), renk)

        alarm_olayi += len(simdi_alarmda - alarmdaki)
        alarmdaki = simdi_alarmda
        # Alarm, kutunun kırmızıya dönmesiyle gösterilir; alttaki büyük bant yalnızca istenirse çizilir.
        if alarm_metinleri and a.alarm_bandi:
            bant = int(40 * YAZI / 0.5)
            cv2.rectangle(kare, (0, yuk - bant), (gen, yuk), KIRMIZI, -1)
            cv2.putText(kare, "ALARM: " + "  ".join(alarm_metinleri), (10, yuk - bant // 3),
                        cv2.FONT_HERSHEY_SIMPLEX, YAZI * 1.6, BEYAZ, max(2, round(YAZI * 3)), cv2.LINE_AA)

        # FPS = bir kareden ötekine geçen gerçek süre (kamera bekleme + model + çizim dahil).
        # model ms = yalnızca modelin bir kareye harcadığı süre (kartla kıyaslanacak sayı).
        if onceki is not None:
            anlik = 1.0 / max(t0 - onceki, 1e-6)
            fps = anlik if fps == 0 else 0.9 * fps + 0.1 * anlik
        onceki = t0
        cv2.putText(kare, f"FPS {fps:.1f} | model {model_ms:.0f} ms | imgsz {a.imgsz}", (10, int(30 * YAZI / 0.5)),
                    cv2.FONT_HERSHEY_SIMPLEX, YAZI * 1.4, YESIL, max(2, round(YAZI * 3)), cv2.LINE_AA)

        if yayin is not None:
            yayin.gonder(kare)
        if hdmi is not None:
            hdmi.gonder(kare)
        if a.kaydet:
            if boru:
                try:
                    # Video dosyasında bekle (kare atlamayalım), kamerada bekleme:
                    # kayıt yavaşsa canlı tespit yavaşlamasın.
                    kayit_kuyrugu.put((kare, gen, yuk), timeout=None if not kamera else 0.01)
                except queue.Full:
                    dusen["kayit"] += 1
            else:
                if yazici is None:
                    yazici = cv2.VideoWriter(a.kaydet, cv2.VideoWriter_fourcc(*"mp4v"),
                                             video_fps if not kamera else 20.0, (gen, yuk))
                yazici.write(kare)
        if not a.gosterme:
            cv2.imshow(pencere_adi, kare)
            tus = cv2.waitKey(1) & 0xFF
            if tus in (ord("q"), 27):
                break
            if tus == ord("f"):
                tam_ekran = not tam_ekran
                cv2.setWindowProperty(pencere_adi, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if tam_ekran else cv2.WINDOW_NORMAL)
        kare_no += 1
        if a.max_kare and kare_no >= a.max_kare:
            break

    dur.set()
    if okuma_th is not None:
        # Okuyucu kuyrukta put beklerken takılı kalmasın diye kuyruğu boşalt.
        while okuma_th.is_alive():
            try:
                okuma_kuyrugu.get_nowait()
            except queue.Empty:
                pass
            okuma_th.join(timeout=0.05)
    cap.release()
    if kayit_th is not None:
        kayit_kuyrugu.put(None)
        kayit_th.join(timeout=10.0)
    if yazici is not None:
        yazici.release()
    if hdmi is not None:
        hdmi.kapat()
    if not a.gosterme:
        cv2.destroyAllWindows()

    gecen = saat() - baslangic
    toplam_sn = gecen if kamera else kare_no / video_fps
    print("\n--- Özet ---")
    print(f"Kare: {kare_no} | süre: {toplam_sn:.1f} sn | ortalama FPS: {kare_no / max(gecen, 1e-6):.1f}"
          f" | model: {model_ms:.0f} ms/kare (imgsz {a.imgsz})")
    for ad in sorted(set(onaylanan.values())):
        print(f"Onaylanan iz ({ad}): {sum(1 for v in onaylanan.values() if v == ad)}")
    dakika = toplam_sn / 60 if toplam_sn > 0 else 0
    print(f"Alarm olayı: {alarm_olayi}" + (f" | dakikada: {alarm_olayi / dakika:.2f}" if dakika else ""))
    if boru:
        ek = f" | kayıt: {kayit_durum['yazilan']} yazıldı" if a.kaydet else ""
        print(f"Boru hattı: açık | atlanan kare: {dusen['okuma']} (kamerada bayat kare)"
              + (f", kayıtta düşen: {dusen['kayit']}" if a.kaydet else "") + ek)
    else:
        print("Boru hattı: KAPALI (--tek-is-parcacigi)")


if __name__ == "__main__":
    main()
