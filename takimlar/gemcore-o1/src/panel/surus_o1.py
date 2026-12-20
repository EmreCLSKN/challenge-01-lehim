#!/usr/bin/env python3
"""Tarayicidan surus: W/A/S/D elle (basili tut), ESC dur, O otonom (MiniUNet seridi).

T3 Gemstone O1 portu (2026-12-02). Kaynak: ~/meb-otonom-2027/canli/surus.py (Pi, 2026-11-29, sha256 031d4115).
Algoritma (serit_merkezi, PD, viraj, hemzemin, arayuz) AYNI. Degisen yalniz donanim katmani -> "O1:" yorumlari:
  2026-12-08 takim: "29 kasimdaki kodu direk O1'e koy" -> 6-7 Ara serit degisiklikleri kapatildi (PI_29KAS).
  Fark yalniz genislik tablosu: varsayilan O1 7 ARA (Pi tablosu O1 kamerasinda ~2 kat genis), T ile YENI (Pi).
  motor  : Build HAT -> PCA9685 + 4 GeekServo (elle_surus.Robot; kanal 0 sol on, 1 sag on, 2 sol arka, 3 sag arka)
  motor  : 2026-12-05 varsayilan Build HAT + enkoderli PI (RobotBH); MOTOR=pca eski yol
  kamera : Picamera2 (CM3 Wide 102x67) -> IMX219 GStreamer+ISP, tam gorus 640x480 -> orta 640x360 kirpma
  sunucu : 0.0.0.0:8080 -> 127.0.0.1:8084 (POST'ta baslik kontrolu yok; yalniz SSH tuneliyle)
Kartta (root, TIOVX):  ~/meb/otonom/baslat.sh

Emniyet: tarayicidan 0,5 sn sinyal gelmezse (sekme kapandi, Wi-Fi koptu) motorlar durur.
Otonomda serit bulunamazsa durur. Motor eslemesi ve PD ayarlari mecanum_buildhat.py'den.
"""
import base64
import json
import os
import math
import sys
import glob
import subprocess
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import elle_surus  # noqa: E402  O1: PCA9685 surucusu ve kamera boru hatti burada

# 2026-11-25 takim: v6c <-> YOLO26n-seg arasinda canli gecis. Virgulle birden cok model; ilki acilista aktif.
#   surus.py model_v6c.onnx,yolo26n_seg.onnx   -> arayuzde M tusu / MODEL dugmesi
MODELLER = (sys.argv[1] if len(sys.argv) > 1 else "model.onnx").split(",")
from yolo_harita import yolo_girisi, yolo_haritasi  # noqa: E402
import serit_kus  # noqa: E402  2026-12-08 kus bakisi serit uydurma (SERIT_YONTEMI = "kus")
import park   # 2026-12-13 mavi dikdortgene park


def model_adi(yol):
    a = os.path.basename(yol).lower()
    return "YOLO26n" if "yolo" in a else ("v6c" if "v6c" in a else os.path.splitext(os.path.basename(yol))[0])
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8084  # O1

ELLE_HIZ = 40
ELLE_DONUS = 35
OTONOM_HIZ = 50            # 2026-12-16 takim "hizi 50 olacak sekilde ayarla" (once 35). Panelden degisir.
# 2026-12-16 hiz 50 (takim): kazanc x gecikme ~1,7 > 1,57 hiz 35'te bile sinirdaydi; serit sapmasinin donusa etkisi
# hizla orantili -> HIZ_KAZANC_REF ustunde KP/KD REF/hiz ile carpilir (50'de x0,7), viraj hizi VIRAJ_HIZ'i asmaz.
# Benzetim (deney hiz50.py, 5 baslangic, hiz->cm/sn 50'de 0,33 m/s VARSAYIM): goruntu 0,9 sn eskiyken hiz 50 sag
# virajda %32 seritte (her ayarla); 0,4 sn %77; 0,2 sn %98, duz salinim 60 -> 0 der. Yani 50 ancak gecikme duserse.
# Geri: OTONOM_HIZ = 35 (ya da panelden 35), HIZ_KAZANC_REF = None, VIRAJ_HIZ_TAVAN = False.
HIZ_KAZANC_REF = 35
VIRAJ_HIZ_TAVAN = True
KP, KD = 0.55, 0.18        # mecanum_buildhat.py ile ayni (KD adim basina fark)
MAX_DONUS = 45
# 2026-12-08 takim: "robot cok sert donuyor, donus sertligini %50 azalt" -> PD donus komutu (tavanlar dahil) x0,5.
# Kayit 20261208_105137 (276 OTONOM kare): |donus| medyan 19, maks 64, %20'si 45 tavaninda.
DONUS_SERTLIK = 0.3   # 2026-12-08 16:3x takim "donusler cok sert, azalt" (kus+K ilk pist denemesi: donus tavanda +-32, sapma +-320 gidip geliyor). Once 0,5 (11:10 takim %50), ilk 1,0
# 2026-12-16 takim "virajda 0.5 duzde 0.3 olsun": viraj algilaninca sertlik 0,5 (tavan 65 x 0,5 = 32,5; once 19,5).
# Kayit 20261216_112741 sag viraj: sapma +223, donus en cok -16. Geri: VIRAJ_DONUS_SERTLIK = DONUS_SERTLIK
VIRAJ_DONUS_SERTLIK = 0.45   # 2026-12-16 12:2x takim "0.45 yap" (0,55 ile kayit 20261216_121634 sag virajda donus -27, ~70 derece donup sola sapti)
# Viraj algisi: uzak serit ortasi ile yakin serit ortasi arasindaki fark (640 px olcekte).
# Esikler ILK TAHMIN - kayitlardaki "egrilik" degerlerine bakilip ayarlanacak.
VIRAJ_GIRIS_PX = 110      # ileri bakis hatasi (kayit 1: duz +-5, viraj 150-290)
VIRAJ_CIKIS_PX = 60
VIRAJ_KARE = 6             # bu kadar ardisik kare buyuk hata -> viraj (~0,2 sn)
ILERI_BAKIS_SATIR = 50     # 640x360 olcekte hatanin okundugu satir. 2026-12-08 11:4x kamera 11,5 cm/30 derece: iki cizgi yalniz satir 2-94; 11 K karesi: oku 50 std 1,1 px (200'de -105 px, ekstrapolasyon). Once: 8 cm/0 icin 250, Pi 200
YUMUSATMA = 0.5            # hata icin ustel ortalama katsayisi
VIRAJ_HIZ = 28             # mecanum_buildhat OTONOM_VIRAJ_HIZ 32
VIRAJ_MAX_DONUS = 65       # ic teker ters donebilir (pivot)
# 2026-12-16 takim "viraja gelmeden yavaslasin hizi 40 olsun viraj bitince normal hizina donsun".
# Yavas = viraj VEYA |sapma| > YAKLASMA_PX art arda YAKLASMA_KARE kare (kayitlarda viraj basindan ortanca 3 kare,
# ~0,2 sn once; virajsiz karelerin %14'unde de tetikler, bir kismi viraj oncesi). Yavasta hiz min(taban, VIRAJ_YAVAS_HIZ).
# Geri: VIRAJ_YAVAS_HIZ = None (eski: viraj_hizi, hiz 50'de 28).
VIRAJ_YAVAS_HIZ = 40
YAKLASMA_PX, YAKLASMA_KARE = 70, 2
DONUS_DEGISIM = 180        # /sn
OLU_BANT = 12              # px
ISARET_ZAMAN_ASIMI = 0.5   # sn
VARSAYILAN_SERIT_ORAN = 0.45  # tek cizgi gorulurse ilk tahmin: serit genisligi = satirin %90'i

ORTALAMA = np.array([0.485, 0.456, 0.406], np.float32)
SAPMA = np.array([0.229, 0.224, 0.225], np.float32)
RENK = np.zeros((256, 3), np.uint8)
RENK[1] = (120, 120, 120)
RENK[2] = (255, 255, 255)
RENK[3] = (200, 200, 200)
RENK[4] = (0, 200, 255)
RENK[5] = (0, 0, 255)
RENK[6] = (0, 140, 255)
TURUNCU = (26, 122, 255)

durum = {"fps": 0.0, "model_ms": 0.0, "sapma_px": None, "mod": "DUR", "tus": "", "donus": 0.0,
         "oranlar": {}, "pozlama": "", "motor": "bağlanıyor", "uyari": ""}
son_jpeg = None
kilit = threading.Condition()
komut = {"mod": "DUR", "tus": "", "son_isaret": 0.0, "isaret_say": 0, "model": 0,
         "hiz_otonom": OTONOM_HIZ, "hiz_elle": ELLE_HIZ,
         "tablo": 5, "sollama": False}  # 2026-12-08 11:4x: varsayilan O1 30 (once 4 = O1 8 ARA)  # O1: varsayilan geometri  # 2026-11-29: genislik tablosu 1=yeni, 0=eski  # 2026-11-25 takim: arayuzden hiz ayari
HIZ_SINIR = (5, 100)
# 2026-12-14 takim: "O tusuna basinca yesil isik ile baslasin". O -> robot bekler, kamera yesil isigi gorunce surus baslar.
# Olcu gercek isiktan (kayit 20261213_125021, kare 014263+; pistteki direkli isik ~9x12 px): LED'in ortasi beyaza doyuyor,
# cevresinde turkuaz halka var. Kural: halka (YESIL_HSV) + kutusunda en az YESIL_MIN_PX beyaz cekirdek + G-R farki + kucuk ve toplu.
# Ilk surum (buyuk, saf yesil leke >= 60 px) bu isikta en cok 6 px gordu, robot kalkmadi.
YESIL_HSV = ((60, 70, 110), (100, 255, 255))
YESIL_FARK, YESIL_BOY = 75, (5, 45)   # gercek isikta G-R 95-101; kutu kenari en az / en cok px
YESIL_MIN_PX, YESIL_ARDISIK = 8, 3    # gercek isikta cekirdek 17-19 px
# 2026-12-16 takim: "sollamada sari kutuyu bulursa yesil isik gerekmesin". Sollama (L) acik ve kutu seritte
# KUTU_ARDISIK kare gorulduyse O yesil isik beklemeden kalkar. Geri: KUTU_YESIL_YERINE = False
KUTU_YESIL_YERINE = True
# 2026-11-25 takim: hemzemin gecide gelince dur, 3 sn sonra devam et (yalniz OTONOM).
# Tetik: satir >= HZ_BANT_SATIR (12,7 cm / 20 derecede ~28 cm ve yakini) hemzemin orani >= HZ_ESIK, art arda HZ_ARDISIK kare.
# Esik veriden: 732 etiketli karede v6c ile %1 -> hemzeminsiz 698 karede 0 yanlis alarm (pozitif ornek az: 2).
# Bekleme sonrasi HZ_KILIT sn ve hemzemin banttan cikana kadar ayni gecit icin tekrar durmaz.
HZ_BANT_SATIR, HZ_ESIK, HZ_ARDISIK, HZ_BEKLE, HZ_KILIT = 200, 1.0, 3, 3.0, 4.0
# O1: 13 cm / 25 derece / dikey 37,6 derecede ~28 cm -> atan(13/28)=24,9 derece ~ ufkun 25 derece altı = goruntu ortasi.
# satir = 180 + fy*tan(24,9-25) ~ 180 (hesap; olculmedi).
HZ_BANT_SATIR = 180  # 2026-11-25 takim: en az 5, en cok 100
# 2026-12-07 takim: kamera ~yataya kalkti; ekrandaki turuncu (hemzemin bandi) cizginin USTU islenmesin:
# serit taramasi bu satirdan asagisi, kutu da alt kenari bu satirin altindaysa sayilir.
SERIT_UST_SATIR = HZ_BANT_SATIR   # yalniz kutu dedektorunde
# 2026-12-08 takim: 29 Kas Pi seridi geri -> tarama Pi'deki gibi h // 4'te durur (y > h // 4); 150 sinir kapali.
PI_29KAS = True
SERIT_TARAMA_UST = 0               # 2026-12-08 11:4x kamera 11,5 cm/30 derece: ufuk kadraj disinda (hesap -125, olcum -124), cizgiler satir 0-94 -> kesme yok. Once 180 (8 cm/0 icin, takim), Pi 29 Kas 0, 2026-12-07 150
# 2026-12-08 11:4x: Pi 29 Kas taramasi h // 4'te (90 px) duruyordu; bu kamerada cizgiler 0-94 px -> tarama en uste (2026-12-06 ile ayni sebep).
TARAMA_EN_USTE = True
KAYIT_KOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kayitlar")  # O1
KAYIT_ARALIK = 0.1  # sn: hareket varken 10 kare/sn ham goruntu kaydi
# 2026-12-17 takim: "otonomda kayit baslamasin" -> otomatik kare kaydi (jpg + gunluk satiri) yalniz ELLE'de;
# isaret tusu ve panel KAYIT tusu (video) her modda calisir. Geri: OTONOM_KAYIT = True
OTONOM_KAYIT = False
komut_kilit = threading.Lock()


def yesil_isik_px(bgr):
    """Yanan yesil isigin beyaz cekirdek alani (px, 640x360 kare); yanan yesil yoksa 0."""
    m = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), *YESIL_HSV)
    n, et, ist, _ = cv2.connectedComponentsWithStats(m)
    en_az, en_cok = YESIL_BOY
    g, y = ist[:, cv2.CC_STAT_WIDTH], ist[:, cv2.CC_STAT_HEIGHT]
    uygun = (ist[:, cv2.CC_STAT_AREA] >= 20) & (np.minimum(g, y) >= en_az) & (np.maximum(g, y) <= en_cok) & (np.maximum(g, y) <= 2 * np.minimum(g, y))
    en = 0
    for i in np.flatnonzero(uygun):
        if i == 0:          # arka plan
            continue
        x0, y0, w, h = ist[i, :4]
        p = bgr[y0:y0 + h, x0:x0 + w].astype(np.int16)
        if ((p[..., 1] - p[..., 2])[et[y0:y0 + h, x0:x0 + w] == i]).max() >= YESIL_FARK:
            cek = int(((p[..., 1] >= 235) & (p[..., 0] >= 215)).sum())
            pay = max(w, h) // 2     # isik yalniz basina parlar; gunes vuran kenarda beyaz kutunun disina tasar
            b = bgr[max(0, y0 - pay):y0 + h + pay, max(0, x0 - pay):x0 + w + pay]
            if int(((b[..., 1] >= 235) & (b[..., 0] >= 215)).sum()) - cek <= 0.5 * cek:
                en = max(en, cek)
    return en



# 2026-12-07 SOLLAMA (takim): seridin ortasindaki turuncu kutuyu (en 20, boy 30, yuk 27 cm) sol seritten gec.
# Serit 48,3 cm, kesikli cizgi gecilebilir, robot 24x24 cm. Yontem: dur -> sola kay -> ileri git -> saga kay -> takip.
# Hareket enkoder (Build HAT konum paketi, yalniz okuma) + jiro (ICM-20948) ile; kamera yalniz tetik.
# T5 (2026-12-07, t5_odometri.py): ileri 100 enkoder-cm = 108 gercek (x1,08); sola 48 enkoder = 48,5 gercek,
# ~12 cm GERI kayma (sol arka + sag on yarim donuyor), yaw 1,5-2,6 derece. Saga kayma OLCULMEDI.
# Varsayilan KAPALI (komut["sollama"]); panelde L ile ac/kapa.
KUTU_HSV = ((5, 120, 90), (22, 255, 255))   # ILK TAHMIN (OpenCV H 0-180) - kutu onundeyken panelde dogrulanacak
KUTU_MIN_ALAN = 600               # px, 640x360 olcekte
KUTU_SERIT_PX = 170               # kutu merkezi 320 +- bu -> "bizim seritte"
KUTU_TETIK_SATIR = 260            # 2026-12-07 kamera ~yatay (ufuk ~110): kutu ~45 cm (kameradan) -> 110 + 529*tan(16) ~ 260. OLCULMEDI
KUTU_ARDISIK = 3                  # art arda kare
# 2026-12-12 kayit 20261212_123923: pist sonundaki turuncu zemin karesi kutu sanildi (kare 470/484 tetik). Gercek kutu ust
# kenari y 0-10, boy/en 0,86-1,16; zemin karesi y >= 148, boy/en 0,27-0,63. Geri: KUTU_UST_MAX 999, KUTU_EN_BOY_MIN 0
KUTU_UST_MAX = 100
# 2026-12-12 13:2x pistte kutuya carpti (kayit 20261212_131706): kutu yaklastikca merkezi saga kaydi (x 324 -> 529),
# merkez +-KUTU_SERIT_PX kurali alt >= 200'de "serit disi" dedi -> tetik yok. Yeni kural: kutunun yatay araligi robot
# koridoruyla (robot 24 cm + pay, olculmus serit genisligi tablosundan px) kesisiyor mu. Geri: KUTU_KORIDOR = False
KUTU_KORIDOR = True
KUTU_ROBOT_YARI_CM = 16.0          # robot 24 cm / 2 + 4 cm pay
KUTU_EN_BOY_MIN = 0.0   # 2026-12-12 KAPALI: kutu kadraj tepesine tasinca boyu kirpiliyor -> 9 Ara gercek kutuda boy/en 0,61
                        # (alt 174, en 284) elendi. Ust kenar filtresi (KUTU_UST_MAX) iki kayitta da tek basina yetiyor.
SOLLAMA_GUC = 0.40                # 2026-12-12 takim elle sollama (kayit 20261212_123923) elle hiz 40 ile: q 7,4 sn. Once 0,55 (2026-12-07 "yan giderken tekerlekler yavas"), ilk 0,4 (T5)
SOLLAMA_RAMPA = 0.3               # sn, 0 -> guc
# 2026-12-12 13:4x takim: "e q ile yaptigi harekette serit takibinde kullanilan hizin 2 katini kullan". Ilk otomatik
# sollama (kayit 20261212_134135, guc 0,40): KAY 4,8 s, DON 4,5 s, ikisi de kamera ortasiyla bitti, yaw +-4.
# KAY/DON gucu = SOLLAMA_HIZ_KAT x hiz_otonom / 100 (serit takibi ileri_donusla(hiz_otonom) -> teker gucu hiz/100).
# Geri: SOLLAMA_HIZ_KAT = None -> sabit SOLLAMA_GUC.
SOLLAMA_HIZ_KAT = 2.0
# 2026-12-12 15:3x takim: KAY/DON "48 cm'de bitsin" (enkoder artik 100 Hz, 205fee7). Kayit 20261212_152459: 1,9 s'de
# KAY 51-54 cm, DON 49 cm (serit 48,3). Ilk gelen biter: 48 cm / kamera orta / SOLLAMA_KAY_MAX_SURE. Geri: None
SOLLAMA_KAYMA_CM = 48.0
# 2026-12-12 takim "en sonda bir daha hizala yapsin" -> "seride gore". DON, TAKIP sonundaki yonu (serit takibinin
# hizaladigi yon) korur; sonra SON: jiroyla o yone don (|dyaw| <= SON_ACI), kamera serit ortasini gosterdikce yana kay
# (yalniz rota TURUNCU, son 0,5 s medyan, |sapma| < SON_ORTA_PX), SON_OTUR s oturunca biter; en cok SON_MAX s.
# Kameradan aci (serit_geometri) kayitta +-25 derece oynuyor -> yon icin kullanilmiyor, yalniz gunluge yaziliyor.
# Kayit 152459: TAKIP boyunca yaw -8,5 (sinir); DON bas yonune (kutuya dik) donup capraz kaydi -> sag dis cizgi.
# Geri: SON_HIZALA = False ve DON_SERIT_YONU = False (DON yine yaw0).
SON_HIZALA = True
DON_SERIT_YONU = True
SON_ACI = 3.0          # derece
SON_DON = 0.25         # pwm (HIZALA ile ayni)
SON_YANA = 0.30        # pwm (HIZALA ile ayni)
SON_ORTA_PX = 20.0
SON_OTUR = 0.4         # sn
SON_MAX = 5.0          # sn
SOLLAMA_ARA = 0.2                 # sn, asamalar arasi fren
SOLA_CM = 48.0                    # enkoder cm (T5: yanda enkoder = metre)
GEC_CM = 123.0                    # enkoder cm ~ 133 gercek = 40 tetik + 12 geri kayma + 30 kutu + 24 robot + 15 pay + 12 (saga kayma geri, TAHMIN)
SAGA_CM = 48.0                    # simetri varsayimi
SOLLAMA_K_YON = 0.02              # pwm / derece, yon tutma
SOLLAMA_YON_SINIR = 0.2
SOLLAMA_YAW_DUR = 20.0            # derece: asarsa iptal + DUR
# 2026-12-07 12:15 takim: "serit genisligi belli, ona gore saga gitsin, sonra serit takibi yapip tekrar sola gecsin".
# Asamalar: KAY (serit genisligi kadar yana kay, yon jiroyla sabit) -> TAKIP (normal serit takibi, GEC_CM enkoder-ileri)
# -> DON (ayni genislik ters yana). Eski SOLA/GEC/SAGA (kor ileri) kaldirildi.
SOLLAMA_YON = "SOL"               # 2026-12-12 takim: "sol duz sag yapmasi lazim" (once SAG, 2026-12-07). "SAG" yaparsan once saga
KAY_CM = 38.0                     # 2026-12-07 takim: "48 cok fazla, 38 yap" (yanda enkoder = metre, T5)
# 2026-12-07 12:20: panelde teker konumu HIC degismiyor (paket geliyor, konum sabit; jiro calisiyor) -> KAY/DON ve TAKIP
# SUREYLE de biter (hangisi once). T5: 0,4 pwm yanda 48 cm / 5,6 sn = 8,6 cm/sn -> 0,55 pwm ~11,8 cm/sn (TAHMIN, olculmedi).
KAY_SURE = 2.4 * KAY_CM / 37.5     # sn. 2026-12-07 14:35 OLCULDU: T5 saga 38, guc 0.55, yon tutma: 2,4 sn, enkoder 38,2 / metre 37,5 cm,
                                   # ileri +0,4 cm, yaw -0,6; 4 teker 56-61 rpm (esit). Eski tahmin 3,4 sn ~54 cm gidiyordu.
# 2026-12-07 14:55 takim: "patinaj cektigi icin az gidiyor, sonra seride gecemiyor". Ivmeolcer (T6) mesafeyi olcemedi
# (titresim 0,1-0,3 g, kayma ivmesi ~0,05 g; 38 cm'de -18/+2/-36 cm). Kamera ile bitis: KAY/DON en az
# KAMERA_MIN*KAY_SURE surer; sonra serit ortasi |sapma| < ORTA_PX, ORTA_SURE boyunca kalinca biter; en cok KAMERA_MAX*KAY_SURE.
# Kayit 141136 (eski 3,4 sn): orta 2,8-3,1 sn'de yakalandi (~45 cm); 38 cm (2,43 sn) sonunda sapma +25..+63 (yeni seride degil).
SOLLAMA_KAMERA_MIN = 0.8            # KAY_SURE carpani (~1,9 sn, ~30 cm): bundan once eski seridin ortasi gorulur
SOLLAMA_KAMERA_MAX = 1.3            # (2026-12-12: kullanilmiyor, yerine SOLLAMA_KAY_MAX_SURE) patinajda en uzun (~3,2 sn, ~49 cm)
# 2026-12-12 takim "sol duz sag" elle sollama: 0,40 guc ile sola kayma 7,4 sn, saga ~5,7 sn; 9 Ara kaydinda 5,5 / 10,6 sn.
# 2026-12-12 13:5x takim "sureyi yariya indir": 2x hizda (guc 0,70) KAY kamera ortasini bulamadi (kare 6023 sol seridin
# ortasindayken rota SARI, sapma +221) ve 3,4 s'de pistten cikti (2,1 s ortada, 2,6 s dis cizgide). 0,40'ta KAY 4,8 s
# idi; yarisi 2,4 s ama oynatmada 2,4 s'de robot dis cizginin ustunde (kare 6027), ~2,0 s'de sol seridin ortasinda
# (kare 6023) -> takim secti: 1,9 s. Kamera ortayi gormese de sure dolunca biter. SOLLAMA_KAMERA_MIN*KAY_SURE (1,95 s)
# bundan uzun -> bu guc/surede kamera bitisi devre disi, yalniz sure. Once 12,0 s.
SOLLAMA_KAY_MAX_SURE = 1.9         # sn: KAY/DON en cok (sonra DON -> takip / KAY -> TAKIP)
# 2026-12-12 oynatma (4 kayma, 2 kayit): kesikli cizginin ustundeyken sapma 0,4 sn ~0 ("sahte orta") -> eski kosul 0,4-1,8 sn'de
# yanlis bitiyordu. Kapi: once |sapma| >= GECIS_PX (cizgi ustu / yeni serit) gorulsun, sonra |sapma| < ORTA_PX ORTA_SURE boyunca.
# Sonuc: 09 saga 6,3 (takim 5,5) · 09 sola 11,4 (10,6) · 12 sola 7,7 (7,3) · 12 saga 3,5 (4,6, takim ortayi gecti). Geri: GECIS_PX 0, ORTA_PX 20
SOLLAMA_GECIS_PX = 100.0
SOLLAMA_ORTA_PX = 30.0             # 2026-12-12: 20 -> 30 (12 sola: duruyorken sapma 3-29 arasi oynuyor, 20 ile 0,23 sn kaliyordu)
SOLLAMA_ORTA_SURE = 0.25            # sn: tek karelik gecisler bitirmesin
TAKIP_SURE = 5.0                    # sn, serit takibiyle ileri (TAHMIN; enkoder duzelince GEC_CM ile biter)
# 2026-12-07 14:10 takim: "donerken aci kayiyor ve seriti kaybediyor, imu ile duzeltme yapsin". Kayit 140617: KAY sonu
# robot sag kenar cizgisinin dibinde, kamera tek cizgi goruyor -> sapma -80..-137, serit takibi sert sola dondu.
# TAKIP'te jiro siniri: yon, sollamanin basindaki yondan (yaw0) en cok TAKIP_YAW_SINIR sapabilir; asinca geri ceker.
# Serit gorunmezse TAKIP durmaz, jiroyla yaw0 yonunde duz gider. DON da yaw0'a (serit yonu) doner.
TAKIP_YAW_SINIR = 8.0               # derece (TAHMIN)
TAKIP_K_YAW = 4.0                   # donus birimi / derece (donus 45 = MAX_DONUS)
SOLLAMA_K_ILERI = 0.0             # 2026-12-12: O1 enkoderi 48 sn 0 okudu sonra +-36 cm sicradi -> kapali (takim elle yalniz jiro yon tutmayla kaydi). Once 0,02: yana kayarken ileri/geri kaymayi enkoderle sifirla: pwm / cm (T5: 48 cm yanda ~12 cm geri)
SOLLAMA_ILERI_SINIR = 0.15
SOLLAMA_SURE = {"KAY": 8.0, "TAKIP": 15.0, "DON": 8.0, "SOLA": 8.0, "GEC": 12.0, "SAGA": 8.0}   # sn: asarsa iptal + DUR (T5 sola 48: 5,6 sn)
SOLLAMA_KILIT = 3.0               # sn: bitince ayni kutu icin tekrar tetik yok
# 2026-12-12 HIZALA (takim): KAY'dan once kameranin orta dik cizgisi kutuyu ikiye bolsun, robot kutuya dik dursun.
# Once kutunun alt kenari yataylanana kadar don (aci), sonra sol/sag piksel esitlenene kadar yana kay (fark).
# Yalniz donmek yetmez: yana kaymis robot kutuya doner, egik kalir. Yalniz simulasyonda denendi; guc degerleri OLCULMEDI.
SOLLAMA_HIZALA = False            # imx708 blogunda True (KUTU_FX bu kameranin)
SOLLAMA_HIZALA_ACI = 5.0          # derece: |aci| bundan kucukse dik. 2026-12-14 takim "%80 yeter": 3 -> 5
SOLLAMA_HIZALA_FARK = 0.20        # (sag - sol) / toplam: 0,20 = %60 / %40. 2026-12-14 takim "%80 yeter": 0,08 -> 0,20
SOLLAMA_HIZALA_FARK_SAG = 0.60    # kutu SAGDAYKEN pay (%80 sag). 2026-12-14 takim "bunu duz kabul et": kayit 20261214_121116/864, aci 1,7, fark +0,56
                                  # (10 sn salinip bitiremedi). Yalniz sag: robot sola kayarak gecer; kutu soldayken 0,20 kalir.
SOLLAMA_HIZALA_DON = 0.25         # pwm
SOLLAMA_HIZALA_YANA = 0.30        # pwm
SOLLAMA_HIZALA_OTUR = 0.4         # sn: ikisi de tamam kalinca KAY
SOLLAMA_HIZALA_MAX = 5.0          # sn. 2026-12-16 takim "5 saniyede hizalama yapar" (once 10)
# 2026-12-16 (video 90 sn): sure dolunca kutu son 0,5 sn'de goruluyorsa "yeterince iyi" -> KAY'a gecer; kutu yoksa
# eskisi gibi durur ve BEKLER (ESC ile birak). Geri: HIZALA_SURE_DEVAM = False.
HIZALA_SURE_DEVAM = True
KUTU_FX = 276.0                   # px, 640 genislikte (2026-12-09 lens kalibrasyonu)


class _PaketSayaci:
    """2026-12-12: MotorAkisi.paket'in onune sayac (paket hizi teshisi)."""
    def __init__(self, akis):
        self.akis, self.say = akis, 0

    def paket(self, veri):
        self.say += 1
        self.akis.paket(veri)


class Odometri:
    """2026-12-07 sollama: RobotPi motorlarinin konum paketleri (yalniz okuma, pwm'e dokunmaz) + jiro Z.
    Sira sag on, sag arka, sol on, sol arka; robot-ileri isareti sag +, sol - (T5 ile ayni)."""
    ISARET = (1, 1, -1, -1)

    def __init__(self, motorlar):
        from surus_katmani import MotorAkisi, Jiro, R
        self.R = R
        self.akis = [MotorAkisi(m) for m in motorlar]
        # 2026-12-12 takim "saniyede 100 kez olsun": panelde paket araligi 25-233 ms (100 Hz'de 10 ms olmali) ->
        # her motorun gercek paket hizini say. buildhat callback'i WeakMethod tutar -> bagli metot + guclu referans.
        self.sayaclar = [_PaketSayaci(a) for a in self.akis]
        for a, c in zip(self.akis, self.sayaclar):
            a.m.callback(c.paket)
        self._hz_once = (time.monotonic(), [0] * len(self.akis))
        self._hz = [None] * len(self.akis)
        self.kuyruk_atilan = 0
        if KUYRUK_BOSALT:
            threading.Thread(target=self._kuyruk_dongu, daemon=True).start()
        self.jiro = Jiro()
        sapma, gurultu = self.jiro.kalibre()     # 2 sn, robot duruyor olmali (panel acilisi)
        print(f"jiro sapma {sapma:+.3f} d/s, gurultu {gurultu:.3f}", flush=True)
        self.yaw = 0.0                           # derece, + = sola
        threading.Thread(target=self._jiro_dongu, daemon=True).start()

    def _kuyruk_dongu(self):
        """2026-12-16: buildhat cbqueue sinirsiz buyuyor (takim: ~700 bin paket); callback is parcacigi bu yigini
        GIL'le eritirken surusu yavaslatiyor. Konum zaten _conn.data'dan (ODO_TAZE), kuyruktaki eski paketler atilir."""
        while True:
            time.sleep(0.1)
            try:
                q = self.akis[0].m._hat.cbqueue
                if q.qsize() > KUYRUK_SINIR:
                    with q.mutex:
                        n = len(q.queue)
                        q.queue.clear()
                        q.all_tasks_done.notify_all()
                        q.unfinished_tasks = 0
                    self.kuyruk_atilan += n
            except Exception:
                pass

    def _jiro_dongu(self):
        t_once = time.monotonic()
        while True:
            time.sleep(0.005)
            t = time.monotonic()
            self.yaw += self.jiro.hiz_dps() * (t - t_once)
            t_once = t

    def teker_cm(self):
        """Robot-ileri isaretli teker yolu (cm): sag on, sag arka, sol on, sol arka."""
        return [self._konum(a) * s / 360 * 2 * math.pi * self.R * 100 for a, s in zip(self.akis, self.ISARET)]

    # 2026-12-12 takim "calistir olum encoderi": kayit 20261212_141016'da 1622 karenin 23'unde cm degisti, tekerler
    # donerken ~2385 cm'de sabit; paket "yasi" 140 ms ama konum eski. buildhat her paketi sinirsiz cbqueue'ya koyar,
    # callback is parcacigi panel yukunde (GIL) geride kalir -> MotorAkisi dakikalarca eski konumu gorur (sabah
    # 48 s 0, sonra +-36 cm sicrama). Okuyucu is parcacigi en son veriyi _conn.data'ya kuyruksuz yazar -> oradan oku.
    # Geri: ODO_TAZE = False (eski: callback konumu).
    def _konum(self, a):
        if ODO_TAZE:
            try:
                d = a.m._conn.data
                if d and len(d) >= 2:
                    return d[1]
            except Exception:
                pass
        return a.oku()[0]

    def hz(self):
        """Motor basina paket/sn (en az 1 sn aralikla guncellenir)."""
        t = time.monotonic()
        t0, n0 = self._hz_once
        if t - t0 >= 1.0:
            n = [c.say for c in self.sayaclar]
            self._hz = [round((b - a) / (t - t0)) for a, b in zip(n0, n)]
            self._hz_once = (t, n)
        return self._hz

    def kuyruk(self):
        """buildhat callback kuyrugunda bekleyen paket sayisi + bozuk seri satir (teshis)."""
        try:
            h = self.akis[0].m._hat
            # bozuk = ayristirilamayan satir + 2026-12-15 MotorAkisi'nin atladigi kisa paket
            return h.cbqueue.qsize(), getattr(h, "bozuk_satir", 0) + sum(getattr(a, "kisa", 0) for a in self.akis)
        except Exception:
            return None, None


ELLE_JIRO = True             # 2026-12-07: elle W/S/Q/E'de jiro yon tutma
MOTOR_AKIS_SINIR = 1.0       # 2026-12-15: sn; 100 Hz akista en eski paket bundan eskiyse panelde "AKIS KESIK"
ODO_TAZE = True              # 2026-12-12: enkoder konumu buildhat _conn.data'dan (callback kuyrugu geride kaliyor)
KUYRUK_BOSALT = True         # 2026-12-16: cbqueue KUYRUK_SINIR'i asinca bosaltilir (ODO_TAZE ile konum etkilenmez). Geri: False
KUYRUK_SINIR = 200
ELLE_K_YON = 0.02            # pwm / derece (sollama ile ayni)
ELLE_YON_SINIR = 0.2

# 2026-12-10 takim: "panelde MiniUnet ve Mecanum olsun, ordan secebileyim; motorlari guncelle" + "ordaki kodlari neden
# tasimadin, 1 fps olsa bile tasi". "MECANUM" = Pi'deki iki surec aynen: serit algisi 026 OpenCV hatti (ayri surec
# serit026_servis.py; kartta ~1 sn/kare olculdu, bu kamerada kalibre edilmedi: oynatmada seritte sapma +-110-125 px) +
# mecanum_buildhat.py otonom_thread surusu (duzde ileri_yanal, virajda ileri_donusla, hiz 45 / viraj 32, PD turevi
# saniye basina, tanh tavan, guven < 0,35 dur, hemzemin satir >= 340 -> 5 sn bekle + 3 sn duz gecis, elle jiro yok).
# "PANEL" = MiniUNet + panel surusu (varsayilan, degismedi).
SURUS_SECENEK = ("PANEL", "MECANUM")
MEC_TABAN_HIZ, MEC_VIRAJ_HIZ = 45, 32
MEC_KP, MEC_KD = 0.55, 0.18
MEC_MAX_DONUS_DUZ, MEC_MAX_DONUS_VIRAJ = 45, 65
MEC_DONUS_DEGISIM = 180      # /sn
MEC_OLU_BANT = 12            # px
MEC_MIN_GUVEN = 0.35
# Pi 0,4 sn (Pi'de serit betigi bundan hizliydi). Kartta 026 ~1 sn/kare: 0,4 ile robot her saniyenin %60'inda durur.
# Esdeger kural "bir sonraki sonuc gecikirse dur" -> 1,5 sn (= ~1,5 kare). Pi'nin aynisi icin 0.4 yap.
MEC_VERI_ZAMAN_ASIMI = 1.5
MEC_HZ_DUR_SATIR, MEC_HZ_BEKLE, MEC_HZ_GECIS_HIZ, MEC_HZ_GECIS_SURE = 340, 5.0, 35, 3.0


class Serit026:
    """serit026_servis.py surecini besler: bostayken son kareyi yollar, sonucu durum["mec"]'e yazar (t = monotonic)."""

    def __init__(self):
        import subprocess
        yol = os.path.join(os.path.dirname(os.path.abspath(__file__)), "serit026_servis.py")
        self.p = subprocess.Popen([sys.executable, "-u", yol], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.son, self.olay = None, threading.Event()
        threading.Thread(target=self._dongu, daemon=True).start()

    def ver(self, bgr):
        self.son = bgr
        self.olay.set()

    def _dongu(self):
        satir = self.p.stdout.readline()                       # {"hazir": true}
        if not satir:
            durum["mec"] = {"hata": "serit026_servis acilmadi", "guven": 0.0, "t": time.monotonic()}
            return
        while True:
            self.olay.wait()
            self.olay.clear()
            kare = self.son
            if kare is None or kare.shape != (360, 640, 3):
                continue
            try:
                self.p.stdin.write(np.ascontiguousarray(kare).tobytes())
                self.p.stdin.flush()
                satir = self.p.stdout.readline()
            except (BrokenPipeError, OSError):
                satir = b""
            if not satir:
                durum["mec"] = {"hata": "serit026_servis kapandi", "guven": 0.0, "t": time.monotonic()}
                return
            s = json.loads(satir)
            s["t"] = time.monotonic()
            gor = s.pop("gor", None)                           # cizimler ayri: gunluge girmesin
            if gor:
                MEC_GOR.update({k: cv2.imdecode(np.frombuffer(base64.b64decode(v), np.uint8), cv2.IMREAD_COLOR)
                                for k, v in gor.items()})
            durum["mec"] = s


_serit026 = {"s": None}   # ilk MECANUM seciminde baslar
MEC_GOR = {}              # 026 cizimleri (BINDIR / MASKE); durum disinda: /durum JSON'a girmesin


def mec_adim(robot, sl, t, dt):
    """mecanum_buildhat.py otonom_thread'in bir adimi (026 sonucu durum["mec"] ile). Donus: uygulanan donus."""
    v = durum.get("mec")
    yas = None if not v else t - v.get("t", 0.0)
    if v is None or "hata" in v or yas > MEC_VERI_ZAMAN_ASIMI:
        robot.dur()
        sl.update(mec_once=None, mec_donus=0.0)
        durum["uyari"] = "MECANUM: 026 sonucu yok" + (f" ({v.get('hata')})" if v and "hata" in v else
                                                       f" / eski ({yas:.1f} sn)" if yas is not None else "")
        return 0.0
    gecit = sl.get("mec_gecit", "YOK")
    if gecit == "YOK" and v.get("hemzemin") and v.get("hemzemin_satir", -1) >= MEC_HZ_DUR_SATIR:
        gecit = "BEKLIYOR"
        sl["mec_gecit_t"] = t
    if gecit == "BEKLIYOR":
        robot.dur()
        sl.update(mec_once=None, mec_donus=0.0)
        if t - sl["mec_gecit_t"] >= MEC_HZ_BEKLE:
            gecit, sl["mec_gecis_t"] = "GECILIYOR", t
        sl["mec_gecit"] = gecit
        durum["uyari"] = f"MECANUM HEMZEMİN: {max(0.0, MEC_HZ_BEKLE - (t - sl['mec_gecit_t'])):.1f} sn bekle"
        return 0.0
    if gecit == "GECILIYOR":
        if not v.get("hemzemin") or t - sl["mec_gecis_t"] > MEC_HZ_GECIS_SURE:
            gecit = "YOK"
        else:
            sl["mec_gecit"] = gecit
            mec_karisim(robot, MEC_HZ_GECIS_HIZ, 0.0, yanal=False)
            sl.update(mec_once=None, mec_donus=0.0)
            durum["uyari"] = "MECANUM HEMZEMİN: geçiliyor"
            return 0.0
    sl["mec_gecit"] = gecit
    if v.get("guven", 0.0) < MEC_MIN_GUVEN:
        robot.dur()
        sl.update(mec_once=None, mec_donus=0.0)
        durum["uyari"] = f"MECANUM: güven %{100 * v.get('guven', 0):.0f} < %{100 * MEC_MIN_GUVEN:.0f} → dur"
        return 0.0
    hata = v["sapma"]                                 # Pi isareti: > 0 = serit solda -> sola (donus > 0)
    if abs(hata) < MEC_OLU_BANT:
        hata = 0.0
    once = sl.get("mec_once")
    turev = 0.0 if once is None else (hata - once) / max(dt, 1e-3)
    sl["mec_once"] = hata
    viraj = v.get("viraj", "DUZ") != "DUZ"
    taban, mx = (MEC_VIRAJ_HIZ, MEC_MAX_DONUS_VIRAJ) if viraj else (MEC_TABAN_HIZ, MEC_MAX_DONUS_DUZ)
    hedef = mx * math.tanh((MEC_KP * hata + MEC_KD * turev) / mx)
    adim = MEC_DONUS_DEGISIM * dt
    donus = max(sl.get("mec_donus", 0.0) - adim, min(sl.get("mec_donus", 0.0) + adim, hedef))
    sl["mec_donus"] = donus
    mec_karisim(robot, taban, donus, yanal=not viraj)
    durum["uyari"] = ""
    return donus


def mec_karisim(robot, hiz, donus, yanal):
    """mecanum_buildhat.py ileri_donusla / ileri_yanal (donus > 0 = sola). Siralama sag on, sag arka, sol on, sol arka;
    isaretler Pi ile ayni (RobotPi). Dogrusallastirma yok (Pi'de yoktu)."""
    h, y = hiz / 100, donus / 100
    v = [h + y, h - y, -h + y, -h - y] if yanal else [h + y, h + y, -h + y, -h + y]
    e = max(abs(x) for x in v)
    if e > 1.0:
        v = [x / e for x in v]
    try:
        robot.pwm(*v, ham=True)
    except TypeError:   # ham secenegi olmayan robot siniflari
        robot.pwm(*v)


def sollama_pwm(robot, vx, vy, w, ham=True):
    """Mecanum X: vx ileri, vy > 0 sola, w > 0 sola donus (-1..1). surus_katmani.kinematik ile ayni isaretler."""
    t = {"sol_on": vx - vy - w, "sag_on": vx + vy + w, "sol_arka": vx + vy - w, "sag_arka": vx - vy + w}
    e = max(1.0, max(abs(v) for v in t.values()))
    try:
        robot.pwm(t["sag_on"] / e, t["sag_arka"] / e, -t["sol_on"] / e, -t["sol_arka"] / e, ham=ham)
    except TypeError:   # ham secenegi olmayan robot siniflari
        robot.pwm(t["sag_on"] / e, t["sag_arka"] / e, -t["sol_on"] / e, -t["sol_arka"] / e)


def _kutu_koridorda(x, w, alt):
    """2026-12-12: kutu [x, x+w] robotun gececegi koridorla (320 +- yari) kesisiyor mu; yari = serit genisligi (px, tablo) x robot/serit."""
    yari = float(beklenen_genislik(min(alt, 359))) * KUTU_ROBOT_YARI_CM / SERIT_CM
    return x < 320 + yari and x + w > 320 - yari


def _kutu_acisi(dolu):
    """dolu: kutu parcasi (yarim cozunurluk, bool). On yuzun alt kenarindan robotun kutuya gore acisi (derece, + = sola
    yamuk). Alt kenar = en cok sutunun oturdugu dogru (yan yuz daha kisa parca). Gorunmuyorsa None."""
    h = dolu.shape[0]
    sutun = np.flatnonzero(dolu.any(0))
    alt = h - 1 - np.argmax(dolu[::-1][:, sutun], 0)
    ic = alt < h - 2                                   # kadraj dibine deyen sutunda kenar gorunmuyor
    if ic.sum() < 20:
        return None
    u, v = 2.0 * sutun[ic] + 1 - 320, 2.0 * alt[ic] + 1.5
    i = np.linspace(0, len(u) - 1, 40).astype(int)
    a, b = np.meshgrid(i, i)
    a, b = a[b - a >= len(u) // 4], b[b - a >= len(u) // 4]
    if not len(a):
        return None
    egim = (v[b] - v[a]) / (u[b] - u[a])
    ic_say = np.abs(v[None, :] - v[a][:, None] - egim[:, None] * (u[None, :] - u[a][:, None])) <= 2.5
    en = ic_say[int(np.argmax(ic_say.sum(1)))]
    if en.sum() < 20:
        return None
    s, c = np.polyfit(u[en], v[en], 1)
    u0 = float(u[en].mean())
    # 2026-12-14 takim "duzelt": ufuk lens kalibrasyonundan (once tablo 7'nin -14'u: 12 derece yamuk 8 okunuyordu; benzetimde hata 4,1 -> 0,3)
    ufuk = GENISLIK_O1_KALIBRE[1]
    dv = s * u0 + c - ufuk
    cos_e = KUTU_FX / math.hypot(KUTU_FX, 180 - ufuk)
    return math.degrees(math.atan(KUTU_FX * s / (cos_e * (dv - s * u0))))


def kutu_bul(bgr, m=None):
    """Turuncu kutu: yarim cozunurlukte HSV esigi, en buyuk parca. 640x360 koordinat dondurur.
    2026-12-07: kamera yataya kalkinca odadaki turuncu cop kutusu da gorunuyor -> m (sinif haritasi) verilirse
    kutunun alt kenarinin hemen alti pist (yol/cizgi/kesikli) olmali ("zeminde")."""
    k = cv2.cvtColor(bgr[::2, ::2], cv2.COLOR_BGR2HSV)
    mk = cv2.inRange(k, KUTU_HSV[0], KUTU_HSV[1])
    mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, etiket, st, _ = cv2.connectedComponentsWithStats(mk, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (int(v) * 2 for v in st[i][:4])
    alan = int(st[i][4]) * 4
    if alan < KUTU_MIN_ALAN:
        return None
    zemin = 1.0
    if m is not None:
        gh, gw = m.shape
        y0 = min(gh - 1, int((y + h + 4) * gh / 360))
        y1 = min(gh, y0 + max(1, gh // 30))
        bant = m[y0:y1, int(x * gw / 640):max(int(x * gw / 640) + 1, int((x + w) * gw / 640))]
        zemin = float(np.isin(bant, (1, 2, 3)).mean()) if bant.size else 0.0
    dolu = etiket == i
    # Parlak zemin kutuyu yansitir (kare 216: kutu V~230, yansima V~105, esik 90) -> olcumde yalniz parlak piksel.
    # Tetik ve kutu cercevesi (yukaridaki x/y/w/h) degismez.
    parlak = k[:, :, 2]
    # 2026-12-13: esik sutun sutun (kutunun bir yani golgede olabilir; yansima ayni sutunda kutunun ALTINDA kalir)
    _s = np.flatnonzero(dolu.any(0))
    _p = np.where(dolu[:, _s], parlak[:, _s], 0)
    _ust = np.sort(_p, 0)[::-1]                        # sutunun parlak pikselleri
    _n = dolu[:, _s].sum(0)
    _yon = np.zeros(dolu.shape[1], np.float32)
    _yon[_s] = 0.7 * _ust[(_n * 0.25).astype(int), np.arange(len(_s))]
    dolu = dolu & (parlak >= _yon)
    sutun = dolu.sum(0)                                # orta dik cizginin (x = 320) solundaki / sagindaki piksel
    sol, sag = int(sutun[:160].sum()) * 4, int(sutun[160:].sum()) * 4
    aci = None if x <= 2 or x + w >= 638 else _kutu_acisi(dolu)   # kenardan kesik kutuda aci guvenilmez (75 dereceye kadar)
    return {"x": x, "y": y, "w": w, "h": h, "alan": alan, "alt": y + h, "zemin": round(zemin, 2),
            "sol": sol, "sag": sag, "fark": round((sag - sol) / (sag + sol), 3),
            "aci": None if aci is None else round(aci, 1), "t": time.monotonic(),
            "dik": y < KUTU_UST_MAX and h >= KUTU_EN_BOY_MIN * w,
            "seritte": (_kutu_koridorda(x, w, y + h) if KUTU_KORIDOR else abs(x + w // 2 - 320) < KUTU_SERIT_PX)
                       and zemin >= 0.5 and y + h >= SERIT_UST_SATIR
                       and y < KUTU_UST_MAX and h >= KUTU_EN_BOY_MIN * w}


def hiz_kazanc(taban):
    """2026-12-16: HIZ_KAZANC_REF ustunde PD kazanci REF/hiz (hiz 50 -> 0,7); altinda 1."""
    return min(1.0, HIZ_KAZANC_REF / taban) if HIZ_KAZANC_REF and taban > 0 else 1.0


def viraj_hizi(taban):
    """Virajda hiz: eski oran 28/35 (hiz 35 -> 28); VIRAJ_HIZ_TAVAN ile VIRAJ_HIZ'i asmaz (hiz 50 -> 28, 40 degil)."""
    if VIRAJ_YAVAS_HIZ:                  # 2026-12-16 takim: virajda 40
        return min(taban, VIRAJ_YAVAS_HIZ)
    v = round(taban * VIRAJ_HIZ / 35)
    return min(v, VIRAJ_HIZ) if VIRAJ_HIZ_TAVAN else v


def hizala_adim(robot, sl, teker, yaw, t):
    """Kutuya dik dur, sonra orta cizgi kutuyu ikiye bolsun. Tamamlaninca KAY'a gecer (yaw0 = hizali yon)."""
    gecen = t - sl["t0"]
    k = durum.get("kutu")

    def yaz_durum(metin):
        durum["sollama_durum"] = metin
        durum["uyari"] = "SOLLAMA: " + metin

    if gecen >= SOLLAMA_HIZALA_MAX and HIZALA_SURE_DEVAM and k and t - k.get("t", t) <= 0.5:
        sl.pop("hizali_t", None)
        sl.update(asama="KAY", t0=t + SOLLAMA_ARA, bas=teker, yaw0=yaw)
        durum["hizala_sure_doldu"] = durum.get("hizala_sure_doldu", 0) + 1
        yaz_durum(f"HIZALA {SOLLAMA_HIZALA_MAX:.0f} sn doldu → yeterince iyi, KAY")
        return
    if gecen >= SOLLAMA_HIZALA_MAX:
        robot.dur()
        yaz_durum(f"HIZALA olmadı ({SOLLAMA_HIZALA_MAX:.1f} sn) → bekliyor (ESC ile bırak)")
        return
    kesik = bool(k) and (k["x"] <= 2 or k["x"] + k["w"] >= 638)
    if gecen < 0 or not k or (k.get("aci") is None and not kesik) or t - k.get("t", t) > 0.5:
        robot.dur()
        sl.pop("hizali_t", None)
        yaz_durum(f"HIZALA {max(0.0, gecen):.1f} sn · kutunun alt kenarı bekleniyor")
        return
    aci, fark = k["aci"], k["fark"]
    donmeli = aci is not None and abs(aci) > SOLLAMA_HIZALA_ACI          # aci yok = kutu kesik: once yana kayip ortala
    w = -math.copysign(SOLLAMA_HIZALA_DON, aci) if donmeli else 0.0      # sola yamuk -> saga don
    vy = -math.copysign(SOLLAMA_HIZALA_YANA, fark) if not w and not -SOLLAMA_HIZALA_FARK <= fark <= SOLLAMA_HIZALA_FARK_SAG else 0.0   # kutu sagda -> saga
    yaz_durum(f"HIZALA {gecen:.1f} sn · açı {'?' if aci is None else format(aci, '+.1f')} · sol %{50 - 50 * fark:.0f} sağ %{50 + 50 * fark:.0f}")
    if w or vy or aci is None:
        sl.pop("hizali_t", None)
        sollama_pwm(robot, 0.0, vy, w)
        return
    robot.dur()
    if t - sl.setdefault("hizali_t", t) >= SOLLAMA_HIZALA_OTUR:
        sl.pop("hizali_t")
        sl.update(asama="KAY", t0=t + SOLLAMA_ARA, bas=teker, yaw0=yaw)


def sollama_adim(robot, odo, sl, t):
    """Surus dongusunden (20 Hz) cagrilir. Donus: "takip" -> bu adimda normal serit takibi calissin;
    None -> motorlari sollama yonetti."""
    teker, yaw = odo.teker_cm(), odo.yaw
    if not sl["asama"]:
        sl.pop("hizali_t", None)
        sl.update(asama="HIZALA" if SOLLAMA_HIZALA else "KAY", t0=t + SOLLAMA_ARA, bas=teker, yaw0=yaw)
        durum["sollama_say"] = durum.get("sollama_say", 0) + 1
        durum["sollama_tam"] = False
    if sl["asama"] == "HIZALA":
        hizala_adim(robot, sl, teker, yaw, t)
        return None
    if sl["asama"] == "SON":
        son_hizala_adim(robot, sl, yaw, t)
        return None
    asama = sl["asama"]
    d = [a - b for a, b in zip(teker, sl["bas"])]           # sag on, sag arka, sol on, sol arka
    ileri = sum(d) / 4
    sol = (d[0] - d[1] - d[2] + d[3]) / 4
    dyaw = yaw - sl["yaw0"]
    disa = 1.0 if SOLLAMA_YON == "SOL" else -1.0             # KAY'da sola (+) mi saga (-) mi
    kayma_cm = SOLLAMA_KAYMA_CM if SOLLAMA_KAYMA_CM else KAY_CM
    hedef = {"KAY": kayma_cm, "TAKIP": GEC_CM, "DON": kayma_cm}[asama]
    gidilen = {"KAY": disa * sol, "TAKIP": ileri, "DON": -disa * sol}[asama]
    durum["sollama_durum"] = f"{asama} {t - sl['t0']:.1f} sn · enkoder {gidilen:.0f}/{hedef:.0f} cm · yaw {dyaw:+.1f}"
    durum["uyari"] = "SOLLAMA: " + durum["sollama_durum"]
    hata = f"yaw {dyaw:+.0f} derece" if asama != "TAKIP" and abs(dyaw) > SOLLAMA_YAW_DUR else (
        None)
    if hata:
        robot.dur()
        with komut_kilit:
            komut["mod"], komut["tus"] = "DUR", ""
            komut["otonom_kilit"] = durum["otonom_kilit"] = True   # 2026-12-13: yoksa tarayici 0,15 sn'de OTONOM'a dondurur
        sl["asama"] = ""
        durum["sollama_durum"] = "iptal: " + hata
        durum["uyari"] = f"SOLLAMA İPTAL: {hata} → DUR"
        return None
    gecen = t - sl["t0"]
    if asama == "TAKIP":
        bitti = gidilen >= hedef or gecen >= TAKIP_SURE
    else:   # KAY / DON: kamera ortaladi mi (enkoder patinaji goremez, panelde de donuk)
        sp = durum.get("sapma_px")
        if sp is not None and abs(sp) >= SOLLAMA_GECIS_PX:   # 2026-12-12: cizgi ustu / yeni serit goruldu
            sl["gecis"] = True
        if gecen >= SOLLAMA_KAMERA_MIN * KAY_SURE and sl.get("gecis") and sp is not None and abs(sp) < SOLLAMA_ORTA_PX:
            sl.setdefault("orta_t", t)
        else:
            sl.pop("orta_t", None)
        ortalandi = "orta_t" in sl and t - sl["orta_t"] >= SOLLAMA_ORTA_SURE
        mesafe = bool(SOLLAMA_KAYMA_CM) and gidilen >= SOLLAMA_KAYMA_CM
        bitti = ortalandi or mesafe or gecen >= SOLLAMA_KAY_MAX_SURE
        durum["sollama_durum"] += (" · kamera orta" if ortalandi else " · mesafe" if mesafe else
                                   " · süre sınırı" if bitti else "")
    if bitti:
        sl.pop("orta_t", None)
        sl.pop("gecis", None)
        robot.dur()
        sonraki = {"KAY": "TAKIP", "TAKIP": "DON", "DON": "SON" if SON_HIZALA else ""}[asama]
        sl.setdefault("kayit", []).append((asama, round(ileri, 1), round(sol, 1), round(dyaw, 1)))
        if sonraki:
            sl.update(asama=sonraki, t0=t + SOLLAMA_ARA, bas=teker)   # yaw0 ayni kalir: DON serit yonune doner
            if sonraki == "DON" and DON_SERIT_YONU:   # 2026-12-12: TAKIP sonu = serit takibinin hizaladigi yon
                sl["yaw0"] = yaw
            if sonraki == "SON":
                sl.pop("son_sap", None)
                sl.pop("son_t", None)
        else:
            sl.update(asama="", kilit=t + SOLLAMA_KILIT)
            durum["sollama_durum"] = "bitti → şerit takibi"
            durum["sollama_tam"] = True              # 2026-12-13: park artik baslayabilir
            durum["sollama_son"] = sl.pop("kayit")
        return None
    if asama == "TAKIP":
        return "takip" if t >= sl["t0"] else None
    guc = SOLLAMA_GUC if SOLLAMA_HIZ_KAT is None else min(1.0, SOLLAMA_HIZ_KAT * komut["hiz_otonom"] / 100)
    g = guc * max(0.0, min(1.0, (t - sl["t0"]) / SOLLAMA_RAMPA))
    w = max(-SOLLAMA_YON_SINIR, min(SOLLAMA_YON_SINIR, -SOLLAMA_K_YON * dyaw))
    # yon: IMU (jiro yaw) ile sabit; ileri/geri: enkoder ortalamasi ile 0'da (yana kayarken geri kaymasin)
    vx = max(-SOLLAMA_ILERI_SINIR, min(SOLLAMA_ILERI_SINIR, -SOLLAMA_K_ILERI * ileri)) if g > 0 else 0.0
    sollama_pwm(robot, vx, g * (disa if asama == "KAY" else -disa), w)


def son_hizala_adim(robot, sl, yaw, t):
    """2026-12-12 sollama sonu: TAKIP sonundaki serit yonune (yaw0) don, sonra kamera serit ortasina yana kay."""
    gecen = t - sl["t0"]
    dyaw = yaw - sl["yaw0"]
    sp, rota = durum.get("sapma_px"), str(durum.get("rota") or "")
    tampon = sl.setdefault("son_sap", [])
    if sp is not None and rota.startswith("TURUNCU"):
        tampon.append((t, sp))
    tampon[:] = [q for q in tampon if t - q[0] <= 0.5]
    med = float(np.median([q[1] for q in tampon])) if len(tampon) >= 3 else None

    def bitir(neden):
        robot.dur()
        sl.setdefault("kayit", []).append(("SON", round(dyaw, 1), None if med is None else round(med, 1), neden))
        sl.update(asama="", kilit=t + SOLLAMA_KILIT)
        durum["sollama_durum"] = f"bitti ({neden}) → şerit takibi"
        durum["sollama_tam"] = True                  # 2026-12-13: park artik baslayabilir
        durum["uyari"] = "SOLLAMA: " + durum["sollama_durum"]
        durum["sollama_son"] = sl.pop("kayit")

    durum["sollama_durum"] = (f"SON {max(0.0, gecen):.1f} sn · yaw {dyaw:+.1f} · şerit ortası "
                              f"{'?' if med is None else format(med, '+.0f')} px")
    durum["uyari"] = "SOLLAMA: " + durum["sollama_durum"]
    if gecen < 0:
        robot.dur()
        return
    if gecen >= SON_MAX:
        bitir("süre")
        return
    if abs(dyaw) > SON_ACI:                       # once yon: dyaw > 0 = sola donuk -> saga don
        sl.pop("son_t", None)
        sollama_pwm(robot, 0.0, 0.0, -math.copysign(SON_DON, dyaw))
        return
    if med is not None and abs(med) > SON_ORTA_PX:   # sapma > 0 = serit ortasi sagda -> saga kay (vy < 0)
        sl.pop("son_t", None)
        w = max(-SOLLAMA_YON_SINIR, min(SOLLAMA_YON_SINIR, -SOLLAMA_K_YON * dyaw))
        sollama_pwm(robot, 0.0, -math.copysign(SON_YANA, med), w)
        return
    robot.dur()
    if med is None:                               # serit gorunmuyor: bekle (sure sinirina kadar)
        sl.pop("son_t", None)
        return
    if t - sl.setdefault("son_t", t) >= SON_OTUR:
        bitir("hizalı")


class Robot:
    """O1: Build HAT yerine PCA9685. pwm(a,b,c,d) sirasi ve isaretleri Pi ile ayni:
    sag on, sag arka, sol on, sol arka; Build HAT'te sag + = ileri, sol - = ileri (ayna).
    elle_surus.Robot.sur() 'ileri = +' ister -> sol tarafin isareti cevrilir. Adimlar takimin
    olcumu: CW 830-950, DUR 965, CCW 980-1100 (elle_surus.adim)."""

    def __init__(self):
        from smbus2 import SMBus
        self.pca = elle_surus.Robot(SMBus(elle_surus.BUS))
        self.son = None

    def pwm(self, a, b, c, d):
        v = tuple(round(max(-1.0, min(1.0, x)), 3) for x in (a, b, c, d))
        if v == self.son or (self.son == "KILL" and not any(v)):  # KILL: yeni hareket komutuna kadar sinyalsiz kal
            return
        self.pca.sur({"sag_on": v[0], "sag_arka": v[1], "sol_on": -v[2], "sol_arka": -v[3]})
        self.son = v

    def dur(self):
        self.pwm(0, 0, 0, 0)

    def kill(self):
        """2026-12-03 takim: Bosluk = motorlari kill. 4 kanala PCA9685 FULL_OFF (darbe yok, 965 bile degil).
        Surus dongusunu beklemeden HTTP isteginde hemen yazilir; W/A/S/D veya O gelene kadar sinyalsiz kalir."""
        with self.pca.kilit:
            for k in elle_surus.MOTORLAR.values():
                self.pca.bus.write_i2c_block_data(elle_surus.ADRES, elle_surus.LED0 + 4 * k, [0, 0, 0, 0x10])
                self.pca.son[k] = "KILL"
        self.son = "KILL"

    def ileri_donusla(self, hiz, donus):
        """donus > 0 = sola (mecanum_buildhat.py ile ayni)."""
        h, y = hiz / 100, donus / 100
        v = [h + y, h + y, -h + y, -h + y]
        e = max(abs(x) for x in v)
        if e > 1:
            v = [x / e for x in v]
        self.pwm(*v)


# 2026-12-07 16:00 takim: "motorlar tersine yavas donuyor" -> motor dogrusallastirma (panelde ac/kapa, varsayilan KAPALI).
# Olcum olcum_pwm.csv (2026-12-05, tekerler HAVADA, ham motor yonu, rpm): dusuk gucte motorlar cok farkli
# (pwm 0,10: sol arka 4,8 / sol on 27 rpm). Acikken komut x (-1..1) -> hedef rpm = x * DOGRUSAL_EGIM (tavan
# DOGRUSAL_TAVAN), her motor KENDI tablosundan o rpm'i veren pwm'i alir: olu bolge kalkar, motorlar esitlenir.
# Yerde yukte olculmedi. Sollama (KAY/DON) bu ceviriyi KULLANMAZ (sureleri cevirisiz olculdu).
DOGRUSAL = False
DOGRUSAL_EGIM = 305.0      # rpm / birim komut: ortalama motorun 0,4'teki hizi (~122 rpm) korunur
DOGRUSAL_TAVAN = 165.0     # rpm (en zayif motorun tavani ~168)
_PWM_ADIM = (0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70)
_RPM_TABLO = {   # port: (+ yon rpm, - yon |rpm|) _PWM_ADIM sirasiyla
    "D": ((27.0, 52.7, 70.8, 101.0, 125.2, 142.4, 154.5, 171.3), (26.0, 54.5, 72.8, 107.4, 129.2, 146.3, 159.3, 175.3)),
    "C": ((4.8, 12.6, 42.1, 83.1, 112.3, 132.9, 147.4, 165.3), (6.5, 20.3, 45.1, 88.0, 117.7, 137.5, 153.0, 170.3)),
    "B": ((17.0, 41.7, 62.0, 96.8, 119.9, 138.5, 151.5, 168.6), (9.9, 36.3, 62.7, 99.9, 124.5, 142.8, 156.0, 172.2)),
    "A": ((14.0, 46.0, 63.9, 96.7, 121.1, 140.4, 153.1, 170.2), (14.8, 45.4, 67.7, 101.7, 126.1, 144.7, 157.0, 173.9)),
}


def dogrusal_pwm(port, x):
    if abs(x) < 0.02:
        return 0.0
    hedef = min(DOGRUSAL_TAVAN, abs(x) * DOGRUSAL_EGIM)
    rpm = _RPM_TABLO[port][0 if x > 0 else 1]
    p = float(np.interp(hedef, (0.0,) + rpm, (0.0,) + _PWM_ADIM))
    return p if x > 0 else -p


# 2026-12-12 enkoder teshisi: panelde motor basina 9 paket/sn (100 olmali); ttyS3'ten 0,5 sn'de 1,1 MB (63 bin
# satir) okunmamis veri bosaldi -> buildhat okuyucusu (pyserial readline = her bayt icin ayri read(1)) panel yukunde
# saniyede ~36 satir isleyebiliyor, gelen 400 satir/sn kernel tamponunda birikiyor; odometri dakikalarca eski konumu
# goruyor. Tamponlu okuyucu: bekleyen tum baytlari tek read ile al, satirlara bol. Zaman asiminda readline gibi
# eldeki yarim satiri dondurur (firmware yukleme istemi icin). Geri: BH_HIZLI_OKU = False.
BH_HIZLI_OKU = True


def _bh_hizli_oku(self):
    import serial
    tampon = self.__dict__.setdefault("_hizli_tampon", bytearray())
    while True:
        i = tampon.find(b"\n")
        if i >= 0:
            satir = bytes(tampon[:i + 1])
            del tampon[:i + 1]
            return satir.decode("utf-8", "ignore").strip()
        try:
            n = self.ser.in_waiting
            parca = self.ser.read(n if n > 0 else 1)
        except serial.SerialException:
            return ""
        if not parca:   # zaman asimi: readline gibi eldekini ver
            satir = bytes(tampon)
            tampon.clear()
            return satir.decode("utf-8", "ignore").strip()
        tampon += parca


class RobotPi:
    """2026-12-05 takim: "otonom aracta kullanilan kodu kullan, onda gecikme yoktu" -> Pi surus.py Robot'unun
    aynisi: Build HAT Motor.pwm() dogrudan, acik dongu. O1 portlari: sag on B, sag arka A, sol on D, sol arka C
    (Pi: C, A, D, B). Isaret Pi ile ayni: sag + = ileri, sol - = ileri (T4 yer testinde dogrulandi)."""

    def __init__(self):
        sys.path.insert(0, "/home/gemstone/buildhat_o1")
        import bh_o1  # noqa: F401  gpiozero yamasi
        from buildhat import Hat, Motor
        if BH_HIZLI_OKU:   # 2026-12-12: bayt bayt readline yerine tamponlu okuyucu (bkz. _bh_hizli_oku)
            from buildhat.serinterface import BuildHAT
            BuildHAT.read = _bh_hizli_oku
        self.hat = Hat(device="/dev/ttyS3")
        time.sleep(1.0)
        self.m = [Motor("B"), Motor("A"), Motor("D"), Motor("C")]  # sag on, sag arka, sol on, sol arka
        self.portlar = ("B", "A", "D", "C")
        self.son = None
        self.odo = None                          # 2026-12-07 sollama: enkoder + jiro (yalniz okuma)
        # 2026-12-08: motorlar akis moduna (callback) gecince Build HAT "vin" istegine cevap vermiyor (40 sn'de 0 cevap)
        # -> Vin akis baslamadan once bir kez okunur; panelde yasi gorunur.
        try:
            self.vin0, self.vin0_t = _vin_oku(2.0), time.time()
        except Exception:
            self.vin0, self.vin0_t = None, 0.0
        try:
            self.odo = Odometri(self.m)
        except Exception as exc:
            print(f"odometri yok (sollama kapali kalir): {exc!r}", flush=True)

    def pwm(self, a, b, c, d, ham=False):
        v = tuple(round(max(-1.0, min(1.0, x)), 3) for x in (a, b, c, d))
        if not ham and komut.get("dogrusal", DOGRUSAL):   # 2026-12-07 motor dogrusallastirma
            v = tuple(round(dogrusal_pwm(p, x), 3) for p, x in zip(self.portlar, v))
        if v == self.son:
            return
        for mot, x in zip(self.m, v):
            mot.pwm(x)
        self.son = v

    def dur(self):
        self.pwm(0, 0, 0, 0)                     # pwm(0) = fren (stop() coast yapar)

    def kill(self):
        for mot in self.m:
            mot.coast()
        self.son = "KILL"

    def kapat(self):
        self.son = None
        self.dur()

    ileri_donusla = Robot.ileri_donusla


class RobotBH:
    """2026-12-05: Build HAT + 4 LEGO Medium Angular, enkoderli teker PI, AYRI SURECTE
    (~/buildhat_o1/motor_servisi.py, stdin/stdout JSON satirlari). Neden: panel surecinde
    kamera/TIDL yuku enkoder paketlerini 18-81 ms geciktirdi.
    pwm(a,b,c,d) arayuzu Pi ile ayni: sira sag on, sag arka, sol on, sol arka; sag + = ileri, sol - = ileri.
    -1..1 -> +-rpm_sinir (150 rpm) teker hedefi. Geri donus: MOTOR=pca ile eski PCA9685 Robot."""

    SERVIS = "/home/gemstone/buildhat_o1/motor_servisi.py"

    def __init__(self):
        import subprocess
        self.p = subprocess.Popen([sys.executable, "-u", self.SERVIS], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        ilk = None
        for satir in self.p.stdout:              # jiro kalibrasyonu + HAT acilisi
            try:
                ilk = json.loads(satir)
            except ValueError:
                print("motor servisi:", satir.rstrip(), flush=True)
                continue
            if ilk.get("hazir"):
                break
        if not ilk or not ilk.get("hazir"):
            raise RuntimeError("motor servisi baslamadi")
        self.rpm_sinir = ilk["rpm_sinir"]
        self.son_durum = {}
        self.son = None
        self.yaz_kilit = threading.Lock()
        threading.Thread(target=self._durum_oku, daemon=True).start()

    def _durum_oku(self):
        for satir in self.p.stdout:
            try:
                self.son_durum = json.loads(satir)
            except ValueError:
                print("motor servisi:", satir.rstrip(), flush=True)

    def _gonder(self, o):
        with self.yaz_kilit:
            self.p.stdin.write(json.dumps(o) + "\n")
            self.p.stdin.flush()

    def durum(self):
        return self.son_durum

    def pwm(self, a, b, c, d):
        v = tuple(round(max(-1.0, min(1.0, x)), 3) for x in (a, b, c, d))
        if self.son == "KILL" and not any(v):
            return                               # KILL: yeni hareket komutuna kadar serbest
        r = self.rpm_sinir
        self._gonder({"rpm": {"sag_on": v[0] * r, "sag_arka": v[1] * r, "sol_on": -v[2] * r, "sol_arka": -v[3] * r},
                      "t_http": komut.get("t_http")})
        self.son = v                             # her cagrida gonderilir: 0,3 sn bekci beslenir

    def dur(self):
        self.pwm(0, 0, 0, 0)

    def kill(self):
        self._gonder({"kill": 1})
        self.son = "KILL"

    def kapat(self):
        try:
            self._gonder({"kapat": 1})
            self.p.wait(3)
        except Exception:
            self.p.kill()

    ileri_donusla = Robot.ileri_donusla


def pozlamayi_sabitle(cam):
    """O1: ISP'nin otomatik pozlama/beyaz dengesi kullaniliyor (sabitleme yok, denenmedi)."""
    durum["pozlama"] = "ISP otomatik (AE/AWB)"
    return
    md = cam.capture_metadata()
    poz, kaz = int(md["ExposureTime"]), float(md["AnalogueGain"])
    if poz > 8000:
        kaz, poz = kaz * poz / 8000, 8000
    kaz = min(kaz, 8.0)
    cam.set_controls({"AeEnable": False, "AwbEnable": False, "ExposureTime": poz,
                      "AnalogueGain": kaz, "ColourGains": tuple(md["ColourGains"])})
    durum["pozlama"] = f"{poz} us, kazanc {kaz:.2f}"


# --- Serit eslestirme (2026-11-24, takim: "2 serit arasi minimum 50 px olmali, diger yolun seridini
# kendi seridi zanniyor") ---
# Kamera geometrisi oto_etiket2.py ile ayni: Wide 102x67 derece, yerden 9,3 cm, ~25 derece asagi.
KAM_H, KAM_EGIM, YFOV, XFOV = 12.7, 20.0, 67.0, 102.0  # 2026-11-25 takim olctu: 12,7 cm, 20 derece (once 11/45, sabah 9/10)
# O1 (2026-12-02, takim): IMX219, yerden ~13 cm, ~25 derece asagi. Tam gorus 62,2 x 48,8 derece (veri sayfasi);
# 640x480'in orta 360 satiri kirpilir -> dikey 2*atan(tan(24,4)*0,75) = 37,6 derece. Pinhole (IMX219 dar aci,
# Wide gibi buyuk bozulma beklenmiyor - OLCULMEDI).
KAM_H, KAM_EGIM, YFOV, XFOV = 11.5, 30.0, 37.6, 62.2  # 2026-12-08 11:35 takim: montaj 12,3 cm / 30 derece, lens ~11,5 cm (v7 egitim montajina yakin). Once 8/0 (10:05), 12,3/25 (12-05)
SERIT_CM = 48.3            # 2026-11-25 takim olctu: iki serit cizgisi arasi 48,3 cm
MIN_SERIT_PX = 50          # takimin alt siniri (640 px olcekte)
GENISLIK_TOLERANS = (0.75, 1.3)  # olculen genisligin bu araliginda olan cift kabul
GENISLIK_SARTI = True  # 2026-12-08 takim: Pi 29 Kas (acik, 0,75-1,3 x tablo). 2026-12-06 takim: "genislik sartini kaldir" -> cift genislikle elenmez (MIN_SERIT_PX kalir); geri: True
SARI_NOKTA = True  # 2026-12-06 takim: once "kaldir", sonra "geri getir". True = tek cizgiden tahmin (sari) acik; False = iki cizgi yoksa nokta yok (OTONOM: dur)
SARI_REFERANS = "hafiza"  # 2026-12-06 oynatma (414 kare): hafiza 185-205 ort +4, kare +112 (yanlis yon); ikisi de 320 kilidi 0. 2026-12-06: sari noktanin yonu: "kare" = bu karenin turuncu ortancasi, "hafiza" = satirin onceki ortasi
AGIRLIK_TURUNCU, AGIRLIK_SARI = 1.0, 0.3  # takim 2026-11-25: egri uydurmada nokta agirliklari
SARI_TURUNCU_AGIRLIK = 0.0  # 2026-12-07 oynatma: 0,3 ani sicrama p90u 3 kayitta da artirdi (64->77, 103->110, 116->130) -> varsayilan 0; panel kaydiricisi duruyor. 2026-12-07 takim: sari x = (1-w)*tek cizgi tahmini + w*en yakin turuncu x (ayni kare); panelde kaydirici, 0 = eski
CIFT_CIZGI_CM = 10.0       # aralarinda bundan az bosluk olan iki cizgi = tek (cift orta cizgi)
IC_KENAR = False           # 2026-12-07 GERI ALINDI (oynatma: sicrama 34 -> 50 px). takim: referans cizginin ortasi degil ic kenari (sol cizginin sagi, sag cizginin solu); geri: False
CIZGI_CM = 5.0             # cizgi kalinligi (MEB sartnamesi 50 mm): beklenen ic kenar arasi = genislik - CIZGI_CM
onceki_merkez = {}         # satir -> son serit ortasi (640 px olcek)


def cm_per_px(y, H=360, W=640):
    fy = (H / 2) / np.tan(np.radians(YFOV / 2))
    fx = (W / 2) / np.tan(np.radians(XFOV / 2))
    phi = np.radians(KAM_EGIM) + np.arctan((y - H / 2) / fy)
    if phi <= np.radians(3):
        return None
    r = KAM_H / np.sin(phi)
    return r * np.cos(phi - np.radians(KAM_EGIM)) / fx


# Kayittan olculen serit genisligi (2026-11-24, 20261124_144519, 1652 karenin 1/4'u, v4 modeli):
# satir (640x360 olcek) -> komsu iki cizgi arasi en sik mesafe (px). Genis aci bozulmasi yuzunden
# geometri uzakta ~%40 dar tahmin ediyordu; bu yuzden olcum kullanilir. 180'in alti: cizgiler kadraj disi.
# 2026-11-25: kamera ~10 dereceye kalkmis; 24 Kas tablosu (ufuk ~y60) gecersiz. Bugun canli 40 karede
# satir 222-286 olculdu: genislik = 3,80*(y - 131) px, artik < 3 px; ufuk y~131 -> egim ~10,2 derece (takim 10).
# 2026-11-25 16:50: kamera 11 cm / 45 dereceye alindi. Sabahki olcum (9 cm/10 derece) ile pinhole geometrisi
# arasindaki oran her satirda 0,76 (Wide lens bozulmasi) -> genislik = 0,76 * SERIT_CM / cm_per_px(y).
# Eski tablo: GENISLIK_PX = 3.80 * (y - 131).
# 2026-11-25 17:20 kalibrasyon (12,7 cm / 20 derece): robot duz seritte, DUR; 40 canli kare, v6c, 1117 satir.
# Iki cizgi (sol/sag birer tane, kenara degmeyen) arasi genislik, satir 145-275: karesel uyum, artik medyan 5 px.
# Geometri formulu (0,76 * SERIT_CM / cm_per_px) bu acida yuzde 20-60 dar tahmin ediyordu (genis aci bozulmasi).
# 150 alti: 150 egimiyle dogrusal; 270 ustu: 270 egimiyle dogrusal (olcum yok, cizgi kadraj disi).
GENISLIK_SATIR = np.array([90, 105, 120, 135, 150, 165, 180, 195, 210, 225, 240, 255, 270, 285, 300, 330, 360])
GENISLIK_PX = np.minimum(np.array([250, 286, 323, 360, 397, 433, 465, 494, 520, 543, 562, 579, 592, 604, 616,
                                   639, 640], float), 640.0)


# 2026-11-29 yeni tablo: 118 duz kare (kayit 20261129_114925), x=320'yi kapsayan komsu iki cizgi arasi,
# satir 106-254 karesel uyum (artik 1,8 px). Gercek sifir (arac seritte duruyor, 311 K karesi) y=200:
# olculen orta -13 px; eski tablo +5,4 (fark 18,4, isaret ters), yeni -7,0 (fark 6,0). Eski tablo uzak
# satirlarda %30-60 genis -> dogru cift eleniyor, refuj+dis cizgi cifti seciliyordu.
# Aralik disi: uc noktadaki egimle dogrusal. Arayuzde T / TABLO dugmesi eski <-> yeni.
GENISLIK_YENI_C = (-0.0007448617645985482, 3.242573038625663, -221.96493279717018)
GENISLIK_YENI_ARALIK = (106.0, 254.0)


def _genislik_yeni(ypx):
    a, b, c = GENISLIK_YENI_C
    lo, hi = GENISLIK_YENI_ARALIK
    y = min(max(ypx, lo), hi)
    g = a * y * y + b * y + c + (2 * a * y + b) * (ypx - y)
    return float(min(640.0, max(20.0, g)))


# 2026-12-07 O1 olcumu (kamera ~yatay, takim kaldirdi): kayit 20261207_102430 + 111346, v6c, x=320yi kapsayan
# komsu iki cizgi (kenara degmeyen) arasi satir medyani, satir 146-258: genislik = 3,14*(y - 89), artik medyan 12 px.
# Ayni satirlarda ESKI tablo ~2 kat genis, GEOMETRI 640 (KAM_EGIM eski) -> sari noktalar kayiyordu.
GENISLIK_O1 = (3.139, 89.0)
# 2026-12-08 O1 olcumu (kamera 8 cm, 0 derece): 10 K karesi (kayitlar/20261208_100202, 006775-006784), v6c, kodun
# cizgi_parcalari'yla (cift refuj birlesik) x=320'yi kapsayan cift, tutarli mod, satir 238-266: 5,301*(y - 175,9), artik medyan 5 px.
# Oynatma: turuncu 5,2 -> 9,0, sari 10,9 -> 5,5 (eski tablo 3 ve KAM 12,3/25'e gore).
GENISLIK_O1_8 = (5.301, 175.9)
# 2026-12-08 11:4x O1 olcumu (lens 11,5 cm, 30 derece): 11 K karesi (kayitlar/20261208_111330, 006271-006281), v7, kodun
# cizgi_parcalari'yla, satir 2-94: 2,622*(y + 123,9), artik medyan 10 px. Ufuk -124 (geometri -125).
GENISLIK_O1_30 = (2.622, -123.9)
# 2026-12-09 15:2x O1 CM3W olcumu (takim "ekle"): kayit 20261209_145723 son 31 kare (robot DUR, seritte ortali, tek duruş), v8 g24,
# x=320yi kapsayan komsu iki cizgi (kenara degmeyen) satir medyani, satir 90-230: 2,474*(y + 14,0), artik medyan 19 px.
# Tablo 6 ayni satirlarda 1,3-3,1 kat dar -> uzak satirda dogru cift eleniyor, sag serit cifti seciliyordu (turuncu 7-8 yol disi).
# Oynatma (ayni 31 kare): son karede turuncu 8 -> 22 (hepsi x 303-325), sari 20 -> 6. Ufuk -14 -> pinhole egim ~35 derece (takim 20 dedi; olculmedi). PISTTE DOGRULANMADI.
GENISLIK_O1_CM3W = (2.474, -14.0)
# 2026-12-14 takim "dene": tablo 7 uzak satirda 1,4-2 kat genis (kare 20261213_121336/356-396: sol viraj donmedi). Yeni: park.py lens
# kalibrasyonu + montaj (14,5 cm / 17 derece); dort kaydin olcumuyle tutarli (satir 198: olcum 342, bu 327, tablo 7 524). Bu tabloda
# satir 160 ustu taranmaz (karsi yoldan sahte turuncu). Kutu acisi da bu ufku kullanir (T'den bagimsiz); serit_geometri (SON hizalama) hala GENISLIK_O1_CM3W ufkunda. PISTTE DOGRULANMADI.
GENISLIK_O1_KALIBRE = (3.21, 96.2)
TABLO_TARAMA_UST = {8: 160}
TABLO_ADLARI = {8: "O1 kalibre", 7: "O1 CM3W ölçülen", 6: "CM3W 13,5", 5: "O1 30°", 4: "O1 8 ARA", 3: "O1 7 ARA", 2: "GEOMETRİ", 1: "YENİ", 0: "ESKİ"}  # O1: Pi tablolari CM3 Wide icin; O1'de 2 = geometri


def beklenen_genislik(ypx):
    if komut.get("tablo", 1) == 8:
        return float(min(640.0, max(20.0, GENISLIK_O1_KALIBRE[0] * (ypx - GENISLIK_O1_KALIBRE[1]))))
    if komut.get("tablo", 1) == 7:
        return float(min(640.0, max(20.0, GENISLIK_O1_CM3W[0] * (ypx - GENISLIK_O1_CM3W[1]))))
    if komut.get("tablo", 1) == 6:  # 2026-12-09 CM3 Wide 13,5 cm/20: Pi 29 Kas tablosu (12,7 cm/20) x 12,7/13,5 (ayni egimde zemin h ile olceklenir). PISTTE DOGRULANMADI
        return float(min(640.0, max(20.0, _genislik_yeni(ypx) * 12.7 / 13.5)))
    if komut.get("tablo", 1) == 5:
        return float(max(20.0, GENISLIK_O1_30[0] * (ypx - GENISLIK_O1_30[1])))
    if komut.get("tablo", 1) == 4:
        return float(max(20.0, GENISLIK_O1_8[0] * (ypx - GENISLIK_O1_8[1])))
    if komut.get("tablo", 1) == 3:
        return float(max(20.0, GENISLIK_O1[0] * (ypx - GENISLIK_O1[1])))  # 640 ustu: tek cizgiden orta kadraj disina dusebilir, dogru
    if komut.get("tablo", 1) == 2:  # O1: kalibrasyon yokken pinhole geometri (dogrulanmadi)
        c = cm_per_px(ypx)
        return float(min(640.0, max(20.0, SERIT_CM / c))) if c else 640.0
    if komut.get("tablo", 1) == 1:
        return _genislik_yeni(ypx)
    return float(np.interp(ypx, GENISLIK_SATIR, GENISLIK_PX))


def cizgi_parcalari(satir, sx, cmpx):
    """Cizgi hucrelerini parcalara ayir, cift cizgiyi birlestir -> parca kenarlari [(sol, sag)] (640 px).
    2026-12-07: once parca ortasi donuyordu; ic kenar icin kenarlar donuyor (ortasi = (sol + sag) / 2)."""
    xs = np.flatnonzero(satir)
    if not len(xs):
        return []
    kir = np.flatnonzero(np.diff(xs) > 1)  # 2026-12-02: parca sinirlari numpy ile (ayni sonuc)
    # 2026-12-15: np.r_ -> np.concatenate (ayni dizi; np.r_ kare basina ~50 cagri, index_tricks yuku)
    parcalar = [[a, b] for a, b in zip((np.concatenate((xs[:1], xs[kir + 1])) * sx).tolist(),
                                       ((np.concatenate((xs[kir], xs[-1:])) + 1) * sx).tolist())]
    birlesik = [parcalar[0]]
    for p in parcalar[1:]:
        if (p[0] - birlesik[-1][1]) * cmpx < CIFT_CIZGI_CM:
            birlesik[-1][1] = p[1]
        else:
            birlesik.append(p)
    return [(a, b) for a, b in birlesik]


# 2026-12-15 fps: cizgi_parcalari karede 25 satirda ayri ayri cagriliyordu (kartta ~14 ms, cogu numpy cagri yuku).
# Parca sinirlari tum maske icin tek numpy isleminde bulunur; birlestirme ayni. Cikti birebir ayni (kartta dogrulandi).
# Geri: PARCA_TOPLU = False.
PARCA_TOPLU = True


def satir_parca_sinirlari(maske, satirlar):
    """maske (h, w) bool, satirlar: islenecek satir listesi -> {satir: ([baslangic], [bitis])} izgara px,
    bitis haric; cizgisiz satir yok."""
    p = np.zeros((len(satirlar), maske.shape[1] + 2), np.int8)
    p[:, 1:-1] = maske[satirlar]
    d = np.diff(p, axis=1)
    ys, xs = np.nonzero(d == 1)
    xe = np.nonzero(d == -1)[1]           # her satirda baslangic ve bitis sayisi esit, sirali
    r = {}
    for i, a, b in zip(ys.tolist(), xs.tolist(), xe.tolist()):
        s = r.get(satirlar[i])
        if s is None:
            s = r[satirlar[i]] = ([], [])
        s[0].append(a)
        s[1].append(b)
    return r


def cizgi_parcalari_sinirdan(sinir, sx, cmpx):
    """cizgi_parcalari ile ayni cikti; sinir = satir_parca_sinirlari()'nin satir degeri ya da None."""
    if sinir is None:
        return []
    parcalar = [[a * sx, b * sx] for a, b in zip(sinir[0], sinir[1])]
    birlesik = [parcalar[0]]
    for p in parcalar[1:]:
        if (p[0] - birlesik[-1][1]) * cmpx < CIFT_CIZGI_CM:
            birlesik[-1][1] = p[1]
        else:
            birlesik.append(p)
    return [(a, b) for a, b in birlesik]


_satir_onbellek = {}

# 2026-12-07 takim: "surekli gelip giden pikselleri hesaba katma". Cizgi pikseli ancak onceki
# KARARLI_KARE-1 karenin her birinde de (KARARLI_TOLERANS izgara pikseli kaydirma payiyla) cizgiyse sayilir.
# 1 = kapali. Izgara 160x90: 1 izgara pikseli = 4 px (640 olcek).
# 2026-12-08 takim: "turuncular kararliysa onlara gore rotayi cizsin". Son TURUNCU_ROTA_KARE karenin her birinde
# en az TURUNCU_ROTA_MIN turuncu (iki cizgi) nokta var ve turuncu ortanca x kareden kareye TURUNCU_ROTA_TOL px'ten az
# oynadiysa egri yalniz turuncu noktalara uydurulur; degilse eski yol (turuncu 1 + sari 0,3). Panelde "Rota".
# Pistte DOGRULANMADI (esikler ilk tahmin; 10 duragan karede v7 ortalama 12 turuncu).
TURUNCU_ROTA = True
TURUNCU_ROTA_MIN = 5
TURUNCU_ROTA_KARE = 3
TURUNCU_ROTA_TOL = 40.0
# 2026-12-08 takim: "sarilar robotun kafasini karistiriyor" -> karede en az bu kadar turuncu varsa sari hic kullanilmaz;
# sari yalniz turuncu yokken (serit kaybolmasin). Kayit 105137: rota karelerin yalniz %29'unda TURUNCU idi.
SARI_YOK_TURUNCU_MIN = 5   # 2026-12-08 takim secti. Oynatma 105137 (v7): sari kare %77 -> %58, >80 px sicrama 27 -> 32 (esik 3: %36 / 55)
# 2026-12-08 11:58 takim: "sarilarin sayisi turuncunun 2 veya 3 katiysa sarilara gore hareket etsin" -> sari >= KAT x turuncu
# ise rota yalniz sarilardan (turuncu kurallarindan once). Panelde "SARI". Pistte dogrulanmadi.
SARI_BASKIN_KAT = 2.0
# 2026-12-08 takim: "sarilar tek taraftaysa kullansin" -> sarilarin en az bu orani ayni cizgi tarafindan (hepsi sol
# cizgiden ya da hepsi sag cizgiden) uretilmisse sari baskin sayilir. Canli kare (robot capraz): 8 turuncu / 37 sari iki
# kumede (sag kenar + sol) -> SARI rota -320 px'e dayaniyordu.
SARI_TEK_TARAF_ORAN = 0.9
# 2026-12-08 12:07 takim: "cogunluk duzeltmesini yap". Tek cizgi gorunen satirlarda taraf (sol/sag cizgi) satirin kendi
# hafizasina (onceki_merkez) gore seciliyor; robot donunce ayni cizgi alt satirlarda "sag", ust satirlarda "sol" sayiliyor
# (kare 20261208_120243/000205: 21 sari solda, 8 sagda -> egri kanca, sapma +14,6 yanlis yon). Karma rotada sarilar
# iki tarafliysa azinlik taraf atilir. Sari baskin karari (yukarida) yine orijinal tek taraf sartina bakar.
SARI_COGUNLUK = False   # 2026-12-08 14:3x takim onayladi: simulasyon (o1/sim, 108 kosu) dar sag virajda (R 0,33) cogunluk acik %68 / kapali %100 seritte (v7 modu %74 / %100); diger senaryolar ayni. Geri: True
# 2026-12-08 14:5x takim: "once 1 yap" (kus bakisi). "satir" = satir satir turuncu/sari + egri (Pi 29 Kas);
# "kus" = maske cizgileri yere izdusurulur, iki paralel cizgi (48,3 cm) tek egriyle uydurulur (serit_kus.py),
# sapma yine 50. satirda piksel (PD ayni). Varsayilan "satir": simulasyon/oynatma karsilastirmasi + takim onayi bekler.
SERIT_YONTEMI = "kus_kalman"   # 2026-12-08 16:01 takim "yukle" (sim: satir %96 -> kus+K %100; kartta 54 -> 17 ms). Geri: "satir". Secenekler: "satir" | "kus" | "kus_kalman" (2026-12-08 "sonra 2": Kalman takip + jiro yaw)
_kus_onceki = {"a": None, "kayip": 0}
_kus_takip = serit_kus.Takip()
# 2026-12-13 takim: "sollama yaptiktan sonra mavi dikdortgene park etmesi lazim". Varsayilan KAPALI (panelde B).
# Sollama aciksa yalniz sollama tamamlaninca aranir; sollama kapaliysa mavi gorulunce baslar (tek basina deneme).
_park = park.Park()
_park_servis = {"s": None}

# 2026-12-09: Camera Module 3 Wide (IMX708) takiliysa Pi 29 Kas kamerasi/geometrisi (ayni kamera, tam gorus, 180 derece).
# Montaj (takim 2026-12-09): lens ortasi ~13,5 cm, 20 derece (Pi 12,7/20). Kus bakisi pinhole varsayar, genis acida
# kalibrasyon yok -> "satir" (Pi yontemi). Hepsi PISTTE DOGRULANMADI. IMX219 yolu degismedi.
if elle_surus.KAMERA == "imx708":
    KAM_H, KAM_EGIM, YFOV, XFOV = 13.5, 20.0, 67.0, 102.0
    komut["tablo"] = 8   # 2026-12-14 takim "dene"; geri: 7 (T). 7 = 2026-12-09 15:2x takim "ekle" (once 6 = CM3W 13,5; T ile secilir)
    ILERI_BAKIS_SATIR = 220      # 2026-12-14 takim "tamam" (once 200 = Pi 29 Kas): benzetimde hiz 35 sag viraj %40 -> %100; panelden degisir
    TARAMA_EN_USTE = False       # Pi 29 Kas: tarama h // 4'te durur
    SERIT_TARAMA_UST = 0
    UST_KES_SATIR = 0
    SERIT_YONTEMI = "satir"
    # Sollama (takim 2026-12-09: "sollama esigi eskisine gore kaldi"). Ayni fiziksel esikler, yeni geometri (13,5 cm/20,
    # pinhole fy 272; tablo 6 ile capraz kontrol: satir 164 derinlik 45,8 vs pinhole 46,9 cm). OLCULMEDI.
    KUTU_TETIK_SATIR = 200       # 2026-12-12 13:2x: 290 OTONOM'da cok gec (robot ilerliyor; takim 298'de DURURKEN basladi) -> pistte carpti.
                                 # 200 + koridor: carpma kaydinda kare 36, carpmaya 1,17 s (164 merkez: 1,56 s). Once 164: kutu tabani ~45 cm
    SOLLAMA_HIZALA = True        # 2026-12-12 takim: KAY'dan once kutuya dik dur, orta cizgi kutuyu ikiye bolsun
    KUTU_SERIT_PX = 82           # yarim seridin %60'i (45 cm'de yarim serit 137 px; eski 170/285)
    SERIT_UST_SATIR = 120        # kutu tabani ~1 m'den yakin (eski 180 = HZ_BANT; 164'luk tetigi 180'e iterdi)
    # 2026-12-09 takim: "turuncu kutu sari gorunuyor". ISP renk ayari IMX230'dan (IMX708'e ayarlanmamis): kutu ortanca
    # H 18 / S 127 (IMX219'da H 9-13 / S 134-162); kutu pikselleri H 17-19, S p5 119 -> eski S>=120 sinirda.
    # Kayit 20261209_104950: kutu var 126 kare %100 (eski de %100, alan 22429 -> 28623); kutu yok 209 karede 1 yanlis
    # (kadraj tepesi, taban 24 < SERIT_UST_SATIR -> tetiklemez). Isik degisince yeniden olc.
    # 2026-12-13 12:13 kayit 20261213_121336: pencereye karsi kutunun golgedeki yarisi V 21-75 (S 130-217) -> V >= 90 kutuyu
    # yarim gordu (x 96-278, gercekte 0-278), aci +36 cikti, HIZALA 10 sn'de takildi. Once ((8, 90, 90), (26, 255, 255)).
    KUTU_HSV = ((8, 90, 35), (26, 255, 255))
_kus_yaw = {"son": None}
_turuncu_gecmis = []
# 2026-12-08 takim: "y180 ustunu de islemesin" -> model ciktisinda bu satirin ustu arka plan (0) yapilir
# (serit, hemzemin, cizim). Kutu dedektoru ham maskeyle calisir (kutu ufkun ustune tasabilir).
UST_KES_SATIR = 0   # 2026-12-08 11:4x: 30 derece kamerada cizgiler en ustte -> kesme kapali (8 cm/0 icin 180 idi, takim)
KARARLI_KARE = 1             # 2026-12-08: Pi 29 Kas'ta filtre yok (1 = kapali; panel kutusu duruyor). Eski: 2
KARARLI_TOLERANS = 2         # 2026-12-07 oynatma 111346 (tam kare hizi): kucuk titreme medyani 6,9 -> 4,0, buyuk sicrama p90 63 -> 65, serit kaybi 0
KARARLI_MOD = "cogunluk"   # "hepsi": son N karenin hepsinde olmali (oynatmada ani sicrama artti)
_cizgi_gecmis = []


def _kararli_cizgi(c):
    n = int(komut.get("kararli_kare", KARARLI_KARE))
    t = int(komut.get("kararli_tol", KARARLI_TOLERANS))
    if _cizgi_gecmis and _cizgi_gecmis[-1].shape != c.shape:
        _cizgi_gecmis.clear()
    sonuc = c
    if komut.get("kararli_mod", KARARLI_MOD) == "cogunluk" and n > 1 and len(_cizgi_gecmis) >= 2:
        # son 3 kareden en az 2'si: tek karelik belirme atilir, tek karelik kaybolma doldurulur
        cek = np.ones((2 * t + 1, 2 * t + 1), np.uint8)
        p1, p2 = _cizgi_gecmis[-1], _cizgi_gecmis[-2]
        yakin = cv2.dilate(p1.view(np.uint8), cek).astype(bool) | cv2.dilate(p2.view(np.uint8), cek).astype(bool)
        sonuc = (c & yakin) | (~c & p1 & p2)
    elif n > 1 and len(_cizgi_gecmis) >= n - 1:
        cek = np.ones((2 * t + 1, 2 * t + 1), np.uint8)
        sonuc = c.copy()
        for g in _cizgi_gecmis[-(n - 1):]:
            sonuc &= cv2.dilate(g.view(np.uint8), cek).astype(bool)
    _cizgi_gecmis.append(c)
    del _cizgi_gecmis[:-5]
    return sonuc


def _satir_sabitleri(h, w):
    """(satir, cm/px, beklenen genislik) listesi; yalniz kare boyu ve genislik tablosuna bagli."""
    anahtar = (h, w, komut.get("tablo", 1))
    sabit = _satir_onbellek.get(anahtar)
    if sabit is None:
        sy = 360 / h
        sabit = []
        for y in range(h - 1, (h // 4) if (PI_29KAS and not TARAMA_EN_USTE) else -1, -2):  # 2026-12-08: Pi 29 Kas = h // 4. 2026-12-06 takim: tarama en uste genisletildi (once h // 4'te duruyordu; O1 kamerasi cizgileri ust ucte birde goruyor)
            ypx = (y + 0.5) * sy
            if ypx < max(SERIT_TARAMA_UST, TABLO_TARAMA_UST.get(komut.get("tablo", 1), 0)):  # 2026-12-07: 180 denendi, GERI ALINDI (eski acida turuncu 2,5 -> 0,4)
                break
            cmpx = cm_per_px(ypx)
            if cmpx is not None:
                sabit.append((y, cmpx, beklenen_genislik(ypx)))
        _satir_onbellek[anahtar] = sabit
    return sabit


ROTA_RANSAC = False   # 2026-12-08 takim "sonra 3": satir yonteminde egri RANSAC ile (aykiri turuncu/sari atilir); geri: False
RANSAC_ESIK_PX, RANSAC_DENEME = 20.0, 30


# 2026-12-14 takim "ekle ve baslat": goruntu ~0,7-1 sn eski, duz yolda buyuyen salinim yapiyordu (kazanc x gecikme ~1,7 > 1,57).
# Karenin cekildigi andan beri jironun gordugu donus sapmaya eklenir. Oran 0,5: salinimi gecikmeden bagimsiz sondurmeye yeter;
# 1,0 ve egriyi ileri tasiyan surum sabit donuste (sag viraj) direksiyonu zayiflatip karsi seride kaydirdi (sim/duzelt_sim.py).
DUZELT_JIRO_PX, DUZELT_ORAN, DUZELT_SINIR = 4.8, 0.5, 200.0   # px/derece (kayitta 5,0 olculdu); oran; en cok px
GECIKME_DUZELT = True     # J tusu / komut["gecikme_duzelt"]
_yaw_gecmis = []          # (t, yaw derece, + sola), 20 Hz, son 4 sn


# 2026-12-14 takim "tamam": hemzeminde basamaklar serit cizgisi saniliyor (kayit 20261213_142913: sapma -1 -> -128, robot 45 derece sola
# dondu). Bekleme bitince HZ_DUZ_CM boyunca cizgilere bakilmaz, gecide gelirkenki yon jiroyla tutulur.
# Mesafe: durulan yerde gecidin uzak cizgisi kameradan ~69 cm (satir 155), kadrajin alti ~18 cm -> ~51 cm + pay.
HZ_DUZ_CM, HZ_DUZ_SURE, HZ_DUZ_K, HZ_DUZ_MAX = 55.0, 8.0, 2.0, 15.0   # cm; en cok sn; donus/derece; donus tavani
HZ_DUZ_YON_SN = 2.0       # tutulacak yon: durustan onceki bu kadar saniyenin ortalamasi (kalan salinim ortalansin)
BAKIS_SINIR = (160, 260)  # paneldeki "Baktigi satir"


def hemzemin_yonu(t):
    """Gecide gelirkenki ortalama yon (derece); gecmis yoksa None."""
    y = [q[1] for q in _yaw_gecmis if t - q[0] <= HZ_DUZ_YON_SN]
    return sum(y) / len(y) if y else None


def sapma_simdi(hata):
    """Eski goruntudeki sapma -> simdiki sapma (+ = serit sagda). Kapaliysa ya da gecmis yetmiyorsa hata aynen doner."""
    durum["duzelt_px"] = None
    t_kare, g = durum.get("_sapma_t"), _yaw_gecmis
    if (hata is None or t_kare is None or len(g) < 2 or not komut.get("gecikme_duzelt", GECIKME_DUZELT)
            or not g[0][0] <= t_kare <= g[-1][0]):
        return hata
    donus = g[-1][1] - float(np.interp(t_kare, [q[0] for q in g], [q[1] for q in g]))
    ek = max(-DUZELT_SINIR, min(DUZELT_SINIR, DUZELT_ORAN * DUZELT_JIRO_PX * donus))
    durum["duzelt_px"] = round(ek, 1)
    return max(-320.0, min(320.0, hata + ek))


# 2026-12-16 takim "virajdan sonra serit degistiriyor, 4 kare 300 px sapma varsa engelle": sag viraj cikisinda ham sapma
# iki karede +296 -> -40 -> -129 (kayit 20261216_134523 kare 2183-2185; ayni desen 120350, 121634, 122349): robot dis
# taraftaki (sol) seride gecmis, rota yeni serite kilitleniyor. Koruma: ham, son kabul edilen degerin jiroyla
# tasinmis tahmininden (DUZELT_JIRO_PX px/derece) ATLAMA_PX'ten fazla uzaksa reddedilir, tahmin kullanilir; en cok
# ATLAMA_KARE kare ust uste, sonra yeni deger kabul edilir. Sollama/park sirasinda kapali (orada sicrama gercek).
# Oynatma (22 kayit, 20570 OTONOM kare): 300 px + jiro 134523'u kacirir (fark 292); 250 px yakalar (2184-2187),
# reddedilen kare %0,34, en uzun seri 4. 134523'te yanlis serit 12+ kare surdu -> 4 kare yalniz ~0,5 sn geciktirebilir.
# Geri: ATLAMA_KORUMA = False
ATLAMA_KORUMA = True
ATLAMA_PX, ATLAMA_KARE, ATLAMA_BOSLUK_SN = 250.0, 4, 0.5   # px; en cok ust uste red; bu kadar sn serit yoksa sifirla
_atlama = {"ref": None, "yaw": None, "t": 0.0, "say": 0}


def _yaw_an(t):
    """t anindaki yaw (derece, + sola); gecmis yetmiyorsa son deger ya da None."""
    g = _yaw_gecmis
    if not g:
        return None
    if t is None or not g[0][0] <= t <= g[-1][0]:
        return g[-1][1]
    return float(np.interp(t, [q[0] for q in g], [q[1] for q in g]))


def atlama_suz(ham, t, kapali):
    """Ham sapma -> (kullanilacak sapma, reddedildi mi). Bkz. ATLAMA_KORUMA."""
    a = _atlama
    if ham is None:
        return None, False
    yaw = _yaw_an(t)
    if kapali or not ATLAMA_KORUMA or a["ref"] is None or t is None or t - a["t"] > ATLAMA_BOSLUK_SN:
        a.update(ref=ham, yaw=yaw, t=t or 0.0, say=0)
        return ham, False
    tahmin = a["ref"] + (DUZELT_JIRO_PX * (yaw - a["yaw"]) if yaw is not None and a["yaw"] is not None else 0.0)
    tahmin = max(-320.0, min(320.0, tahmin))
    if abs(ham - tahmin) > ATLAMA_PX and a["say"] < ATLAMA_KARE:
        a.update(ref=tahmin, yaw=yaw, t=t, say=a["say"] + 1)
        durum["atlama_say"] = durum.get("atlama_say", 0) + 1
        return tahmin, True
    a.update(ref=ham, yaw=yaw, t=t, say=0)
    return ham, False


def _egri_uydur(ys, xs, w, oku, ransac=False):
    """2. derece x(y - oku) egrisi; ransac=True: sabit tohumlu RANSAC (3 nokta, esik 20 px), sonra iclerle agirlikli
    yeniden uydurma. Donus: (katsayilar, icler maskesi)."""
    ic = np.ones(len(ys), bool)
    if ransac and len(ys) >= 6:
        rng = np.random.default_rng(0)
        en_iyi, en_puan = ic, -1.0
        for _ in range(RANSAC_DENEME):
            s = rng.choice(len(ys), 3, replace=False)
            if np.ptp(ys[s]) < 10:
                continue
            c = np.polyfit(ys[s] - oku, xs[s], 2)
            k = np.abs(np.polyval(c, ys - oku) - xs) <= RANSAC_ESIK_PX
            p = float(w[k].sum())
            if p > en_puan:
                en_iyi, en_puan = k, p
        if en_iyi.sum() >= 3:
            ic = en_iyi
    return np.polyfit(ys[ic] - oku, xs[ic], 2, w=np.sqrt(w[ic])), ic


# 2026-12-12 takim "en sonda bir daha hizala yapsin" -> seride gore: aci (robot seride gore, derece; + = serit solda
# kaciyor -> sola donmeli) ve yan_cm (+ = serit ortasi robotun saginda -> saga kaymali). Turuncu (iki cizgi) serit
# ortasi noktalarina dogru; kacis noktasi ufuk satirinda (tablo 7, GENISLIK_O1_CM3W), yan sapma alt satirda.
SERIT_GEO_ALT = 300
SERIT_GEO_MIN_NOKTA = 5


def serit_geometri(noktalar, sx, sy):
    p = [((n[0] + 0.5) * sy, n[1] * sx) for n in noktalar if n[2] == "iki"]
    if len(p) < SERIT_GEO_MIN_NOKTA:
        return None
    ys, xs = np.array([q[0] for q in p]), np.array([q[1] for q in p])
    if np.ptp(ys) < 30:
        return None
    a, b = np.polyfit(ys, xs, 1)
    x_kacis = a * GENISLIK_O1_CM3W[1] + b
    x_alt = a * SERIT_GEO_ALT + b
    aci = -math.degrees(math.atan((x_kacis - 320) / KUTU_FX))
    yan = (x_alt - 320) / float(beklenen_genislik(SERIT_GEO_ALT)) * SERIT_CM
    return {"aci": round(float(aci), 1), "yan_cm": round(float(yan), 1), "n": len(p)}


# 2026-12-14 takim "dene": pist 20261214_095939 kare 96-126, sol virajda beyaz alana dusen 3-6 sahte nokta egriyi geri cekti, robot
# sag cizgiyi gecti. Yol siyah, o alan beyaz -> beyaz zemine dusen nokta atilir. Esik karenin kendi isigindan: koyu yol (alt yarida
# cizgi disi %10) ile cizgi ortancasi arasinda KOYU_ORAN. Bununla birlikte: sari baskin kurali kapali (gercek turunculari eziyordu),
# egri nokta olmayan satirda okunmaz. Elle okunan 20 karede ortanca hata 35 -> 18 px, >60 px 8 -> 1 (oran ayni karelerde secildi).
# Yalniz tablo 8'de (T = 7 eski davranis). Geri: KOYU_ZEMIN = False. PISTTE DOGRULANMADI.
KOYU_ZEMIN = True
KOYU_ORAN = 0.7
KOYU_MIN_NOKTA = 6                      # suzgecten sonra bundan az nokta kalirsa suzgec bu karede uygulanmaz
_koyu = {"V": None}                     # son karenin parlakligi, maske izgarasinda (kamera_dongusu yazar)


def koyu_acik():
    return KOYU_ZEMIN and komut.get("tablo", 1) == 8


def parlaklik_yaz(bgr, boyut):
    """boyut = maske (h, w). bgr None: suzgec bu karede calismaz."""
    if bgr is None:
        _koyu["V"] = None
        return
    k = cv2.resize(bgr, (boyut[1], boyut[0]), interpolation=cv2.INTER_AREA)
    k0, k1, k2 = cv2.split(k)
    _koyu["V"] = cv2.medianBlur(cv2.max(cv2.max(k0, k1), k2), 5)


def _arada_cizgi(c, a, b):
    """a, b: (satir, x izgara). Aradaki dogru (uclar haric) cizgi pikseline degiyor mu. c: satir listesi (bytes), hiz icin."""
    y0, x0, y1, x1 = a[0], a[1], b[0], b[1]
    n = int(max(abs(y1 - y0), abs(x1 - x0))) + 1
    dy, dx = (y1 - y0) / n, (x1 - x0) / n
    w = len(c[0])
    for i in range(1, n):
        x = round(x0 + i * dx)
        if 0 <= x < w and c[round(y0 + i * dy)][x]:
            return True
    return False


def _yuzdelik(v, q):
    """uint8 dizinin q. yuzdeligi (tam sayi; kartta np.percentile yavas)."""
    h = np.cumsum(cv2.calcHist([v.reshape(-1, 1)], [0], None, [256], [0, 256]).ravel())
    return float(np.searchsorted(h, q / 100 * (h[-1] - 1) + 1e-9, side="right"))


KOYU_PARLAMA = True      # 2026-12-14 11:12 canli kare: pencere isigi yolda parladi, 17 gercek nokta atildi (sapma +90). True: parlak nokta
                         # ancak bir onceki kabul edilen noktayla arasinda cizgi de varsa atilir (parlama yolun icinde, beyaz alan cizginin otesinde)


def beyaz_zemini_at(m, noktalar):
    V = _koyu["V"]
    if V is None or V.shape != m.shape:
        return noktalar
    c = (m == 2) | (m == 3)
    yari = m.shape[0] // 2
    yol = V[yari:][~c[yari:]]
    if c.sum() < 50 or yol.size < 50:
        return noktalar
    alt = _yuzdelik(yol, 10)
    esik = alt + KOYU_ORAN * (_yuzdelik(V[c], 50) - alt)
    koyu = [not 0 <= n[1] < m.shape[1] or V[n[0], int(n[1])] < esik for n in noktalar]   # kadraj disi nokta: zemin bilinmiyor, kalir
    if KOYU_PARLAMA:
        son = next((n for n, k in zip(noktalar, koyu) if k), None)      # alttan ilk koyu nokta; yoksa hepsi parlak, dokunma
        if son is None:
            return noktalar
        if all(koyu):
            return noktalar
        cl = [s.tobytes() for s in c]
        r = []
        for n, k in zip(noktalar, koyu):
            if k or not _arada_cizgi(cl, son, n):
                r.append(n)
            if k:                       # referans yalniz koyu nokta: parlak nokta zinciri beyaz alana tasimasin
                son = n
    else:
        r = [n for n, k in zip(noktalar, koyu) if k]
    return r if len(r) >= KOYU_MIN_NOKTA else noktalar


# 2026-12-14 12:07 takim: "virajda karsidaki seritleri goruyor, turuncu oldugu icin sarilari bosverip sapiyor; turuncu kutuyu gorunce
# kutunun onundeki noktalara gore" -> kutu gorunurken alt kenarindan uzaktaki (ustteki) noktalar atilir. Sollama kapaliyken de calisir.
# Geri: KUTU_ONU = False. takimin istegiyle oynatma/benzetim yapilmadan karta kondu, PISTTE DOGRULANMADI.
KUTU_ONU = True
KUTU_ONU_EN_ALT = 240    # kutu cok yakinsa kesme bu satirdan asagi inmez (egri icin yakin noktalar kalsin)


def kutu_onu_noktalari(noktalar, kutu, sy):
    """(kalan noktalar, kesme satiri ya da None). Kalan 6'dan azsa kesilmez."""
    if not KUTU_ONU or not kutu or not kutu.get("dik"):
        return noktalar, None
    kes = min(kutu["alt"], KUTU_ONU_EN_ALT)
    r = [n for n in noktalar if (n[0] + 0.5) * sy >= kes]
    return (r, kes) if len(r) >= 6 else (noktalar, None)


def serit_merkezi(m):
    """Satir satir kendi seridimizin ortasi. Donus: [(satir, x_izgara, tur)], alttan yukari.

    Iki cizgi ancak aralari beklenen serit genisligine (SERIT_CM, kamera geometrisinden) uyuyorsa
    ve en az MIN_SERIT_PX ise eslesir; birden cok aday varsa bir onceki karedeki ortaya en yakini.
    Uyan cift yoksa tek cizgiden beklenen genisligin yarisi kadar ote ("tek").
    """
    h, w = m.shape
    sx = 640 / w
    cizgi_maske = (m == 2) | (m == 3)  # 2026-12-02: tum kare tek seferde
    cizgi_maske = _kararli_cizgi(cizgi_maske)  # 2026-12-07 takim: gelip giden pikseller sayilmaz
    # 1. gecis: her satirda cift (turuncu) ara. 2026-12-06: tek-cizgi (sari) yonu artik satirin eski
    # hafizasina degil bu karenin turuncu ortancasina bakar; hafiza kadraj disina kilitleniyordu
    # (20261206_150401: 118-142 px satirlarinda x~950, sapma +320 sabit).
    satirlar = []
    _sabit = _satir_sabitleri(h, w)
    sinirlar = satir_parca_sinirlari(cizgi_maske, [s[0] for s in _sabit]) if PARCA_TOPLU and _sabit else {}
    for y, cmpx, beklenen in _sabit:  # 2026-12-02: cm_per_px/beklenen her karede ayniydi -> onbellek
        parcalar = (cizgi_parcalari_sinirdan(sinirlar.get(y), sx, cmpx) if PARCA_TOPLU
                    else cizgi_parcalari(cizgi_maske[y], sx, cmpx))
        cizgiler = [(a + b) / 2 for a, b in parcalar]
        if IC_KENAR:  # 2026-12-07 takim: referans cizginin ic kenari -> beklenen = ic kenarlar arasi
            beklenen = max(20.0, beklenen - CIZGI_CM / cmpx)
        once = onceki_merkez.get(y, 320.0)
        en_iyi = None
        for i in range(len(cizgiler)):
            for j in range(i + 1, len(cizgiler)):
                sol_x, sag_x = (parcalar[i][1], parcalar[j][0]) if IC_KENAR else (cizgiler[i], cizgiler[j])
                g = sag_x - sol_x
                if g < MIN_SERIT_PX or (GENISLIK_SARTI and not (GENISLIK_TOLERANS[0] * beklenen <= g <= GENISLIK_TOLERANS[1] * beklenen)):
                    continue
                orta = (sol_x + sag_x) / 2
                puan = abs(orta - once) + 0.3 * abs(g - beklenen)
                if en_iyi is None or puan < en_iyi[0]:
                    en_iyi = (puan, orta, (sol_x, sag_x))
        satirlar.append((y, parcalar, cizgiler, beklenen, once, en_iyi))
    turuncu = [e[1] for *_, e in satirlar if e is not None]
    ref_kare = float(np.median(turuncu)) if turuncu else None
    tur_satir = [(s[0], s[-1][1]) for s in satirlar if s[-1] is not None]   # (satir, turuncu x) bu karede
    w_tur = float(komut.get("sari_tur_ag", SARI_TURUNCU_AGIRLIK))
    # 2. gecis: noktalar (alttan yukari, sira ayni)
    noktalar = []
    for y, parcalar, cizgiler, beklenen, once, en_iyi in satirlar:
        if en_iyi is not None:
            x, tur, kaynak = en_iyi[1], "iki", en_iyi[2]
        elif cizgiler and SARI_NOKTA:
            ref = ref_kare if (SARI_REFERANS == "kare" and ref_kare is not None) else once
            # tek cizgi: referans ortanin hangi yaninda ise o tarafin cizgisidir
            k = min(range(len(cizgiler)), key=lambda i: abs(abs(cizgiler[i] - ref) - beklenen / 2))
            c = cizgiler[k]
            if IC_KENAR:  # sagdaki cizginin sol kenari / soldakinin sag kenari
                c = parcalar[k][0] if cizgiler[k] > ref else parcalar[k][1]
            x, tur = (c - beklenen / 2, "tek") if cizgiler[k] > ref else (c + beklenen / 2, "tek")
            kaynak = (c,)
            if tur_satir and w_tur > 0:  # 2026-12-07 takim: sari noktaya bu karedeki en yakin turuncu noktanin agirligi
                yt, xt = min(tur_satir, key=lambda p: abs(p[0] - y))
                x = (1 - w_tur) * x + w_tur * xt
            if not PI_29KAS and not 0.0 <= x <= 640.0:  # 2026-12-08: Pi 29 Kas'ta yok. 2026-12-06: kadraj disi tahmin atilir, hafizaya da yazilmaz
                continue
        else:
            continue
        onceki_merkez[y] = 0.7 * x + 0.3 * once
        noktalar.append((y, x / sx, tur, kaynak))   # 2026-12-07: kaynak = noktanin uretildigi cizgi x'leri (640 px)
    return beyaz_zemini_at(m, noktalar) if koyu_acik() else noktalar


def surus_dongusu(robot):
    """20 Hz: tus / otonom komutunu motorlara uygular, emniyet bekcisi."""
    donus, hata_once, t_once = 0.0, None, time.monotonic()
    hz_dur_bitis, hz_kilit_bitis, hz_kilit = 0.0, 0.0, False
    hz_yon, hz_duz = None, None                  # 2026-12-14 gecitte tutulacak yon; duz gecis {cm0, sure}
    durum["hemzemin_dur_say"] = 0
    odo = getattr(robot, "odo", None)            # 2026-12-07 sollama
    sl = {"asama": "", "kilit": 0.0}
    t_basla = time.monotonic()                   # 2026-12-15 motor akisi bekcisi: hic paket gelmediyse buradan say
    while True:
        time.sleep(0.05)
        t = time.monotonic()
        dt, t_once = t - t_once, t
        with komut_kilit:
            mod, tus, isaret = komut["mod"], komut["tus"], komut["son_isaret"]
        if mod != "DUR" and t - isaret > ISARET_ZAMAN_ASIMI:
            with komut_kilit:
                komut["mod"], komut["tus"] = "DUR", ""
            mod, tus = "DUR", ""
            durum["uyari"] = "tarayıcı sinyali kesildi → DUR"
        durum["mod"], durum["tus"] = mod, tus
        if mod == "OTONOM":   # 2026-12-16 takim: otonomda sayar (sollama/park dahil), DUR/ELLE'de durur, panelde sifirlanir
            durum["otonom_sn"] = round(durum.get("otonom_sn", 0.0) + min(dt, 0.2), 2)
        if odo is not None:   # 2026-12-07 teshis: sollamada teker sayaci 0 okudu -> paket gelip gelmedigi gorunsun
            _kq = odo.kuyruk() if hasattr(odo, "kuyruk") else (None, None)   # 2026-12-12 enkoder teshisi
            durum["odo"] = {"cm": [round(x, 1) for x in odo.teker_cm()], "yaw": round(odo.yaw, 1),
                            "cm_cb": [round(a.oku()[0] * s / 360 * 2 * math.pi * odo.R * 100, 1) for a, s in zip(odo.akis, odo.ISARET)],
                            "kuyruk": _kq[0], "bozuk": _kq[1], "atilan": getattr(odo, "kuyruk_atilan", None), "hz": odo.hz() if hasattr(odo, "hz") else None,
                            "paket_yas_ms": [round((t - a.son_t) * 1000) if a.son_t else None for a in odo.akis]}
            # 2026-12-15: kayit 20261213_131512'de paketler ~227 sn kesikti, panel "hazir" dedi, yesil isikta teker donmedi.
            # En eski paket MOTOR_AKIS_SINIR'dan eskiyse panelde kirmizi uyari + gunluge bir satir (gecis aninda).
            _yas = [t - a.son_t if a.son_t else t - t_basla for a in odo.akis]
            _kesik = max(_yas) if max(_yas) > MOTOR_AKIS_SINIR else None
            if (_kesik is None) != (durum.get("motor_akis_kesik_s") is None):
                print(time.strftime("%H:%M:%S"), "motor akisi", "KESIK" if _kesik else "geri geldi",
                      [round(y, 2) for y in _yas], "hz", durum["odo"]["hz"], "kuyruk", _kq, flush=True)
            durum["motor_akis_kesik_s"] = None if _kesik is None else round(_kesik, 1)
        durum["hiz_otonom"], durum["hiz_elle"] = komut["hiz_otonom"], komut["hiz_elle"]
        if mod == "ELLE" or not komut.get("yesil_gecti"):   # Esc / elle surus duz gecisi iptal eder; Wi-Fi kopmasi etmez
            hz_duz = None
        if mod != "OTONOM" and sl["asama"]:      # DUR/ELLE/sinyal kesilmesi manevrayi iptal eder
            durum["sollama_durum"] = f"iptal: {mod} ({sl['asama']} sırasında)"
            sl["asama"] = ""
        durum["_sl_asama"], durum["_park_aktif"] = sl["asama"], _park.aktif   # 2026-12-16 atlama korumasi bunlarda kapali
        if odo is not None:
            _park.konum_guncelle(odo.teker_cm(), odo.yaw)
            _yaw_gecmis.append((t, odo.yaw))
            del _yaw_gecmis[:-80]
        if _park.aktif and (mod == "ELLE" or mod != "OTONOM" and _park.t_son is not None and t - _park.t_son > park.KOPMA_MAX):
            _park.sifirla()                          # kisa kopmada (tarayici sinyali) hedef durur, elle surus / uzun DUR iptal eder
        _park_bekler = bool(komut.get("sollama")) and not durum.get("sollama_tam")
        durum["park_durum"] = ("" if not komut.get("park") else "önce sollama bitmeli (L kapatılırsa hemen başlar)"
                               if _park_bekler and not _park.aktif else _park.metin)
        try:
            if mod == "OTONOM" and not komut.get("yesil_gecti"):   # 2026-12-14 takim: O -> yesil isigi bekle
                _kutu_var = (KUTU_YESIL_YERINE and komut.get("sollama")
                             and durum.get("kutu_ardisik", 0) >= KUTU_ARDISIK)   # 2026-12-16 takim
                if durum.get("yesil_ardisik", 0) < YESIL_ARDISIK and not _kutu_var:
                    robot.dur()
                    donus, hata_once = 0.0, None
                    durum["donus"], durum["uyari"] = 0.0, "yeşil ışık bekleniyor"
                    continue
                with komut_kilit:
                    if komut["mod"] != "OTONOM":   # tam bu anda DUR geldi
                        continue
                    komut["yesil_gecti"] = True
                durum["kalkis"] = (time.time(), "KUTU GORULDU - KALKIS" if _kutu_var and durum.get("yesil_ardisik", 0) < YESIL_ARDISIK
                                   else "YESIL ISIK - KALKIS")   # 2026-12-17 demo videosu: panelde gorunsun
                if _kutu_var and durum.get("yesil_ardisik", 0) < YESIL_ARDISIK:
                    print(time.strftime("%H:%M:%S"), "yesil isik yerine kutu: kalkis (kutu_ardisik",
                          durum.get("kutu_ardisik"), ")", flush=True)
                durum["uyari"] = ""
            if (mod == "OTONOM" and komut.get("park") and odo is not None and komut.get("surus") != "MECANUM"
                    and not sl["asama"] and (_park.aktif or durum.get("sollama_tam") or not komut.get("sollama"))):
                _pk = _park.adim(t)
                if _pk is not None:                  # None = park baslamadi, asagida normal surus
                    donus, hata_once = 0.0, None
                    durum["donus"], durum["uyari"] = 0.0, _park.metin
                    if _park.asama == "BITTI":       # tamam ya da olmadi: motorlar durur, mod DUR
                        robot.dur()
                        with komut_kilit:
                            komut["mod"], komut["tus"], komut["park"] = "DUR", "", False
                            komut["otonom_kilit"] = durum["otonom_kilit"] = True
                        durum["park"], durum["park_son"], durum["sollama_tam"] = False, _park.metin, not _park.sonuc
                        _park.sifirla()
                    elif any(_pk):
                        sollama_pwm(robot, *_pk)
                    else:
                        robot.dur()
                    continue
            kutu = durum.get("kutu") or {}
            if mod == "OTONOM" and odo is not None and (sl["asama"] or (
                    komut.get("sollama") and t >= sl["kilit"] and durum.get("kutu_ardisik", 0) >= KUTU_ARDISIK
                    and kutu.get("alt", 0) >= KUTU_TETIK_SATIR)):
                if sollama_adim(robot, odo, sl, t) != "takip":   # TAKIP asamasinda asagidaki normal serit takibi surer
                    donus, hata_once = 0.0, None
                    durum["donus"] = 0.0
                    continue
            if mod == "ELLE":
                durum["uyari"] = ""
                e = komut["hiz_elle"] / 100
                r = ELLE_DONUS / 100
                # 2026-12-07 takim: tuslar birlikte (W+A, W+E), A/D yokken jiro yon tutar ("dogrusallastirma ile de saga gidiyor")
                vx = (e if "w" in tus else 0.0) - (e if "s" in tus else 0.0)
                vy = (e if "q" in tus else 0.0) - (e if "e" in tus else 0.0)
                wd = (r if "a" in tus else 0.0) - (r if "d" in tus else 0.0)
                hold = (vx or vy) and not wd and odo is not None
                if hold and sl.get("elle_tus") != tus:
                    sl["elle_yaw0"] = odo.yaw
                sl["elle_tus"] = tus if hold else ""
                if hold and komut.get("elle_jiro", ELLE_JIRO) and komut.get("surus") != "MECANUM":   # 2026-12-10: Pi'de jiro yok
                    wd = max(-ELLE_YON_SINIR, min(ELLE_YON_SINIR, -ELLE_K_YON * (odo.yaw - sl["elle_yaw0"])))
                if vx or vy or wd:
                    sollama_pwm(robot, vx, vy, wd, ham=False)
                else:
                    robot.pwm(0, 0, 0, 0)
                donus, hata_once = 0.0, None
            elif mod == "OTONOM":
                if komut.get("surus") == "MECANUM" and sl["asama"] != "TAKIP":   # 2026-12-10 Pi: 026 + mecanum_buildhat
                    donus, hata_once = mec_adim(robot, sl, t, dt), None
                    durum["donus"] = round(donus, 1)
                    continue
                if hz_dur_bitis:
                    if t < hz_dur_bitis:
                        robot.dur()
                        durum["hz_durum"] = f"HEMZEMİN: {hz_dur_bitis - t:.1f} sn bekle"
                        durum["uyari"] = durum["hz_durum"]
                        donus, hata_once = 0.0, None
                        continue
                    hz_dur_bitis, hz_kilit, hz_kilit_bitis = 0.0, True, t + HZ_KILIT
                    if odo is not None and hz_yon is not None:
                        hz_duz = {"cm0": sum(odo.teker_cm()) / 4, "sure": 0.0}
                if hz_duz is not None:
                    hz_duz["sure"] += dt
                    gidilen = sum(odo.teker_cm()) / 4 - hz_duz["cm0"]
                    if gidilen < HZ_DUZ_CM and hz_duz["sure"] < HZ_DUZ_SURE:
                        donus = max(-HZ_DUZ_MAX, min(HZ_DUZ_MAX, -HZ_DUZ_K * (odo.yaw - hz_yon)))
                        hata_once = None
                        robot.ileri_donusla(komut["hiz_otonom"], donus)
                        durum["donus"], durum["uyari"] = round(donus, 1), ""
                        durum["hz_durum"] = f"geçit düz: {gidilen:.0f}/{HZ_DUZ_CM:.0f} cm"
                        continue
                    hz_duz, hz_kilit, hz_kilit_bitis = None, True, t + 2.0   # son goruntuler ~1 sn eski: ayni gecitte yeniden durma
                if hz_kilit and t >= hz_kilit_bitis and durum.get("hz_ardisik", 0) == 0:
                    hz_kilit = False
                durum["hz_durum"] = "geçiyor" if hz_kilit else ""
                if not hz_kilit and durum.get("hz_ardisik", 0) >= HZ_ARDISIK:
                    hz_dur_bitis, hz_yon = t + HZ_BEKLE, hemzemin_yonu(t)
                    durum["hemzemin_dur_say"] += 1
                    robot.dur()
                    donus, hata_once = 0.0, None
                    continue
                hata = sapma_simdi(durum["sapma_px"])   # 2026-12-14: goruntu gecikmesi duzeltmesi
                takip_yaw = (odo.yaw - sl["yaw0"]) if sl["asama"] == "TAKIP" and odo is not None else None
                if hata is None and takip_yaw is not None:   # TAKIP'te serit yok: jiroyla duz git
                    donus = max(-MAX_DONUS, min(MAX_DONUS, -TAKIP_K_YAW * takip_yaw))
                    hata_once = None
                    durum["uyari"] = f"SOLLAMA TAKIP: şerit yok → jiro ({takip_yaw:+.1f}°)"
                    robot.ileri_donusla(komut["hiz_otonom"], donus)
                    durum["donus"] = round(donus, 1)
                    continue
                if hata is None:
                    robot.dur()
                    durum["uyari"] = "şerit yok → bekliyor"
                    donus, hata_once = 0.0, None
                    continue
                durum["uyari"] = ""
                e = 0.0 if abs(hata) < OLU_BANT else hata
                fark = 0.0 if hata_once is None else e - hata_once
                hata_once = e
                taban = komut["hiz_otonom"]
                ham = (KP * e + KD * fark) * hiz_kazanc(taban)   # 2026-12-16: hiz 50
                viraj = durum.get("viraj", "")
                mx = VIRAJ_MAX_DONUS if viraj else MAX_DONUS
                hedef = -mx * math.tanh(ham / mx)  # serit sagda (sapma>0) -> saga don (donus<0)
                hedef *= VIRAJ_DONUS_SERTLIK if viraj else float(komut.get("donus_sertlik", DONUS_SERTLIK))   # 2026-12-16 virajda 0,5
                adim = DONUS_DEGISIM * dt
                donus = max(donus - adim, min(donus + adim, hedef))
                if takip_yaw is not None:   # jiro siniri: |yaw - yaw0| <= TAKIP_YAW_SINIR
                    donus = max(-TAKIP_K_YAW * (TAKIP_YAW_SINIR + takip_yaw),
                                min(TAKIP_K_YAW * (TAKIP_YAW_SINIR - takip_yaw), donus))
                yavas = bool(viraj) or (VIRAJ_YAVAS_HIZ and durum.get("yavas"))   # 2026-12-16: viraja gelmeden 40
                robot.ileri_donusla(viraj_hizi(taban) if yavas else taban, donus)
            else:
                robot.dur()
                donus, hata_once = 0.0, None
                sl.update(mec_once=None, mec_donus=0.0, mec_gecit="YOK")
                hz_dur_bitis = 0.0  # DUR/ELLE beklemeyi iptal eder (kilit kalir: ayni gecitte tekrar durmasin)
                durum["hz_durum"] = ""
            durum["donus"] = round(donus, 1)
        except Exception as exc:
            durum["motor"] = f"hata: {exc}"
            try:
                robot.dur()
            except Exception:
                pass


class O1Kamera:
    """O1: IMX219 -> ISP -> 640x480 RGB (tam gorus) -> 180 derece -> orta 640x360 BGR. capture_array() Picamera2 gibi."""

    def __init__(self):
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        self.Gst = Gst
        Gst.init(None)
        self.boru = Gst.parse_launch(elle_surus.KAMERA_BORU)
        self.sink = self.boru.get_by_name("k")
        self.boru.set_state(Gst.State.PLAYING)
        # 2026-12-15 deney: pts_yas ~6,5 kare / dongu fps (kuyruk 1'e indirilince degismedi) -> kareler ancak cekilince
        # ilerliyor olabilir. KAMERA_OKUYUCU=1: ayri is parcacigi appsink'i surekli bosaltir, yalniz en son ornegi tutar
        # (kopya/donusum yok: islemeyi dongu yapar). Geri: KAMERA_OKUYUCU=0 (eski: dongu kendisi ceker).
        self.okuyucu = os.environ.get("KAMERA_OKUYUCU", "0") == "1"
        self.cekilen = 0                                        # okuyucunun cektigi ornek sayisi (teshis)
        if self.okuyucu:
            self._son, self._kilit, self._yeni = None, threading.Lock(), threading.Event()
            threading.Thread(target=self._oku, daemon=True).start()

    def _oku(self):
        while True:
            ornek = self.sink.emit("try-pull-sample", 1000 * self.Gst.MSECOND)
            if ornek is None:
                continue
            with self._kilit:
                self._son = ornek
                self.cekilen += 1
            self._yeni.set()

    def _ornek_al(self):
        if not self.okuyucu:
            return self.sink.emit("try-pull-sample", 1000 * self.Gst.MSECOND)
        if not self._yeni.wait(1.0):
            return None
        with self._kilit:
            ornek, self._son = self._son, None
            self._yeni.clear()
        return ornek

    def capture_array(self):
        Gst, W, H = self.Gst, elle_surus.KAMERA_W, elle_surus.KAMERA_H
        while True:
            ornek = self._ornek_al()
            if ornek is None:
                durum["uyari"] = "kameradan kare gelmiyor"
                continue
            buf = ornek.get_buffer()
            # 2026-12-13: karenin cekildigi an (v4l2 damgasi -> boru hatti saati); park olcumu durustan sonraki kareyi ister
            yas = None
            try:
                saat = self.boru.get_clock()
                if saat is not None and buf.pts != Gst.CLOCK_TIME_NONE:
                    yas = (saat.get_time() - self.boru.get_base_time() - buf.pts) / 1e9
            except Exception:
                pass
            self.t_kare = time.monotonic() - (yas if yas is not None and 0 <= yas < 5 else 0.3)
            self.yas_ms = None if yas is None else round(yas * 1000)
            ok, m = buf.map(Gst.MapFlags.READ)
            if not ok:
                continue
            try:
                stride = len(m.data) // H
                rgb = np.frombuffer(m.data, np.uint8).reshape(H, stride)[:, :W * 3].reshape(H, W, 3)
                bgr = rgb.copy() if elle_surus.KAMERA_BGR_SIRA else cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)  # 2026-12-09 IMX708: tampon fiilen BGR (renk cubugu testi)
            finally:
                buf.unmap(m)
            bgr = cv2.rotate(bgr, cv2.ROTATE_180)
            y0 = (H - 360) // 2
            return np.ascontiguousarray(bgr[y0:y0 + 360])


CIZIM_OLCEK = float(os.environ.get("CIZIM_OLCEK") or 1.5)   # 2026-12-07 takim: "cozunurlugu arttir". Kartta: 1x 27 ms, 2x 77 ms/kare -> 1,5 (960x540)
MAVI = (255, 120, 0)
_ASCII = str.maketrans({"ç": "c", "Ç": "C", "ğ": "g", "Ğ": "G", "ı": "i", "İ": "I", "ö": "o", "Ö": "O", "ş": "s",
                        "Ş": "S", "ü": "u", "Ü": "U", "→": "-", "←": "-", "·": "|", "°": ""})


def _park_bekler_yazi():
    return bool(komut.get("sollama")) and not durum.get("sollama_tam") and not _park.aktif


def ciz(bgr, m, noktalar, sx, sy, hz_oran, ad_m, yolo_m):
    """O1: surus.py'deki cizim + JPEG blogu. 2026-12-03: tek panel (maske kameranin ustunde), JPEG 60.
    A53'te iki panel 1280x360 = 24,5 ms/118 KB, tek panel 640x360 = 14,8 ms/36 KB (kartta olculdu)."""
    K = 1.0 if video["acik"] else CIZIM_OLCEK   # 2026-12-17: video kaydinda 640x360 (1x ~27 ms, 1,5x ~62-87 ms)
    W, H = int(640 * K), int(360 * K)
    if K != 1:
        bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_LINEAR)
    maske = cv2.resize(RENK[m], (W, H), interpolation=cv2.INTER_NEAREST)

    def P(x, y):
        return int(x * K), int(y * K)
    # 2026-12-03 takim: "maskelenmis halini gormek istiyorum" -> G ile BINDIR (kamera+maske) <-> MASKE (yalniz maske)
    mg = MEC_GOR.get("MASKE" if komut.get("gorunum") == "MASKE" else "BINDIR") \
        if komut.get("surus") == "MECANUM" else None
    if mg is not None:   # 2026-12-10: Mecanum'da 026'nin kendi cizimi (Pi ekranindaki gibi; ~0,5 sn'de bir yenilenir)
        sol = cv2.resize(mg, (W, H), interpolation=cv2.INTER_LINEAR)
    elif komut.get("surus") == "MECANUM":
        sol = bgr.copy()
    else:
        # 2026-12-17 takim: "videoda sagdaki taraf tamamen algoritmanin isledigi olmali" -> video kaydinda MASKE gorunumu
        sol = maske.copy() if komut.get("gorunum") == "MASKE" or video["acik"] else cv2.addWeighted(bgr, 0.55, maske, 0.45, 0)
    sag = sol  # O1: ayni panel
    # 2026-11-25 takim: noktalara sayi ver. Turuncu ve sari ayri sayilir (alttan yukari 1,2,3...).
    # 2026-12-07: tuval CIZIM_OLCEK kat buyuk; koordinatlar 640x360 olcekte, P() ile cizilir.
    def yaz(img, t, xy, olc, r, kal, zemin=True):
        # 2026-12-17 (demo videosu): Hershey yalniz ASCII cizer ("->" ve Turkce harf "?" cikiyordu) -> ASCII'ye cevir;
        # yazinin arkasina koyu yari saydam serit (mor/sari yazi acik zeminde okunmuyordu).
        t = "".join(c if ord(c) < 128 else "-" for c in t.translate(_ASCII))
        o = P(*xy)
        if zemin:
            (w, h), b = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, olc * K, int(kal * K) + 2)
            x0, y0, x1, y1 = max(0, o[0] - 4), max(0, o[1] - h - 5), min(W, o[0] + w + 4), min(H, o[1] + b + 3)
            if x1 > x0 and y1 > y0:
                img[y0:y1, x0:x1] = cv2.convertScaleAbs(img[y0:y1, x0:x1], alpha=0.35)
        cv2.putText(img, t, o, cv2.FONT_HERSHEY_SIMPLEX, olc * K, (0, 0, 0), int(kal * K) + 2)
        cv2.putText(img, t, o, cv2.FONT_HERSHEY_SIMPLEX, olc * K, r, max(1, int(kal * K)))
    sol_y = [0]   # 2026-12-17: sol ust sutun (mod, yesil isik, viraj, sollama, park) ust uste binmesin diye alt alta

    def sol_satir(t, olc, r, kal=2):
        sol_y[0] += int(40 * olc) + 8
        yaz(sol, t, (12, sol_y[0]), olc, r, kal)
    # 2026-12-07 takim: "hangi yone donecegine karar veren noktalarin etrafina mavi kaplama". Karara TUM noktalar
    # girer (2. derece egri, agirlik turuncu 1 / sari 0,3); halka kalinligi agirlik. Egri mavi, okunan nokta buyuk mavi.
    eg = durum.get("_egri")
    if eg and noktalar:
        c, oku, y0, y1 = eg
        yy = np.linspace(y0, y1, 40)
        xx = np.polyval(c, yy - oku)
        cv2.polylines(sag, [np.array([P(x, y) for x, y in zip(xx, yy)], np.int32)], False, MAVI, max(2, int(2 * K)))
        cv2.circle(sag, P(float(np.polyval(c, 0)), oku), int(9 * K), MAVI, -1)
        cv2.circle(sag, P(float(np.polyval(c, 0)), oku), int(9 * K), (255, 255, 255), max(1, int(K)))
    n_tur = n_sar = 0
    for y, xm, tur, kaynak in noktalar:
        r = TURUNCU if tur == "iki" else (0, 200, 255) if tur == "tek" else (90, 90, 90)
        px, py = xm * sx, y * sy
        for kx in kaynak:   # 2026-12-07 takim: noktadan, uretildigi beyaz cizgi noktasina ince cizgi
            cv2.line(sag, P(px, py), P(kx, py), r, max(1, int(K)))
            cv2.circle(sag, P(kx, py), int(3 * K), (0, 0, 0), -1)
            cv2.circle(sag, P(kx, py), int(2 * K), (255, 255, 255), -1)
        cv2.circle(sag, P(px, py), int(9 * K), MAVI, max(1, int((3 if tur == "iki" else 1) * K)))
        cv2.circle(sag, P(px, py), int(5 * K), r, -1)
        if tur == "iki":
            n_tur += 1
            no = n_tur
        else:
            n_sar += 1
            no = n_sar
        yaz(sag, str(no), (px + 10, py + 4), 0.35, r, 1, zemin=False)
    durum["turuncu_say"], durum["sari_say"] = n_tur, n_sar
    for i, (yazi, r) in enumerate(((f"turuncu {n_tur}", TURUNCU), (f"sari {n_sar}", (0, 200, 255)))):
        if not video["acik"]:   # 2026-12-17: videoda juriye bir sey anlatmiyor
            yaz(sag, yazi, (500, 300 + 26 * i), 0.7, r, 2)
    cv2.line(sag, P(320, 120), P(320, 360), (60, 60, 60), max(1, int(K)))
    if durum["sapma_px"] is not None:
        cv2.arrowedLine(sag, P(320, 340), P(320 + durum["sapma_px"], 340), TURUNCU, int(3 * K), tipLength=0.3)
    if durum.get("hz_durum") or hz_oran >= HZ_ESIK:
        yazi = durum.get("hz_durum") or f"hemzemin %{hz_oran:.0f}"
        yaz(sag, yazi, (300, 300), 0.8, TURUNCU, 2)
    cv2.line(sag, P(0, HZ_BANT_SATIR), P(640, HZ_BANT_SATIR), (0, 90, 160), max(1, int(K)))
    mod = durum["mod"]
    renk = {"DUR": (60, 60, 230), "ELLE": (255, 255, 255), "OTONOM": TURUNCU}.get(mod, (255, 255, 255))
    sol_satir(mod, 1.4 if video["acik"] else 1.0, renk, 3 if video["acik"] else 2)   # 2026-12-17: videoda buyuk
    if mod == "OTONOM" and not komut.get("yesil_gecti"):
        sol_satir("YESIL ISIK BEKLENIYOR", 0.8, (0, 255, 0))
    elif mod == "OTONOM" and time.time() - durum.get("kalkis", (0, ""))[0] < 3.0:
        sol_satir(durum["kalkis"][1], 0.9, (0, 255, 0))
    _kutu_satiri = komut.get("sollama") and durum.get("kutu")
    if not video["acik"] and not _kutu_satiri:   # 2026-12-17: model adi "sol % | sag %" satiriyla cakisiyordu
        yaz(sol, ad_m, (12, 340), 0.9, TURUNCU if yolo_m else (255, 255, 255), 2)
    if durum.get("viraj"):
        sol_satir("VIRAJ " + ("SAG" if durum["viraj"] == "SAĞ" else "SOL"), 1.0, TURUNCU)
    if komut.get("sollama"):                     # 2026-12-07: tetik satiri (mor), kutu kutusu, asama
        mor = (255, 0, 255)
        cv2.line(sol, P(0, KUTU_TETIK_SATIR), P(640, KUTU_TETIK_SATIR), mor, max(1, int(K)))
        cv2.line(sol, P(320, 0), P(320, 360), (255, 255, 255), max(1, int(K)))   # 2026-12-12: hizalama cizgisi
        k = durum.get("kutu")
        if k:
            aci = "?" if k.get("aci") is None else f"{k['aci']:+.0f}"
            yaz(sol, f"sol %{50 - 50 * k['fark']:.0f} | sag %{50 + 50 * k['fark']:.0f} · aci {aci}", (200, 345), 0.7, (255, 255, 255), 2)
            r = mor if k["seritte"] else (160, 160, 160)
            cv2.rectangle(sol, P(k["x"], k["y"]), P(k["x"] + k["w"], k["y"] + k["h"]), r, int(2 * K))
            yaz(sol, f"kutu alt {k['alt']}", (k["x"], max(14, k["y"] - 6)), 0.6, r, 2)
        sol_satir("SOLLAMA " + (durum.get("sollama_durum") or "hazir"), 0.7, mor)
    sayim = np.bincount(m.ravel(), minlength=7) / m.size
    durum["oranlar"] = {k: round(float(sayim[i]) * 100, 1) for i, k in
                        enumerate(["arka plan", "yol", "çizgi", "kesikli", "yaya", "hemzemin", "tümsek"])}
    if komut.get("park"):                        # 2026-12-13: oturtulan mavi dikdortgen
        _pm = durum.get("park_mavi")
        if _pm:
            for _px, _py in park.ciz_noktalari(_pm):
                cv2.circle(sol, P(_px, _py), int(2 * K), (0, 255, 255), -1)
        sol_satir("PARK " + (f"mavi {_pm['x']:.0f} cm ileri, {_pm['y']:+.1f} cm sol, {_pm['aci']:+.0f} derece" if _pm else "mavi görünmüyor" if not _park_bekler_yazi() else "önce sollama bekleniyor"),
                  0.7, (0, 255, 255))
    if video["acik"]:   # 2026-12-17: jüri iki kaydin ayni anda cekildigini gorsun -> sure, kare no, surus fps
        sn = time.time() - video["t0"]
        for i, t in enumerate((f"KAYIT {int(sn // 60)}:{sn % 60:04.1f}", f"kare {video['kare']:04d}",
                               f"{durum.get('fps', 0):.1f} fps")):
            yaz(sol, t, (488, 26 + 26 * i), 0.65, (255, 255, 255), 2)
    ok, jpg = cv2.imencode(".jpg", sol, [cv2.IMWRITE_JPEG_QUALITY, 80])   # 2026-12-07: 60 -> 80
    return jpg


HAM_OTURUM = set()
CIZIM_ARALIK = float(os.environ.get("CIZIM_ARALIK") or 0.05)  # 2026-12-03: tek panel ucuz -> 20 kare/sn  # O1: sn; 2026-12-02 ortamdan ayarlanabilir
CIKIS, CIKIS_TAMAM = threading.Event(), threading.Event()  # O1: kapanista TIDL oturumunu duzgun kapat
cizim_is = {"no": 0, "veri": None}
cizim_kosul = threading.Condition()


# 2026-12-17 takim: "sayacin sagina KAYIT tusu: basinca kayit, tekrar basinca bitir" (yarisma demo videosu).
# Kart videoyu kodlamaz (surus fps'i dusmesin): cizim is parcacigi her cizimde kamera + panel JPEG'ini zaman
# damgasiyla kayitlar/video_<tarih>/ altina yazar; mp4'u laptopta video_yap.py birlestirir (sol kamera, sag panel).
# Kayit acikken cizim en cok VIDEO_CIZIM_ARALIK sn'de bir (varsayilan 0,1 = 10 kare/sn; normalde CIZIM_ARALIK).
# 2026-12-17: 0,1 sn tetigi dongu turuna (~58 ms) yuvarlaniyordu -> kayit ~6 kare/sn. 0 = her turda ciz.
VIDEO_CIZIM_ARALIK = float(os.environ.get("VIDEO_CIZIM_ARALIK") or 0.0)
video = {"acik": False, "klasor": None, "t0": 0.0, "kare": 0, "zaman": None}
video_kilit = threading.Lock()


def video_degis():
    """KAYIT tusu: kapaliysa yeni klasorde baslat, aciksa bitir. Doner: guncel durum."""
    with video_kilit:
        if video["acik"]:
            video["acik"] = False
            if video["zaman"]:
                video["zaman"].close()
                video["zaman"] = None
            print(f"video kaydi bitti: {video['klasor']} ({video['kare']} kare, "
                  f"{time.time() - video['t0']:.1f} sn)", flush=True)
        else:
            klasor = os.path.join(KAYIT_KOK, "video_" + time.strftime("%Y%m%d_%H%M%S"))
            os.makedirs(klasor, exist_ok=True)
            video.update(acik=True, klasor=klasor, t0=time.time(), kare=0,
                         zaman=open(os.path.join(klasor, "zaman.txt"), "a"))
            print(f"video kaydi basladi: {klasor}", flush=True)
        durum["video"] = video_durum()


def video_durum():
    return {"acik": video["acik"], "kare": video["kare"], "ad": os.path.basename(video["klasor"] or ""),
            "sn": round(time.time() - video["t0"], 1) if video["acik"] else None}


# 2026-12-17 takim: videoda tek goruntu (paneldeki maske hali); ham kamera JPEG'i yazilmaz. Geri: VIDEO_KAMERA=1
VIDEO_KAMERA = os.environ.get("VIDEO_KAMERA", "0") == "1"


def video_yaz(bgr, jpg):
    """Cizim is parcaciginda: kayit aciksa kamera (ham) + panel JPEG'i yaz."""
    if not video["acik"]:
        return
    ok, kam = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90]) if VIDEO_KAMERA else (True, None)
    with video_kilit:
        if not video["acik"] or not ok:
            return
        n, t = video["kare"], time.time()
        if kam is not None:
            with open(os.path.join(video["klasor"], f"{n:06d}_k.jpg"), "wb") as f:
                f.write(kam.tobytes())
        with open(os.path.join(video["klasor"], f"{n:06d}_p.jpg"), "wb") as f:
            f.write(jpg.tobytes())
        video["zaman"].write(f"{n} {t:.3f} {durum.get('fps', 0):.1f}\n")   # kare, unix zaman (yazilis), surus fps
        video["zaman"].flush()
        video["kare"] = n + 1
        durum["video"] = video_durum()


def cizim_dongusu():
    """O1: cizim + JPEG surus dongusunden ayri is parcaciginda (kontrol gecikmesine eklenmesin)."""
    global son_jpeg
    son_no = 0
    while True:
        with cizim_kosul:
            cizim_kosul.wait_for(lambda: cizim_is["no"] != son_no)
            son_no, veri = cizim_is["no"], cizim_is["veri"]
        t = time.perf_counter()
        jpg = ciz(*veri)
        try:
            video_yaz(veri[0], jpg)   # 2026-12-17 KAYIT tusu
        except Exception as e:
            print(f"video kaydi hatasi: {e}", flush=True)
        onceki = durum.get("cizim_ms")
        ms = (time.perf_counter() - t) * 1000
        durum["cizim_ms"] = round(ms if onceki is None else 0.8 * onceki + 0.2 * ms, 1)
        with kilit:
            son_jpeg = jpg.tobytes()
            kilit.notify_all()


# 2026-12-02 deney: ORT_IPLIK=N verilirse TIDL oturumu N is parcacigi + spin kapali (bos donen ORT iplikleri CPU yiyordu)
TIDL_SO = None
if os.environ.get("ORT_IPLIK"):
    TIDL_SO = ort.SessionOptions()
    TIDL_SO.intra_op_num_threads = int(os.environ["ORT_IPLIK"])
    TIDL_SO.inter_op_num_threads = 1
    TIDL_SO.add_session_config_entry("session.intra_op.allow_spinning", "0")
    print(f"ORT_IPLIK={os.environ['ORT_IPLIK']} spin kapali", flush=True)


def _park_olcum(r, t):
    """Park surecinden gelen olcum; t = karenin cekildigi an."""
    if komut.get("park"):
        durum["park_mavi"] = r
        durum["park_yas_ms"] = round((time.monotonic() - t) * 1000)
        _park.besle(r, t)


def kamera_dongusu():
    global son_jpeg
    s = ort.SessionOptions()
    s.intra_op_num_threads = 3
    oturumlar = []
    for yol in MODELLER:
        tidl = os.path.splitext(yol)[0] + ".tidl"  # O1: yaninda <ad>.tidl klasoru varsa C7x hizlandirici
        if not os.path.isdir(tidl):  # teslim reposu duzeni: model/<ad>.onnx + model/<ad>_tidl/
            tidl = os.path.splitext(yol)[0] + "_tidl"
        if os.path.isdir(tidl):
            o = ort.InferenceSession(yol, *([TIDL_SO] if TIDL_SO else []), providers=["TIDLExecutionProvider", "CPUExecutionProvider"], provider_options=[
                {"tidl_tools_path": "null", "artifacts_folder": tidl, "core_number": 1}, {}])
            print(f"{yol}: TIDL ({tidl})", flush=True)
        else:
            o = ort.InferenceSession(yol, s, providers=["CPUExecutionProvider"])
        oturumlar.append((model_adi(yol), "yolo" in os.path.basename(yol).lower(), o, o.get_inputs()[0].name,
                          tuple(o.get_inputs()[0].shape[2:])))
        if "_ham" in os.path.basename(yol):  # O1: normalizasyon modelin icinde (1x1 conv), giris ham BGR 0-255
            HAM_OTURUM.add(id(o))
    durum["modeller"] = [a for a, *_ in oturumlar]
    cam = O1Kamera()  # O1: Picamera2 yerine
    time.sleep(2)
    pozlamayi_sabitle(cam)
    zaman = []
    klasor = os.path.join(KAYIT_KOK, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(klasor, exist_ok=True)
    gunluk = open(os.path.join(klasor, "gunluk.jsonl"), "a")
    durum["kayit"] = klasor
    son_kayit, kare_no, son_isaret = 0.0, 0, 0
    # 2026-12-02 boru hatti: uretici is parcacigi kamera + model (C7x) yapar, ana dongu ayni anda bir onceki
    # karenin serit hesabini yapar. Kuyruk 1 kare: uretici en cok bir kare onde gider.
    kuyruk = queue.Queue(maxsize=1)

    def uretici():
        while not CIKIS.is_set():
            try:
                u0 = time.perf_counter()
                ad_m, yolo_m, oturum, giris, (gh_m, gw_m) = oturumlar[komut["model"] % len(oturumlar)]
                bgr = cam.capture_array()
                t_kare = cam.t_kare
                uk = time.perf_counter()
                if komut.get("surus") == "MECANUM":   # 2026-12-10 takim: "mecanum modunda miniunet kullanmasin" -> model calismaz
                    # bos sinif haritasi: MiniUNet'e bagli serit noktasi / hemzemin / kutu (sollama) bu modda susar
                    ad_m, yolo_m, m, u1 = "model yok (Mecanum 026)", False, np.zeros((90, 160), np.uint8), time.perf_counter()
                else:
                    k = bgr if yolo_m or (gh_m, gw_m) == bgr.shape[:2] else cv2.resize(bgr, (gw_m, gh_m), interpolation=cv2.INTER_AREA)
                    if yolo_m:  # 2026-11-25 takim: YOLO26n-seg ile surus denemesi; ayni 90x160 sinif haritasina cevrilir
                        x = yolo_girisi(bgr)
                        u1 = time.perf_counter()
                        m = yolo_haritasi(*oturum.run(None, {giris: x}), esik=0.1)
                    elif id(oturum) in HAM_OTURUM:  # O1: ham BGR; model ArgMax iceriyorsa cikis zaten sinif haritasi
                        x = k.transpose(2, 0, 1)[None].astype(np.float32)
                        u1 = time.perf_counter()
                        o = oturum.run(None, {giris: x})[0]
                        m = (o[0, 0] if o.shape[1] == 1 else o[0].argmax(0)).astype(np.uint8)
                    else:
                        x = cv2.cvtColor(k, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                        x = ((x - ORTALAMA) / SAPMA).transpose(2, 0, 1)[None].astype(np.float32)
                        u1 = time.perf_counter()
                        m = oturum.run(None, {giris: x})[0][0].argmax(0).astype(np.uint8)
                u2 = time.perf_counter()
                is_ = (bgr, m, ad_m, yolo_m, uk - u0, u1 - uk, u2 - u1, t_kare)
            except Exception as exc:
                print(f"uretici hata: {exc!r}", flush=True)
                time.sleep(0.2)
                continue
            while not CIKIS.is_set():
                try:
                    kuyruk.put(is_, timeout=0.5)
                    break
                except queue.Full:
                    pass

    uretici_ip = threading.Thread(target=uretici, daemon=True)
    uretici_ip.start()
    while True:
        if CIKIS.is_set():  # O1: oturumlari birak -> TIDL_subgraphRtDelete; kamera boru hattini durdur
            print("kapanis: kamera dongusu cikiyor", flush=True)
            uretici_ip.join(10)  # 2026-12-02: model calisirken oturum birakilmasin
            print("kapanis: uretici " + ("durdu" if not uretici_ip.is_alive() else "UYARI hala calisiyor"), flush=True)
            oturumlar.clear()
            oturum = None
            import gc
            gc.collect()
            print("kapanis: oturumlar birakildi", flush=True)
            CIKIS_TAMAM.set()
            try:
                cam.boru.set_state(cam.Gst.State.NULL)
                print("kapanis: kamera kapandi", flush=True)
            except Exception:
                pass
            return
        t0 = time.perf_counter()
        try:
            bgr, m, ad_m, yolo_m, d_kamera, d_hazirla, d_model, t_kare = kuyruk.get(timeout=1)
        except queue.Empty:
            continue
        durum["model"] = ad_m
        if komut.get("surus") == "MECANUM":           # 2026-12-10: 026 surecine son kare (bostaysa islenir)
            if _serit026["s"] is None:
                _serit026["s"] = Serit026()
            _serit026["s"].ver(bgr)
        tk = time.perf_counter()  # kuyrukta bekleme bitti
        ham_kare = bgr.copy()
        t1 = t2 = time.perf_counter()
        gh, gw = m.shape
        sx, sy = 640 / gw, 360 / gh
        m_ham = m
        if UST_KES_SATIR > 0:   # 2026-12-08 takim: 180 ustu islenmez
            m = m.copy()
            m[:int(UST_KES_SATIR / sy)] = 0
        hz_oran = float((m[int(HZ_BANT_SATIR / sy):] == 5).mean() * 100)
        durum["hz_oran"] = round(hz_oran, 1)
        durum["hz_ardisik"] = durum.get("hz_ardisik", 0) + 1 if hz_oran >= HZ_ESIK else 0
        _yontem = komut.get("serit_yontemi", SERIT_YONTEMI)
        parlaklik_yaz(bgr if koyu_acik() else None, m.shape)
        noktalar = serit_merkezi(m) if _yontem == "satir" else []   # 2026-12-08: kus modlarinda satir esleme calismaz (kartta 54 ms/kare)
        durum["serit_geo"] = serit_geometri(noktalar, sx, sy) if noktalar else None   # 2026-12-12: yalniz gunluk (aci guvenilmez)
        # 2026-12-07 kamera ayari icin: satirda goruntu ortasinin hem solunda hem saginda cizgi olan satir orani,
        # ceyrek bantlarda (ust ceyrek ufuk/oda; 2., 3., alt). Ustel ortalama ~5 kare.
        _c = (m == 2) | (m == 3)
        _iki = _c[:, :_c.shape[1] // 2].any(1) & _c[:, _c.shape[1] // 2:].any(1)
        _q = _c.shape[0] // 4
        _yeni = [float(_iki[_q * k:_q * (k + 1)].mean() * 100) for k in (1, 2, 3)]
        _once = durum.get("_iki_ham") or _yeni
        durum["_iki_ham"] = [0.8 * a + 0.2 * b for a, b in zip(_once, _yeni)]
        durum["iki_cizgi"] = {"c2": round(durum["_iki_ham"][0]), "c3": round(durum["_iki_ham"][1]),
                              "alt": round(durum["_iki_ham"][2]), "ort": round(sum(durum["_iki_ham"]) / 3)}
        durum["kare_yas_ms"] = round((time.monotonic() - t_kare) * 1000)
        durum["kamera_cekilen"] = getattr(cam, "cekilen", None)   # 2026-12-15 okuyucu deneyi: cekilen ornek sayaci
        durum["pts_yas_ms"] = getattr(cam, "yas_ms", None)   # 2026-12-14: kare koda geldiginde yasi (None = damga okunamadi, kare_yas 300 ms varsayar)
        if not komut.get("yesil_gecti"):         # 2026-12-14: yesil isik yalniz baslamadan once aranir
            durum["yesil_px"] = yesil_isik_px(bgr)
            durum["yesil_ardisik"] = durum.get("yesil_ardisik", 0) + 1 if durum["yesil_px"] >= YESIL_MIN_PX else 0
        else:
            durum["yesil_px"], durum["yesil_ardisik"] = None, 0
        if komut.get("park"):                    # 2026-12-13: park acikken her modda; olcum ayri surecte (bkz. park.Servis)
            if _park_servis["s"] is None or not _park_servis["s"].canli():
                _park_servis["s"] = park.Servis()
            _park_servis["s"].ver(bgr, t_kare, _park_olcum)
        else:
            durum["park_mavi"] = None
        if komut.get("sollama"):                 # 2026-12-07: yalniz sollama acikken (DUR'da da: esik ayari icin)
            kutu = kutu_bul(bgr, m_ham)
            durum["kutu"] = kutu
            durum["kutu_ardisik"] = durum.get("kutu_ardisik", 0) + 1 if kutu and kutu["seritte"] else 0
        else:
            durum["kutu"], durum["kutu_ardisik"] = None, 0
            kutu = kutu_bul(bgr, m_ham) if KUTU_ONU and noktalar else None   # durum["kutu"]'ya yazilmaz: sollama tetiklenmesin
        noktalar, durum["kutu_onu"] = kutu_onu_noktalari(noktalar, kutu, sy)   # 2026-12-14 takim
        if _yontem == "satir":   # 2026-12-08: kus modlarinda bu blok rota=KARMA yazip yarisa giriyordu
            _tx = [n[1] * sx for n in noktalar if n[2] == "iki"]   # 2026-12-08: turuncu rota
            _turuncu_gecmis.append(float(np.median(_tx)) if len(_tx) >= TURUNCU_ROTA_MIN else None)
            del _turuncu_gecmis[:-TURUNCU_ROTA_KARE]
            _kararli = (komut.get("turuncu_rota", TURUNCU_ROTA) and len(_turuncu_gecmis) == TURUNCU_ROTA_KARE
                        and None not in _turuncu_gecmis
                        and max(abs(a - b) for a, b in zip(_turuncu_gecmis, _turuncu_gecmis[1:])) < TURUNCU_ROTA_TOL)
            durum["rota"] = "TURUNCU" if _kararli else "KARMA"
            _sari = [n for n in noktalar if n[2] == "tek"]
            _ns = len(_sari)
            _sag_cizgi = sum(1 for n in _sari if n[3] and n[3][0] > n[1] * sx)   # nokta, saginda kalan cizgiden uretilmis
            _tek_taraf = _ns > 0 and max(_sag_cizgi, _ns - _sag_cizgi) >= SARI_TEK_TARAF_ORAN * _ns   # 2026-12-08 takim
            durum["sari_taraf"] = ("SAĞ çizgi" if _sag_cizgi * 2 >= _ns else "SOL çizgi") if _tek_taraf else ("İKİ TARAF" if _ns else "")
            _sari_baskin = (_ns > 0 and _tek_taraf and not (koyu_acik() and len(_tx) >= SARI_YOK_TURUNCU_MIN)
                            and _ns >= float(komut.get("sari_kat", SARI_BASKIN_KAT)) * len(_tx))   # 2026-12-08 takim
            _yalniz_tur = not _sari_baskin and (_kararli or len(_tx) >= SARI_YOK_TURUNCU_MIN)   # 2026-12-08 takim: turuncu varken sari yok
            if _sari_baskin:
                durum["rota"] = "SARI"
                rota_nok = [n for n in noktalar if n[2] == "tek"]
            else:
                if _yalniz_tur and not _kararli:
                    durum["rota"] = "TURUNCU (sarısız)"
                if _yalniz_tur:
                    rota_nok = [n for n in noktalar if n[2] == "iki"]
                elif komut.get("sari_cogunluk", SARI_COGUNLUK) and _ns and not _tek_taraf:   # 2026-12-08 takim: cogunluk
                    _sag_cok = _sag_cizgi * 2 >= _ns
                    rota_nok = [n for n in noktalar if n[2] == "iki" or ((n[3] and n[3][0] > n[1] * sx) == _sag_cok)]
                    durum["rota"] = "KARMA (çoğunluk)"
                else:
                    rota_nok = noktalar
        else:
            rota_nok = []
        if komut.get("surus") == "MECANUM":           # 2026-12-10: suren algi 026 -> rota satirinda onun sonucu
            v = durum.get("mec") or {}
            durum["rota"] = ("MECANUM 026: " + (v["hata"] if "hata" in v else
                             f"sapma {v.get('sapma', 0):+.0f} · güven %{100 * v.get('guven', 0):.0f} · {v.get('viraj', '?')}"
                             f"{' · HEMZEMİN' if v.get('hemzemin') else ''} · {v.get('ms', '?')} ms")) if v else "MECANUM 026: bekleniyor"
        ham = None
        if _yontem == "kus_kalman":                                # 2026-12-08 kus + Kalman
            _yaw = (durum.get("odo") or {}).get("yaw")
            _dy = math.radians(_yaw - _kus_yaw["son"]) if (_yaw is not None and _kus_yaw["son"] is not None) else 0.0
            _kus_yaw["son"] = _yaw
            _ks = _kus_takip.guncelle(m, _dy)
            if _ks is not None:
                ham = max(-320.0, min(320.0, _ks["sapma_px"]))
                durum["_egri"] = _ks["egri"]
                durum["rota"] = ("KUŞ+K tahmin" if _ks["tahmin"] else "KUŞ+K") + f" ({_ks['sol']}/{_ks['sag']})" + (" RED" if _ks["red"] else "")
                noktalar = _ks["noktalar"]
            else:
                durum["rota"] = "KUŞ+K: çizgi yok"
                noktalar = []
        elif _yontem == "kus":   # 2026-12-08 kus bakisi
            _ks = serit_kus.uydur(m, onceki=_kus_onceki["a"])
            if _ks is not None:
                _kus_onceki["a"], _kus_onceki["kayip"] = _ks["a"], 0
                ham = max(-320.0, min(320.0, _ks["sapma_px"]))
                durum["_egri"] = _ks["egri"]
                durum["rota"] = f"KUŞ ({_ks['sol']} sol / {_ks['sag']} sağ)"
                noktalar = _ks["noktalar"]
            else:
                _kus_onceki["kayip"] += 1
                if _kus_onceki["kayip"] > 10:        # ~0,5 sn serit yok: onceki serit unutulur
                    _kus_onceki["a"] = None
                durum["rota"] = "KUŞ: çizgi yok"
                noktalar = []
        elif noktalar:
            # 2026-11-24 duzeltme: "uzak - yakin" farki robot seride capraz durunca da buyuyordu
            # (perspektif) -> duz yolda surekli VIRAJ SAG/SOL, salinim. Yerine: noktalara 2. derece
            # egri uydur, ILERI_BAKIS_SATIR'daki serit ortasi = hata (sapma + yon hatasi birlikte).
            # Kayit 1'de duz yolda bu deger +-5 px, virajda 150-290 px.
            ys = np.array([(n[0] + 0.5) * sy for n in rota_nok])   # 2026-12-08: rota_nok (kararliysa yalniz turuncu)
            xs = np.array([n[1] * sx for n in rota_nok])
            # 2026-11-25 takim: turuncu (iki cizgi arasi) agirlik 1, sari (tek cizgiden tahmin) 0,3.
            # np.polyfit w artigi carpar (kare hata w^2 ile tartilir) -> karekok ver: etkin agirlik 1 / 0,3.
            agirlik = np.array([AGIRLIK_TURUNCU if n[2] == "iki" else AGIRLIK_SARI for n in rota_nok])
            if len(rota_nok) >= 6 and np.ptp(ys) > 40:
                # 2026-12-06: tarama en uste genisleyince noktalar 0-130 px'te; 200'de okumak ekstrapolasyon
                # (6 kayit karesinde duz/ortada hata -12..+16 px) -> en alttaki noktadan asagida okuma (-3..+1 px).
                oku = float(komut.get("bakis_satir", ILERI_BAKIS_SATIR)) if PI_29KAS else min(ILERI_BAKIS_SATIR, float(ys.max()))  # 2026-12-08: Pi 29 Kas = hep ILERI_BAKIS_SATIR (Pi'de 200, bu kamerada 250)
                if koyu_acik():
                    oku = max(oku, float(ys.min()))
                _c, _ic = _egri_uydur(ys, xs, agirlik, oku, ransac=komut.get("rota_ransac", ROTA_RANSAC))   # 2026-12-08 RANSAC secenegi
                ham = float(np.polyval(_c, 0)) - 320
                durum["_egri"] = (_c.tolist(), oku, float(ys.min()), float(ys.max()))   # 2026-12-07 cizim: mavi egri
            else:
                ham = float(np.average(xs, weights=agirlik)) - 320
                durum["_egri"] = None
            ham = max(-320.0, min(320.0, ham))
        _ham_olcum = ham
        ham, _atladi = atlama_suz(ham, t_kare, bool(durum.get("_sl_asama")) or bool(durum.get("_park_aktif")))
        durum["atlama"] = _atladi
        if _atladi:
            durum["rota"] = (durum.get("rota") or "") + f" · ATLAMA RED ({_ham_olcum:+.0f})"
        if ham is not None:
            onceki = durum.get("_hata_yumusak")
            yum = ham if (onceki is None or _yontem == "kus_kalman") else YUMUSATMA * ham + (1 - YUMUSATMA) * onceki   # Kalman zaten yumusatir
            durum["_hata_yumusak"] = yum
            # viraj: yalniz gosterim + hiz/donus tavani; ardisik karelerde buyuk hata gerekir
            buyuk = abs(yum) > VIRAJ_GIRIS_PX if not durum.get("viraj") else abs(yum) > VIRAJ_CIKIS_PX
            durum["_viraj_say"] = durum.get("_viraj_say", 0) + 1 if buyuk else 0
            durum["viraj"] = ("SAĞ" if yum > 0 else "SOL") if durum["_viraj_say"] >= VIRAJ_KARE else ""
            durum["_yak_say"] = durum.get("_yak_say", 0) + 1 if abs(yum) > YAKLASMA_PX else 0   # 2026-12-16
            durum["yavas"] = bool(durum["viraj"]) or durum["_yak_say"] >= YAKLASMA_KARE
            durum["egrilik_px"] = round(_ham_olcum, 1)   # 2026-12-16: olculen ham (atlama korumasindan once; oynatma icin)
            durum["_sapma_t"] = t_kare
            durum["sapma_px"] = round(yum, 1)
        else:
            durum["sapma_px"] = None
            durum["egrilik_px"] = None
            durum["_hata_yumusak"] = None
            durum["_viraj_say"] = 0
        t3 = time.perf_counter()  # O1 profil: serit hesabi bitti
        t4 = time.perf_counter()
        if time.perf_counter() - durum.get("_son_cizim", 0) >= (min(CIZIM_ARALIK, VIDEO_CIZIM_ARALIK) if video["acik"] else CIZIM_ARALIK):  # O1: en cok 10 kare/sn ciz; 2026-12-17 video kaydinda 10 kare/sn
          durum["_son_cizim"] = time.perf_counter()
          with cizim_kosul:  # O1: cizim/JPEG ayri is parcaciginda
              cizim_is["veri"] = (bgr, m, list(noktalar), sx, sy, hz_oran, ad_m, yolo_m)
              cizim_is["no"] += 1
              cizim_kosul.notify()
        t5 = time.perf_counter()
        zaman = (zaman + [time.perf_counter() - t0])[-30:]
        durum["fps"] = round(len(zaman) / sum(zaman), 1)
        durum["model_ms"] = round(d_model * 1000, 1)
        isaret = komut["isaret_say"]
        hareket = durum["mod"] == "ELLE" or (OTONOM_KAYIT and durum["mod"] == "OTONOM")
        if (hareket and time.monotonic() - son_kayit >= KAYIT_ARALIK) or isaret != son_isaret:
            son_kayit = time.monotonic()
            ad = f"{kare_no:06d}"
            cv2.imwrite(os.path.join(klasor, ad + ".jpg"), ham_kare, [cv2.IMWRITE_JPEG_QUALITY, 95])
            gunluk.write(json.dumps({"kare": ad, "t": round(time.time(), 2), "mod": durum["mod"],
                                     "tus": durum["tus"], "sapma": durum["sapma_px"], "yesil_px": durum.get("yesil_px"), "duzelt": durum.get("duzelt_px"), "bakis": komut.get("bakis_satir"), "egrilik": durum.get("egrilik_px"), "model": ad_m, "tablo": komut.get("tablo", 1), "cpu_c": durum.get("pi", {}).get("cpu_c"), "vin": durum.get("motorlar", {}).get("vin"), "hiz": komut["hiz_otonom"], "hz": durum["hz_oran"], "hz_durum": durum.get("hz_durum", ""), "viraj": durum.get("viraj"), "yavas": durum.get("yavas"), "rota": durum.get("rota"), "atlama": durum.get("atlama"), "otonom_sn": durum.get("otonom_sn"), "donus": durum["donus"],
                                     "isaret": isaret != son_isaret, "kutu": durum.get("kutu"), "kutu_onu": durum.get("kutu_onu"),
                                     "sollama": durum.get("sollama_durum"), "park": durum.get("park_durum") or durum.get("park_son"), "mavi": durum.get("park_mavi"), "kare_yas": durum.get("kare_yas_ms"), "pts_yas": durum.get("pts_yas_ms"), "fps": durum.get("fps"), "mavi_yas": durum.get("park_yas_ms"), "geo": durum.get("serit_geo"), "surus": komut.get("surus"), "mec": durum.get("mec") if komut.get("surus") == "MECANUM" else None,
                                     # 2026-12-09 takim: "kayda teker ve jiroyu ekle" (elle sollamayi algoritmaya aktarmak icin)
                                     "odo": durum.get("odo"), "hiz_elle": komut["hiz_elle"]}) + "\n")
            gunluk.flush()
            kare_no += 1
            durum["kayit_kare"] = kare_no
            son_isaret = isaret
        t6 = time.perf_counter()
        pr = {"kuyruk_bekle": tk - t0, "kamera_bekle": d_kamera, "hazirla": d_hazirla, "model": d_model,
              "serit": t3 - t2, "devir": t5 - t3,
              "kayit": t6 - t5}
        onceki_pr = durum.get("profil_ms") or {}
        durum["profil_ms"] = {k: round(0.8 * onceki_pr.get(k, v * 1000) + 0.2 * v * 1000, 1) for k, v in pr.items()}
        pass  # O1: son_jpeg cizim_dongusu'nde


SAYFA = """<!doctype html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Şerit Sürüş</title>
<style>body{margin:0;background:#0b0b0b;color:#fff;font-family:system-ui,sans-serif}
h1{font-size:18px;margin:12px 16px;color:#ff7a1a}img{width:100%;display:block}
.k{display:flex;flex-wrap:wrap;gap:8px;padding:12px 16px}.k div{background:#1a1a1a;border:1px solid #333;
border-radius:8px;padding:8px 12px}.k b{color:#ff7a1a;font-size:20px;display:block}
#mod{font-size:28px;font-weight:700;padding:4px 16px}.DUR{color:#e33}.ELLE{color:#fff}.OTONOM{color:#ff7a1a}
.not{padding:0 16px 16px;color:#aaa;font-size:14px;line-height:1.6}kbd{background:#222;border:1px solid #555;
border-radius:4px;padding:1px 6px;color:#fff}#uy{color:#ff7a1a;padding:0 16px;min-height:20px}
.hz{display:flex;flex-wrap:wrap;gap:24px;padding:4px 16px 10px}.hz label{display:flex;align-items:center;gap:8px}
.hz b{color:#ff7a1a;min-width:28px}.hz input{accent-color:#ff7a1a;width:180px}</style></head><body>
<h1>Şerit Sürüş — <button id='mb' onclick='modelDegis()' style='background:#ff7a1a;color:#000;border:0;border-radius:6px;padding:4px 12px;font-weight:700;font-size:16px;cursor:pointer'>MODEL: …</button> <button id='tb' onclick='tabloDegis()' style='background:#fff;color:#000;border:0;border-radius:6px;padding:4px 12px;font-weight:700;font-size:16px;cursor:pointer'>TABLO: …</button></h1><div id="mod" class="DUR">DUR</div><div id="uy"></div>
<div class="hz"><label>Otonom hız <b id="ho">-</b>
<input type="range" id="so" min="5" max="100" step="5" oninput="hizGonder('hiz_otonom',this.value)"></label>
<label>Elle hız <b id="he">-</b>
<input type="range" id="se" min="5" max="100" step="5" oninput="hizGonder('hiz_elle',this.value)"></label></div>
<img src="/akis"><div class="k" id="k"></div>
<div class="not"><kbd>W</kbd> <kbd>A</kbd> <kbd>S</kbd> <kbd>D</kbd> basılı tut = elle sür (bırakınca durur) ·
<kbd>O</kbd> = otonom · <kbd>M</kbd> = model değiştir · <kbd>+</kbd>/<kbd>−</kbd> = otonom hız ±5 · <kbd>K</kbd> = "burada sapıttı" işareti · <kbd>L</kbd> = sollama aç/kapa ·<kbd>ESC</kbd> veya <kbd>Boşluk</kbd> = DUR.<br>
Sekme odakta değilse ya da kapanırsa robot 0,5 sn içinde durur.<br>
Sağ görüntü: turuncu nokta = iki çizgi arası şerit ortası, sarı = tek çizgiden tahmin, gri = sadece yol. Ok = sapma.</div>
<script>
let mod="DUR",tus="";
function tabloDegis(){fetch('/komut',{method:'POST',body:JSON.stringify({tablo_degis:1})}).catch(()=>{})}
function modelDegis(){fetch('/komut',{method:'POST',body:JSON.stringify({model_degis:1})}).catch(()=>{})}
let hizO=null,hizE=null,surukle=0;
function hizGonder(a,v){surukle=Date.now();const o={};o[a]=+v;if(a==='hiz_otonom'){hizO=+v;document.getElementById('ho').textContent=v}
 else{hizE=+v;document.getElementById('he').textContent=v}
 fetch('/komut',{method:'POST',body:JSON.stringify(o)}).catch(()=>{})}
// 2026-12-02: tek istek yolda; beklerken yalniz en son komut saklanir (tunelde kuyruk = saniyelerce gecikme)
let yolda=false,bekleyen=false;
function gonder(){if(yolda){bekleyen=true;return}yolda=true;bekleyen=false;
 fetch('/komut',{method:'POST',body:JSON.stringify({mod,tus})}).catch(()=>{}).finally(()=>{yolda=false;if(bekleyen)gonder()})}
document.addEventListener('keydown',e=>{const k=e.key.toLowerCase();
 if(e.repeat&&'wasd'.includes(k)){e.preventDefault();return;}  // 2026-12-02: tus tekrari istek uretmesin
 if(k==='escape'||k===' '){mod="DUR";tus="";}
 else if(k==='o'){mod="OTONOM";tus="";}
 else if(k==='+'||k==='='||k==='-'){if(hizO!==null)hizGonder('hiz_otonom',Math.max(5,Math.min(100,hizO+(k==='-'?-5:5))));e.preventDefault();return;}
 else if(k==='m'){modelDegis();e.preventDefault();return;}
 else if(k==='l'){fetch('/komut',{method:'POST',body:JSON.stringify({sollama_degis:1})});e.preventDefault();return;}
 else if(k==='t'){tabloDegis();e.preventDefault();return;}
 else if(k==='k'){fetch('/komut',{method:'POST',body:JSON.stringify({isaret:1})});e.preventDefault();return;}
 else if(k.length===1&&'wasd'.includes(k)){mod="ELLE";tus=k;}
 else return; e.preventDefault(); gonder();});
document.addEventListener('keyup',e=>{const k=e.key.toLowerCase(); if(mod==="ELLE"&&k===tus){tus="";gonder();}});
window.addEventListener('blur',()=>{mod="DUR";tus="";gonder();});
setInterval(()=>{if(document.hasFocus())gonder();},150);
async function g(){try{const d=await (await fetch('/durum')).json();
const m=document.getElementById('mod');m.textContent=d.mod+(d.tus?' · '+d.tus.toUpperCase():'');m.className=d.mod;
document.getElementById('uy').textContent=d.uyari||'';
if(Date.now()-surukle>1000&&d.hiz_otonom!==undefined){hizO=d.hiz_otonom;hizE=d.hiz_elle;
 document.getElementById('so').value=hizO;document.getElementById('ho').textContent=hizO;
 document.getElementById('se').value=hizE;document.getElementById('he').textContent=hizE;}
document.getElementById('tb').textContent='TABLO: '+(d.tablo||'YENİ')+' ⇄';
document.getElementById('mb').textContent='MODEL: '+(d.model||'?')+((d.modeller||[]).length>1?' ⇄':'');
let h=`<div>FPS<b>${d.fps}</b></div><div>Model<b>${d.model_ms} ms</b></div>
<div>Sapma<b>${d.sapma_px===null?'şerit yok':d.sapma_px+' px'}</b></div><div>Dönüş<b>${d.donus}</b></div>
<div>Viraj<b>${d.viraj||'düz'}</b></div><div>Ham hata<b>${d.egrilik_px??'-'}</b></div>
<div>Motor<b style="font-size:14px">${d.motor}</b></div>
<div>Hemzemin<b>%${d.hz_oran??0}${d.hz_durum?' · '+d.hz_durum:''}</b></div><div>Hz duruş<b>${d.hemzemin_dur_say||0}</b></div>
<div>Sollama<b style="font-size:14px">${d.sollama?(d.sollama_durum||'açık'):'kapalı'}${d.kutu?' · kutu alt '+d.kutu.alt:''}</b></div>
<div>Kayıt<b>${d.kayit_kare||0} kare</b></div><div>İşaret<b>${d.isaret_say||0}</b></div>`;
for(const [k,v] of Object.entries(d.oranlar))if(v>0)h+=`<div>${k}<b>%${v}</b></div>`;
document.getElementById('k').innerHTML=h}catch(e){}}setInterval(g,300)
</script></body></html>"""

# 2026-11-29 takim: yeni arayuz ayri dosyada (sayfa.html); yoksa yukaridaki eski sayfa.
_SAYFA_YOLU = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sayfa.html")
if os.path.exists(_SAYFA_YOLU):
    with open(_SAYFA_YOLU, encoding="utf-8") as _f:
        SAYFA = _f.read()

# 2026-11-29 takim: Pi sicakliklari arayuzde. 2 sn'de bir okunur; gecmis 120 ornek (4 dk).
KISMA_BITLERI = {0: "düşük gerilim", 1: "frekans sınırlı", 2: "kısılmış", 3: "sıcaklık sınırı"}


def _hwmon(ad, dosya):
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if open(os.path.join(h, "name")).read().strip() == ad:
                return float(open(os.path.join(h, dosya)).read())
        except (OSError, ValueError):
            pass
    return None


def _vcgencmd(*a):
    try:
        return subprocess.run(["vcgencmd", *a], capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def pi_saglik_dongusu():
    gecmis = []
    while True:
        p = {}
        c = _hwmon("cpu_thermal", "temp1_input")
        if c is None:  # O1: hwmon cpu_thermal yok -> thermal_zone'larin en sicagi
            try:
                c = max(float(open(z).read()) for z in glob.glob("/sys/class/thermal/thermal_zone*/temp"))
            except (OSError, ValueError):
                c = None
        p["cpu_c"] = None if c is None else round(c / 1000, 1)
        c = _hwmon("rp1_adc", "temp1_input")
        p["rp1_c"] = None if c is None else round(c / 1000, 1)
        c = _hwmon("nvme", "temp1_input")
        p["ssd_c"] = None if c is None else round(c / 1000, 1)
        f = _hwmon("pwmfan", "fan1_input")
        p["fan_rpm"] = None if f is None else int(f)
        v = _vcgencmd("pmic_read_adc", "EXT5V_V")
        try:
            p["ext5v"] = round(float(v.split("=")[1].rstrip("V")), 3)
        except (IndexError, ValueError):
            p["ext5v"] = None
        t = _vcgencmd("get_throttled")
        try:
            bit = int(t.split("=")[1], 16)
            simdi = [m for b, m in KISMA_BITLERI.items() if bit & (1 << b)]
            once = [m for b, m in KISMA_BITLERI.items() if bit & (1 << (b + 16))]
            p["kisma_simdi"] = bool(simdi)
            p["kisma_metin"] = ("Şu an: " + ", ".join(simdi)) if simdi else (
                ("Açılıştan beri oldu: " + ", ".join(once)) if once else "Açılıştan beri kısma yok")
        except (IndexError, ValueError):
            p["kisma_simdi"], p["kisma_metin"] = False, "kısma durumu okunamadı"
        try:
            p["acik_sn"] = int(float(open("/proc/uptime").read().split()[0]))
        except (OSError, ValueError):
            p["acik_sn"] = None
        if p["cpu_c"] is not None:
            gecmis = (gecmis + [p["cpu_c"]])[-120:]
        durum["pi"] = p
        durum["pi_gecmis"] = gecmis
        time.sleep(2)


# 2026-11-29 takim: motor devri + Build HAT giris gerilimi arayuzde.
# Devir = konum (derece) degisimi / sure; Motor.get() portun surekli akan verisini bekler, komut yazmaz.
# Vin = XL4016 8 V hatti (bataryayi gostermez). Resmi aralik 8 V +-%10 -> 7,2-8,8 V.
MOTOR_ADLARI = ("sag_on", "sag_arka", "sol_on", "sol_arka")  # Robot.m sirasi: C, A, D, B


def _vin_oku(zaman_asimi=3.0):
    """Build HAT Vin, zaman asimli (buildhat Hat.get_vin() ile ayni istek; cevap gelmezse None).
    Zaman asiminda future listede KALIR: cevap gec gelirse okuyucu onu pop() eder. Silmek okuyucuyu olduruyordu
    (2026-12-08 kart: serinterface 408 vinftr.pop() IndexError -> enkoder paketleri durdu). 3'ten fazla cevapsiz
    istek birikmisse yenisi gonderilmez."""
    from concurrent.futures import Future, TimeoutError as _ZamanAsimi
    from buildhat.devices import Device
    seri = Device._instance
    if len(seri.vinftr) >= 3:
        return None
    ftr = Future()
    seri.vinftr.append(ftr)
    seri.write(b"vin\r")
    try:
        return round(float(ftr.result(timeout=zaman_asimi)), 2)
    except _ZamanAsimi:
        return None


def motor_saglik_dongusu(robot):
    """O1: GeekServo'da enkoder yok -> devir olculemez; yalniz PCA9685 adimlari.
    Build HAT (RobotBH): enkoderden teker rpm (robot ileri yonunde) + Vin + yaw."""
    if isinstance(robot, RobotPi):
        # 2026-12-08 takim "5v girisi motor deviri neden yazmiyor": hat.get_vin() cevabi zaman asimsiz bekliyordu;
        # 4 motor 100 Hz akarken "x.xx V" satiri kaybolunca dongu ilk turdan sonra sonsuza kadar takiliyordu
        # (kayit 20261208_105137: Vin 21 dk boyunca 8,06 sabit, panelde devir/Vin "-"). Devir artik enkoder
        # akisindan (Odometri/MotorAkisi, 100 Hz callback), Vin ayri is parcaciginda 3 sn zaman asimiyla; cevap yoksa son deger kalir.
        onceki = None
        vin_son = {"v": getattr(robot, "vin0", None), "t": getattr(robot, "vin0_t", 0.0) if getattr(robot, "vin0", None) else 0.0}

        def vin_dongusu():                       # ayri is parcacigi: Vin cevabi gec gelse de devir dongusu beklemez
            while True:
                try:
                    v = _vin_oku()
                except Exception:
                    v = None
                if v is not None:
                    vin_son["v"], vin_son["t"] = v, time.time()
                time.sleep(2.0)
        threading.Thread(target=vin_dongusu, daemon=True).start()
        while True:
            try:
                t = time.monotonic()
                if robot.odo is not None:
                    rpm = {ad: round(a.oku()[1]) for ad, a in zip(MOTOR_ADLARI, robot.odo.akis)}
                else:
                    konum = [m.get_position() for m in robot.m]
                    if onceki is not None:
                        dt = t - onceki[0]
                        rpm = {ad: round((k - k0) / 360 / dt * 60) for ad, k, k0 in zip(MOTOR_ADLARI, konum, onceki[1])}
                    else:
                        rpm = {ad: 0 for ad in MOTOR_ADLARI}
                    onceki = (t, konum)
                vin, vin_t = vin_son["v"], vin_son["t"]
                durum["motorlar"] = {"rpm": rpm, "vin": vin, "vin_yas_s": round(time.time() - vin_t, 1) if vin_t else None,
                                     "zaman": time.time()}
            except Exception as e:
                durum["motorlar"] = {"hata": str(e)[:80], "zaman": time.time()}
                onceki = None
            time.sleep(0.5)
    if isinstance(robot, RobotBH):
        while True:
            d = robot.durum()
            if not d:
                time.sleep(0.5)
                continue
            # sayfa Pi isaretini bekler (sol = ileri icin -) ve sol tarafi kendisi cevirir
            durum["motorlar"] = {"rpm": {ad: (-d[ad] if ad.startswith("sol") else d[ad]) for ad in MOTOR_ADLARI},
                                 "vin": d["vin"],
                                 "yaw": d["yaw"], "olay": d["olay"], "teshis": d["teshis"], "zaman": time.time()}
            time.sleep(0.5)
    while True:
        durum["motorlar"] = {"rpm": None, "vin": None, "adim": robot.pca.adimlar(), "zaman": time.time()}
        time.sleep(0.5)


def _pi_motor_saglik_dongusu(robot):
    from buildhat import Hat
    try:
        hat = Hat()
    except Exception:
        hat = None
    onceki = None
    while True:
        try:
            t = time.monotonic()
            konum = [m.get_position() for m in robot.m]
            if onceki is not None:
                dt = t - onceki[0]
                rpm = {ad: round((k - k0) / 360 / dt * 60) for ad, k, k0 in zip(MOTOR_ADLARI, konum, onceki[1])}
            else:
                rpm = {ad: 0 for ad in MOTOR_ADLARI}
            onceki = (t, konum)
            vin = None
            if hat is not None:
                try:
                    vin = round(float(hat.get_vin()), 2)
                except Exception:
                    vin = None
            durum["motorlar"] = {"rpm": rpm, "vin": vin, "zaman": time.time()}
        except Exception as e:
            durum["motorlar"] = {"hata": str(e)[:80], "zaman": time.time()}
            onceki = None
        time.sleep(0.5)


class Isleyici(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _yaz(self, tur, b):
        self.send_response(200)
        self.send_header("Content-Type", tur)
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        if self.path != "/komut":
            return self.send_error(404)
        try:
            v = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            mod = v.get("mod") if v.get("mod") in ("DUR", "ELLE", "OTONOM") else "DUR"
            t_ = str(v.get("tus") or "")   # 2026-12-07: birden cok tus ("wa", "we" ...), yalniz wasdqe
            tus = t_ if len(t_) <= 4 and all(c in "wasdqe" for c in t_) else ""
            if "hiz_otonom" in v or "hiz_elle" in v:
                with komut_kilit:
                    for a in ("hiz_otonom", "hiz_elle"):
                        if a in v:
                            komut[a] = int(max(HIZ_SINIR[0], min(HIZ_SINIR[1], int(v[a]))))
                return self._yaz("application/json", b"{}")
            if v.get("model_degis"):
                with komut_kilit:
                    komut["model"] = (komut["model"] + 1) % len(MODELLER)
                return self._yaz("application/json", b"{}")
            if v.get("tablo_degis"):
                with komut_kilit:
                    komut["tablo"] = (komut.get("tablo", 5) + 8) % 9  # 2026-12-14: 8 = O1 kalibre, 8 -> 7 -> ... -> 0 -> 8. 2026-12-09: 7 = O1 CM3W olculen. O1: 7 -> 6 -> 5 -> 4 -> 3 -> 2 -> 1 -> 0 -> 6 (2026-12-09: 6 = CM3W 13,5)
                    durum["tablo"] = TABLO_ADLARI[komut["tablo"]]
                return self._yaz("application/json", b"{}")
            if v.get("kill"):
                with komut_kilit:
                    komut.update(mod="DUR", tus="", son_isaret=time.monotonic())
                robot.kill()
                durum["uyari"] = "KILL: motor sinyali kesildi (W/A/S/D veya O ile devam)"
                return self._yaz("application/json", b"{}")
            if v.get("gorunum_degis"):
                with komut_kilit:
                    komut["gorunum"] = "BINDIR" if komut.get("gorunum") == "MASKE" else "MASKE"
                    durum["gorunum"] = komut["gorunum"]
                return self._yaz("application/json", b"{}")
            if v.get("surus_degis"):             # 2026-12-10 takim: PANEL <-> MECANUM (Pi surus kurallari)
                with komut_kilit:
                    i = SURUS_SECENEK.index(komut.get("surus", "PANEL"))
                    komut["surus"] = durum["surus"] = SURUS_SECENEK[(i + 1) % len(SURUS_SECENEK)]
                return self._yaz("application/json", b"{}")
            if "dogrusal" in v:                  # 2026-12-07 takim: motor dogrusallastirma ac/kapa
                with komut_kilit:
                    komut["dogrusal"] = bool(v["dogrusal"])
                    durum["dogrusal"] = komut["dogrusal"]
                return self._yaz("application/json", b"{}")
            if "kararli" in v:                   # 2026-12-07 takim: gelip giden piksel filtresi ac/kapa
                with komut_kilit:
                    komut["kararli_kare"] = 2 if v["kararli"] else 1
                    durum["kararli"] = komut["kararli_kare"] > 1
                return self._yaz("application/json", b"{}")
            if "bakis_satir" in v:               # 2026-12-14
                with komut_kilit:
                    komut["bakis_satir"] = durum["bakis_satir"] = int(max(BAKIS_SINIR[0], min(BAKIS_SINIR[1], int(v["bakis_satir"]))))
                return self._yaz("application/json", b"{}")
            if "sari_tur_ag" in v:               # 2026-12-07 takim: sari noktada turuncu agirligi, 0..1
                with komut_kilit:
                    komut["sari_tur_ag"] = round(max(0.0, min(1.0, float(v["sari_tur_ag"]))), 2)
                    durum["sari_tur_ag"] = komut["sari_tur_ag"]
                return self._yaz("application/json", b"{}")
            if v.get("video_degis"):             # 2026-12-17 KAYIT tusu
                video_degis()
                return self._yaz("application/json", b"{}")
            if v.get("sayac_sifirla"):           # 2026-12-16 otonom sayaci
                durum["otonom_sn"] = 0.0
                return self._yaz("application/json", b"{}")
            if v.get("park_degis"):              # 2026-12-13
                with komut_kilit:
                    komut["park"] = not komut.get("park") and getattr(robot, "odo", None) is not None
                    durum["park"], durum["park_son"] = komut["park"], ""      # sollama_tam durur: B yeniden acilinca beklemesin
                    _park.sifirla()
                return self._yaz("application/json", b"{}")
            if v.get("duzelt_degis"):            # 2026-12-14 J: gecikme duzeltmesi ac/kapa
                with komut_kilit:
                    komut["gecikme_duzelt"] = durum["gecikme_duzelt"] = not komut.get("gecikme_duzelt", GECIKME_DUZELT)
                return self._yaz("application/json", b"{}")
            if v.get("sollama_degis"):           # 2026-12-07
                with komut_kilit:
                    komut["sollama"] = not komut.get("sollama") and getattr(robot, "odo", None) is not None
                    durum["sollama"] = komut["sollama"]
                    if not komut["sollama"]:
                        durum["sollama_durum"] = "" if getattr(robot, "odo", None) else "odometri yok"
                return self._yaz("application/json", b"{}")
            if v.get("isaret"):
                with komut_kilit:
                    komut["isaret_say"] += 1
                    durum["isaret_say"] = komut["isaret_say"]
                return self._yaz("application/json", b"{}")
        except Exception:
            mod, tus = "DUR", ""
        with komut_kilit:
            if (mod, tus) != (komut.get("mod"), komut.get("tus")):
                komut["t_http"] = time.monotonic()      # 2026-12-05 gecikme olcumu
            # 2026-12-13: program kendisi DUR dediyse (park bitti, sollama iptal) sayfanin tekrarladigi OTONOM sayilmaz;
            # sayfa DUR/ELLE yollayinca (ESC, tus ya da kilidi gorunce kendisi) kilit acilir, sonra O yine calisir.
            if komut.get("otonom_kilit"):
                if mod == "OTONOM":
                    mod, tus = "DUR", ""
                else:
                    komut["otonom_kilit"] = durum["otonom_kilit"] = False
            if mod != "OTONOM":   # DUR/ELLE -> sonraki O yine yesil bekler. Wi-Fi kopmasi buraya girmez: pist ortasinda isik beklenmez
                komut["yesil_gecti"] = False
            komut.update(mod=mod, tus=tus, son_isaret=time.monotonic())
        self._yaz("application/json", b"{}")

    def do_GET(self):
        if self.path == "/":
            self._yaz("text/html; charset=utf-8", SAYFA.encode())
        elif self.path == "/durum":
            self._yaz("application/json", json.dumps(durum, ensure_ascii=False).encode())
        elif self.path == "/akis":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
            self.end_headers()
            try:
                while True:
                    with kilit:
                        kilit.wait(2)
                        j = son_jpeg
                    if j:
                        self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)


if __name__ == "__main__":
    durum["tablo"] = TABLO_ADLARI[komut.get("tablo", 5)]
    komut["surus"] = durum["surus"] = "PANEL"   # 2026-12-10: P ile MECANUM (Pi surusu)
    komut["sari_tur_ag"] = durum["sari_tur_ag"] = SARI_TURUNCU_AGIRLIK  # 2026-12-07
    komut["bakis_satir"] = durum["bakis_satir"] = ILERI_BAKIS_SATIR     # 2026-12-14
    komut["kararli_kare"] = KARARLI_KARE; durum["kararli"] = KARARLI_KARE > 1
    komut["dogrusal"] = DOGRUSAL; durum["dogrusal"] = DOGRUSAL
    komut["gorunum"] = durum["gorunum"] = "MASKE"  # 2026-12-03 takim maskeyi gormek istedi
    threading.Thread(target=pi_saglik_dongusu, daemon=True).start()
    threading.Thread(target=kamera_dongusu, daemon=True).start()
    threading.Thread(target=cizim_dongusu, daemon=True).start()  # O1
    _m = os.environ.get("MOTOR", "pi")  # 2026-12-05: pi = Pi kodu (dogrudan pwm, varsayilan), pid = enkoderli servis, pca = eski
    robot = Robot() if _m == "pca" else RobotBH() if _m == "pid" else RobotPi()
    robot.dur()
    durum["motor"] = "hazır"
    threading.Thread(target=surus_dongusu, args=(robot,), daemon=True).start()
    threading.Thread(target=motor_saglik_dongusu, args=(robot,), daemon=True).start()
    import signal

    def kapat(*_):
        try:                            # 2026-12-05: motor hatasi TIDL birakmayi engellemesin
            robot.dur()
            if hasattr(robot, "kapat"):
                robot.kapat()           # Build HAT: 4x pwm(0) fren (HAT son komutu surdurur)
        except Exception as e:
            print(f"kapanis: motor hatasi {e}", flush=True)
        print("kapanis: 965 gonderildi", flush=True)
        if video["acik"]:               # 2026-12-17: acik video kaydini kapat
            video_degis()
        CIKIS.set()
        print("kapanis: TIDL birakildi" if CIKIS_TAMAM.wait(15) else "kapanis: UYARI TIDL 15 sn'de birakilmadi", flush=True)
        os._exit(0)

    signal.signal(signal.SIGTERM, kapat)
    signal.signal(signal.SIGINT, kapat)
    print(f"http://127.0.0.1:{PORT}", flush=True)
    try:
        ThreadingHTTPServer((os.environ.get("SUNUCU_ADRES") or "127.0.0.1", PORT), Isleyici).serve_forever()  # 2026-12-02 takim: tunelsiz erisim
    finally:
        robot.dur()
