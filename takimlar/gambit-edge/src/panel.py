#!/usr/bin/env python3
"""Kartta çalışan web paneli: canlı görüntü, köşe kalibrasyonu, 64 karenin model tahmini.

Tarayıcıdan http://<kart>:8080 açılır. Panelden:
  - köşeler görüntüye tıklanarak (a8, h8, h1, a1 sırasıyla) ya da boş tahtada otomatik bulunur,
  - beklenen pozisyon (FEN) yazılırsa her karenin doğru/yanlış okunduğu gösterilir,
  - "Kaydet" o anki fotoğrafı ve FEN'i ~/veri/kamera/<oturum>/ altına yazar (test/eğitim verisi),
  - rehberli toplama: panel her adımda 2-3 taşın nereye konacağını düzeltilmiş tahtada mavi okla
    gösterir. Tahtadaki boş/dolu ve renk dağılımı hedefle aynı olup 1 sn öyle kalınca fotoğraf
    kendiliğinden çekilir (bip)
    ve hedef FEN ile etiketlenir. Taş türünü model henüz iyi ayırmadığı için tür kontrol edilmez.

TIDL için root gerekir:  sudo python3 src/panel.py --kamera hikrobot
(/opt/t3-edgeai-env kendiliğinden yüklenir; "sudo su; source ..." gerekmez.)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ORTAM = Path("/opt/t3-edgeai-env")


def edgeai_ortamini_yukle():
    """sudo ortam değişkenlerini sildiği için /opt/t3-edgeai-env'i yükleyip süreci yeniden başlatır."""
    if os.environ.get("PANEL_ORTAM") or not ORTAM.exists():
        return
    try:
        cikti = subprocess.run(["bash", "-c", 'source "$1" >/dev/null 2>&1 && env -0', "bash", str(ORTAM)],
                               capture_output=True, check=True).stdout
    except subprocess.CalledProcessError:
        return
    ortam = dict(os.environ)
    for satir in cikti.split(b"\0"):
        if b"=" in satir:
            a, d = satir.split(b"=", 1)
            ortam[os.fsdecode(a)] = os.fsdecode(d)
    ortam["PANEL_ORTAM"] = "1"
    os.execve(sys.executable, [sys.executable, *sys.argv], ortam)


edgeai_ortamini_yukle()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kamera  # noqa: E402
import tahta  # noqa: E402
from model import KareSiniflandirici  # noqa: E402

BASLANGIC = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
KAYIT = Path(os.environ.get("SUDO_USER") and f"/home/{os.environ['SUDO_USER']}" or str(Path.home())) / "veri" / "kamera"


class Durum:
    def __init__(self):
        self.kilit = threading.Lock()
        self.goruntu = None          # son kamera karesi (BGR)
        self.goruntu_zaman = 0.0
        self.koseler = None          # a8,h8,h1,a1
        self.tahminler = None        # 64 sınıf adı
        self.guven = None            # 64 olasılık
        self.olasilik = None         # 64x13 olasılık matrisi (oyun için)
        self.duz = None              # düzeltilmiş tahta görüntüsü
        self.sure_ms = 0.0
        self.beklenen = BASLANGIC
        self.mesaj = ""
        self.kayit_sayisi = 0


D = Durum()

SEMBOL_AD = {"P": "piyon", "N": "at", "B": "fil", "R": "kale", "Q": "vezir", "K": "şah"}
# Türkçe ek: rakamın okunuşuna göre ('den/'ten, 'e/'ye/'ya)
EK_DEN = {"1": "'den", "2": "'den", "3": "'ten", "4": "'ten", "5": "'ten", "6": "'dan", "7": "'den", "8": "'den"}
EK_E = {"1": "'e", "2": "'ye", "3": "'e", "4": "'e", "5": "'e", "6": "'ya", "7": "'ye", "8": "'e"}


def renk_deseni(etiketler) -> list[str]:
    return ["bos" if e == "bos" else e.split("_")[0] for e in etiketler]


def tahtadan_fen(t: dict[str, str]) -> str:
    return tahta.etiketlerden_fen([tahta.SEMBOL_SINIF.get(t.get(tahta.kare_adi(i), ""), "bos") for i in range(64)])


def dizi_uret(adim_sayisi: int, tohum: int, baslangic: str = BASLANGIC) -> list[dict]:
    """Başlangıç dizilişinden her adımda 2-3 taşı rastgele boş karelere taşıyan dizi.

    Satranç kuralı aranmaz: amaç her taş türünü tahtanın farklı yerlerinde, açık ve koyu
    karelerde görmektir. Piyon dışındaki taşlar (modelin zorlandığı türler) daha sık seçilir.
    """
    import random
    rng = random.Random(tohum)
    t = tahta.fen_tahta(baslangic)
    dizi = [{"fen": tahtadan_fen(t), "hamleler": [], "talimat": "Başlangıç dizilişini kur."}]
    hareket = {k: 0 for k in t}  # karedeki taş kaç kez taşındı (taşla birlikte taşınır)
    temel = {"P": 1, "N": 4, "B": 4, "R": 4, "Q": 10, "K": 10}  # vezir/şah tek: daha sık
    kare_rengi = lambda k: (ord(k[0]) + int(k[1])) % 2  # noqa: E731
    for _ in range(adim_sayisi - 1):
        kareler = list(t)
        agirlik = [temel[t[k].upper()] / (1 + hareket[k]) ** 2 for k in kareler]
        secilen = []
        for _ in range(rng.choice((2, 3))):
            k = rng.choices(kareler, agirlik)[0]
            if k not in secilen:
                secilen.append(k)
        hamleler, yazilar = [], []
        for k in secilen:
            bos = [tahta.kare_adi(i) for i in range(64) if tahta.kare_adi(i) not in t]
            karsi = [b for b in bos if kare_rengi(b) != kare_rengi(k)]
            hedef = rng.choice(karsi if karsi and rng.random() < 0.8 else bos)  # çoğunlukla öbür renk kare
            sembol = t.pop(k)
            t[hedef] = sembol
            hareket[hedef] = hareket.pop(k) + 1
            renk = "Beyaz" if sembol.isupper() else "Siyah"
            hamleler.append([k, hedef])
            yazilar.append(f"{renk} {SEMBOL_AD[sembol.upper()]}, {k}{EK_DEN[k[1]]} {hedef}{EK_E[hedef[1]]}.")
        dizi.append({"fen": tahtadan_fen(t), "hamleler": hamleler, "talimat": " ".join(yazilar)})
    return dizi


class Toplama:
    def __init__(self):
        self.aktif = False
        self.dizi: list[dict] = []
        self.adim = 0
        self.klasor: Path | None = None
        self.eslesme = 0.0        # desenin hedefe uymaya başladığı an (0: uymuyor)
        self.uymuyor = 0.0        # desenin hedefe uymamaya başladığı an
        self.kayit_no = 0         # her kayıtta artar (tarayıcı ses için izler)
        self.duraklat = False


T = Toplama()
BEKLEME_SN = 1.0  # desen hedefe bu kadar süre uyunca çek (el çekilsin, taşlar otursun)


def kamera_dongusu(kaynak: str):
    cap = kamera.kamera_ac(kaynak)
    while True:
        ok, img = cap.read()
        if ok:
            with D.kilit:
                D.goruntu, D.goruntu_zaman = img, time.time()
        else:
            time.sleep(0.05)


def model_dongusu(model: KareSiniflandirici):
    while True:
        with D.kilit:
            img, koseler = D.goruntu, D.koseler
        if img is None or koseler is None:
            time.sleep(0.1)
            continue
        duz = tahta.duzlestir(img, koseler)
        kesitler = tahta.kare_kesitleri(duz)
        t0 = time.perf_counter()
        p = model.olasiliklar(kesitler)
        sure = (time.perf_counter() - t0) * 1000
        tahmin = [tahta.SINIFLAR[i] for i in p.argmax(1)]
        with D.kilit:
            D.duz = duz
            D.tahminler = tahmin
            D.guven = p.max(1).tolist()
            D.olasilik = p
            D.sure_ms = sure
        if O.aktif:
            try:
                oyun_adim(p)
            except Exception as e:  # oyun hatası paneli düşürmesin
                O.mesaj = [f"Oyun hatası: {e}"]
        if T.aktif and not T.duraklat and T.adim < len(T.dizi):
            hedef = tahta.fen_etiketleri(T.dizi[T.adim]["fen"])
            if renk_deseni(hedef) == renk_deseni(tahmin):
                T.uymuyor = 0.0
                if not T.eslesme:
                    T.eslesme = time.time()
                elif time.time() - T.eslesme >= BEKLEME_SN:
                    toplama_kaydet(img, koseler)
            else:
                T.eslesme = 0.0
                if not T.uymuyor:
                    T.uymuyor = time.time()
        time.sleep(0.05)


def toplama_kaydet(img, koseler):
    adim = T.dizi[T.adim]
    ad = f"adim-{T.adim:03d}"
    cv2.imwrite(str(T.klasor / f"{ad}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (T.klasor / f"{ad}.json").write_text(json.dumps(
        {"fen": adim["fen"], "koseler": np.asarray(koseler).tolist(), "sira": "a8,h8,h1,a1"}, indent=1))
    sahiplik(T.klasor / f"{ad}.jpg", T.klasor / f"{ad}.json")
    T.adim += 1
    T.eslesme = 0
    T.kayit_no += 1
    if T.adim >= len(T.dizi):
        T.aktif = False
    with D.kilit:
        D.kayit_sayisi += 1
        if T.adim < len(T.dizi):
            D.beklenen = T.dizi[T.adim]["fen"]


def sahiplik(*yollar):
    """sudo ile çalışırken dosyalar root'a değil asıl kullanıcıya ait olsun."""
    if os.environ.get("SUDO_UID"):
        for f in yollar:
            os.chown(f, int(os.environ["SUDO_UID"]), int(os.environ["SUDO_GID"]))


def toplama_basla(adim_sayisi: int, tohum: int) -> str:
    oturum = KAYIT / time.strftime("toplama-%Y%m%d-%H%M%S")
    oturum.mkdir(parents=True, exist_ok=True)
    sahiplik(oturum.parent, oturum)
    T.dizi = dizi_uret(adim_sayisi, tohum)
    (oturum / "dizi.json").write_text(json.dumps({"tohum": tohum, "dizi": T.dizi}, ensure_ascii=False, indent=1))
    sahiplik(oturum / "dizi.json")
    T.klasor, T.adim, T.eslesme, T.aktif, T.duraklat = oturum, 0, 0, True, False
    with D.kilit:
        D.beklenen = T.dizi[0]["fen"]
    return f"Toplama başladı: {adim_sayisi} adım, {oturum}"


def toplama_surdur():
    """Yeniden başlayınca yarım kalan son toplama oturumunu duraklatılmış olarak sürdürür."""
    oturumlar = sorted(KAYIT.glob("toplama-*/dizi.json"))
    if not oturumlar:
        return
    klasor = oturumlar[-1].parent
    dizi = json.loads((klasor / "dizi.json").read_text())["dizi"]
    adim = len(list(klasor.glob("adim-*.jpg")))
    if adim >= len(dizi):
        return
    T.dizi, T.klasor, T.adim, T.eslesme, T.aktif, T.duraklat = dizi, klasor, adim, 0, True, True
    D.beklenen = dizi[adim]["fen"]
    print(f"Toplama sürdürülüyor: {klasor.name}, adım {adim + 1}/{len(dizi)} (duraklatıldı)", flush=True)


def canli_jpg(genislik=1024) -> bytes:
    with D.kilit:
        img, koseler = D.goruntu, D.koseler
    if img is None:
        img = np.zeros((600, 1024, 3), np.uint8)
    img = img.copy()
    if koseler is not None:
        p = np.int32(koseler)
        cv2.polylines(img, [p], True, (0, 255, 0), 3)
        for ad, (x, y) in zip(("a8", "h8", "h1", "a1"), p):
            cv2.circle(img, (int(x), int(y)), 10, (0, 0, 255), -1)
            cv2.putText(img, ad, (int(x) + 12, int(y) - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    o = genislik / img.shape[1]
    img = cv2.resize(img, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def duz_jpg(toplama_kipi: bool = False, sade: bool = False) -> bytes:
    with D.kilit:
        duz, tah, beklenen = D.duz, D.tahminler, D.beklenen
    if duz is None:
        duz = np.zeros((512, 512, 3), np.uint8)
    img = duz.copy()
    if sade:
        tah = None
    if tah is not None and toplama_kipi:
        n = img.shape[0]
        k = tahta.KENAR * tahta.KARE_PX
        kare = (n - 2 * k) / 8
        try:
            dd, tt = renk_deseni(tahta.fen_etiketleri(beklenen)), renk_deseni(tah)
        except Exception:
            dd = tt = []
        for i in range(len(dd)):
            if dd[i] != tt[i]:
                r, c = divmod(i, 8)
                x0, y0 = int(k + c * kare), int(k + r * kare)
                cv2.rectangle(img, (x0 + 2, y0 + 2), (int(x0 + kare) - 2, int(y0 + kare) - 2), (0, 0, 255), 4)
    elif tah is not None:
        n = img.shape[0]
        k = tahta.KENAR * tahta.KARE_PX
        kare = (n - 2 * k) / 8
        try:
            dogru_etiket = tahta.fen_etiketleri(beklenen) if beklenen else None
        except Exception:
            dogru_etiket = None
        for i, s in enumerate(tah):
            r, c = divmod(i, 8)
            x0, y0 = int(k + c * kare), int(k + r * kare)
            if dogru_etiket is not None and dogru_etiket[i] != s:
                cv2.rectangle(img, (x0 + 2, y0 + 2), (int(x0 + kare) - 2, int(y0 + kare) - 2), (0, 0, 255), 3)
            sembol = tahta.SINIF_SEMBOL.get(s, "")
            if sembol:
                renk = (255, 255, 255) if sembol.isupper() else (0, 0, 0)
                kenar_renk = (0, 0, 0) if sembol.isupper() else (255, 255, 255)
                for kalin, rr in ((4, kenar_renk), (2, renk)):
                    cv2.putText(img, sembol, (x0 + 4, int(y0 + kare) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, rr, kalin)
    if T.aktif and not sade and T.adim < len(T.dizi):
        n = img.shape[0]
        k = tahta.KENAR * tahta.KARE_PX
        kare = (n - 2 * k) / 8

        def merkez(ad):
            return (int(k + ("abcdefgh".index(ad[0]) + 0.5) * kare), int(k + (8 - int(ad[1]) + 0.5) * kare))
        for kaynak, hedef in T.dizi[T.adim]["hamleler"]:
            a, b = merkez(kaynak), merkez(hedef)
            cv2.circle(img, a, int(kare * 0.42), (255, 140, 0), 3)
            cv2.rectangle(img, (b[0] - int(kare / 2) + 3, b[1] - int(kare / 2) + 3),
                          (b[0] + int(kare / 2) - 3, b[1] + int(kare / 2) - 3), (255, 140, 0), 4)
            cv2.arrowedLine(img, a, b, (255, 255, 255), 9, tipLength=0.08)
            cv2.arrowedLine(img, a, b, (255, 140, 0), 5, tipLength=0.08)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def bilgi() -> dict:
    with D.kilit:
        tah, guven, beklenen = D.tahminler, D.guven, D.beklenen
        d = {"saglayici": MODEL.saglayici, "sure_ms": round(D.sure_ms, 1), "kalibre": D.koseler is not None,
             "beklenen": beklenen, "mesaj": D.mesaj, "kayit_sayisi": D.kayit_sayisi,
             "kamera_yasi": round(time.time() - D.goruntu_zaman, 1) if D.goruntu_zaman else None}
    if T.dizi:
        d["toplama"] = {"aktif": T.aktif, "adim": T.adim, "toplam": len(T.dizi), "kayit_no": T.kayit_no,
                        "duraklat": T.duraklat,
                        "uymuyor_sn": round(time.time() - T.uymuyor, 1) if T.uymuyor else 0,
                        "kalan": round(max(0.0, BEKLEME_SN - (time.time() - T.eslesme)), 1) if T.eslesme else None,
                        "talimat": T.dizi[T.adim]["talimat"] if T.adim < len(T.dizi) else "Toplama bitti.",
                        "hamleler": T.dizi[T.adim]["hamleler"] if T.adim < len(T.dizi) else [],
                        "klasor": str(T.klasor)}
    if tah is not None:
        d["okunan_fen"] = tahta.etiketlerden_fen(tah)
        d["en_dusuk_guven"] = round(min(guven), 3)
        try:
            dogru = tahta.fen_etiketleri(beklenen)
            hata = [tahta.kare_adi(i) + f": {dogru[i]} -> {tah[i]}" for i in range(64) if dogru[i] != tah[i]]
            d["dogru"] = 64 - len(hata)
            d["hatalar"] = hata
            dd, tt = renk_deseni(dogru), renk_deseni(tah)
            d["desen_farki"] = [tahta.kare_adi(i) for i in range(64) if dd[i] != tt[i]]
        except Exception:
            pass
    return d


def kaydet() -> str:
    with D.kilit:
        img, koseler, beklenen = D.goruntu, D.koseler, D.beklenen
    if img is None or koseler is None:
        return "Kaydedilemedi: görüntü ya da kalibrasyon yok"
    oturum = KAYIT / time.strftime("%Y%m%d")
    oturum.mkdir(parents=True, exist_ok=True)
    ad = time.strftime("%H%M%S")
    cv2.imwrite(str(oturum / f"{ad}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (oturum / f"{ad}.json").write_text(json.dumps(
        {"fen": beklenen, "koseler": np.asarray(koseler).tolist(), "sira": "a8,h8,h1,a1"}, indent=1))
    if os.environ.get("SUDO_UID"):
        for f in [oturum.parent, oturum, oturum / f"{ad}.jpg", oturum / f"{ad}.json"]:
            os.chown(f, int(os.environ["SUDO_UID"]), int(os.environ["SUDO_GID"]))
    with D.kilit:
        D.kayit_sayisi += 1
    return f"Kaydedildi: {oturum / ad}.jpg"


SAYFA = """<!doctype html><html lang=tr><head><meta charset=utf-8><title>gambit-edge paneli</title>
<style>
body{background:#14161a;color:#e8e8e8;font-family:system-ui,sans-serif;margin:0;padding:12px}
h1{font-size:20px;margin:0 0 8px}.satir{display:flex;gap:12px;flex-wrap:wrap}
.kutu{background:#1e2127;border-radius:8px;padding:10px}
#canli{max-width:62vw;cursor:crosshair}#duz{width:30vw;max-width:520px}
button{background:#2f6fde;color:#fff;border:0;border-radius:6px;padding:8px 12px;margin:2px;cursor:pointer}
button.gri{background:#444}input{width:100%;padding:6px;background:#111;color:#eee;border:1px solid #444;border-radius:4px}
.buyuk{font-size:28px;font-weight:600}.iyi{color:#5fd068}.kotu{color:#ff6b6b}small{color:#999}
</style></head><body>
<h1>gambit-edge · kamera ve model paneli <a href="/toplama" style="font-size:15px;color:#7fb0ff;margin-left:12px">→ Veri toplama</a> <a href="/oyun" style="font-size:15px;color:#7fb0ff;margin-left:12px">→ Oyun</a></h1>
<div class=satir>
 <div class=kutu><img id=canli src="/canli.jpg"><br>
  <small id=ipucu></small><br>
  <button onclick="tiklamaBasla()">Köşeleri tıklayarak seç</button>
  <button class=gri onclick="komut('/otomatik')">Otomatik bul (boş tahta)</button>
 </div>
 <div class=kutu><img id=duz src="/duz.jpg"><br>
  <div class=buyuk id=skor>–</div>
  <div id=durum></div>
  <p><small>Beklenen pozisyon (FEN, yalnız taş dizilişi):</small>
  <input id=fen onchange="komut('/beklenen?fen='+encodeURIComponent(this.value))">
  <button class=gri onclick="fenAyarla('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR')">Başlangıç</button>
  <button class=gri onclick="fenAyarla('8/8/8/8/8/8/8/8')">Boş tahta</button>
  <button onclick="komut('/kaydet')">Kaydet (fotoğraf + FEN)</button></p>
  <div id=mesaj></div><div id=hatalar style="font-size:13px;color:#ff9b9b"></div>
 </div>
 <div class=kutu style="min-width:320px;max-width:420px">
  <div style="font-size:18px;font-weight:600">Rehberli veri toplama</div>
  <small>Her adımda 2-3 taşın yeri değişir: sağdaki tahtada mavi oklarla gösterilir. Taşları koyup
  elini çekince, boş/dolu ve renkler hedefle aynıysa 1 sn sonra fotoğraf çekilir ve bip sesi gelir.</small><br>
  Adım sayısı: <input id=adimsay value=30 style="width:60px">
  <button onclick="toplamaBasla()">Başlat</button>
  <button class=gri onclick="komut('/toplama/duraklat')">Duraklat / devam</button>
  <button class=gri onclick="komut('/toplama/atla')">Elle çek</button>
  <div id=adim class=buyuk style="margin-top:8px">–</div>
  <div id=talimat style="font-size:22px;line-height:1.35;margin:6px 0"></div>
  <div id=bekleme></div>
 </div>
</div>
<script>
let noktalar=null;const adlar=["a8","h8","h1","a1"];
function tiklamaBasla(){noktalar=[];ipucu()}
function ipucu(){document.getElementById('ipucu').textContent=noktalar&&noktalar.length<4?
 'Şimdi '+adlar[noktalar.length]+' köşesine tıkla (tahtanın dış köşesi, kareli alanın köşesi)':''}
document.getElementById('canli').onclick=e=>{if(!noktalar)return;const im=e.target,r=im.getBoundingClientRect();
 noktalar.push([(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height]);ipucu();
 if(noktalar.length==4){komut('/koseler?n='+encodeURIComponent(JSON.stringify(noktalar)));noktalar=null;ipucu()}}
function fenAyarla(f){document.getElementById('fen').value=f;komut('/beklenen?fen='+encodeURIComponent(f))}
let sonKayit=null;
function bip(){try{const c=new AudioContext(),o=c.createOscillator(),g=c.createGain();o.frequency.value=880;
 g.gain.value=0.2;o.connect(g);g.connect(c.destination);o.start();o.stop(c.currentTime+0.15)}catch(e){}}
function toplamaBasla(){bip();
 komut('/toplama/basla?n='+document.getElementById('adimsay').value)}
function komut(u){fetch(u).then(r=>r.text()).then(t=>document.getElementById('mesaj').textContent=t)}
let ilk=true;
setInterval(()=>{const t=Date.now();document.getElementById('canli').src='/canli.jpg?'+t;
 document.getElementById('duz').src='/duz.jpg?'+t;
 fetch('/bilgi').then(r=>r.json()).then(d=>{
  if(ilk){document.getElementById('fen').value=d.beklenen;ilk=false}
  const s=document.getElementById('skor');
  if(d.dogru!==undefined){s.textContent=d.dogru+' / 64 kare doğru';s.className='buyuk '+(d.dogru==64?'iyi':'kotu')}
  else s.textContent=d.kalibre?'okunuyor…':'Önce köşeleri seç';
  document.getElementById('durum').innerHTML='Hızlandırıcı: <b>'+d.saglayici+'</b> · 64 kare: <b>'+d.sure_ms+
   ' ms</b> · en düşük güven: '+(d.en_dusuk_guven??'–')+' · kayıt: '+d.kayit_sayisi+
   (d.kamera_yasi>2?' · <span class=kotu>kamera görüntüsü gelmiyor</span>':'');
  document.getElementById('hatalar').innerHTML=(d.hatalar||[]).join('<br>');
  const t=d.toplama;if(t){
   document.getElementById('adim').textContent='Adım '+Math.min(t.adim+1,t.toplam)+' / '+t.toplam+(t.duraklat?' (duraklatıldı)':'');
   document.getElementById('talimat').textContent=t.talimat;
   const fark=d.desen_farki||[];
   document.getElementById('bekleme').innerHTML=!t.aktif?'':fark.length?
    '<span class=kotu>Henüz uymayan kareler: '+fark.join(', ')+'</span>':
    '<span class=iyi>Uyuyor, elini çek: '+(t.kalan??'…')+' sn</span>';
   if(sonKayit!==null&&t.kayit_no!==sonKayit)bip();sonKayit=t.kayit_no;}
 })},500);
</script></body></html>"""

class Oyun:
    """Bilgisayara karşı oyun: okunan tahtadan geçerli hamle bulunur, Stockfish karşılık verir."""
    def __init__(self):
        self.aktif = False
        self.board = None
        self.motor = None
        self.renk = "beyaz"
        self.adaylar = []
        self.beklenen = None
        self.son_hamle = None
        self.mesaj = []
        self.uyum = None
        self.kararlilik = 3
        self.hazir = False        # fiziksel tahta oyunun pozisyonuyla eşleşti mi (başlangıçta beklenir)
        self.fark = []            # boş/dolu+renk deseninde oyunla uymayan kareler


O = Oyun()


def oyun_yeni(renk: str = "beyaz"):
    import chess
    from oyun import Motor
    if O.motor is None:
        O.motor = Motor(sure=0.5)
    O.board, O.renk = chess.Board(), renk
    O.adaylar, O.beklenen, O.son_hamle, O.hazir = [], None, None, False
    O.mesaj = ["Yeni oyun. Taşları başlangıç dizilişine koy; tahta eşleşince oyun başlar."]
    T.aktif = False  # toplama ile karışmasın
    O.aktif = True


def oyun_motor_oynasin():
    m = O.motor.hamle(O.board)
    O.beklenen = m
    O.mesaj = [f"Bilgisayar: {O.board.san(m)} — tahtada sen yap (oka bak)."]


def oyun_adim(p):
    import chess
    from oyun import hamle_bul, okunan_tahta_tutarli
    from oyun import tahta_etiketleri
    O.uyum = round(okunan_tahta_tutarli(O.board, p), 2)
    okunan = renk_deseni([tahta.SINIFLAR[i] for i in p.argmax(1)])

    def desen_farki(b):
        d = renk_deseni([tahta.SINIFLAR[i] for i in tahta_etiketleri(b)])
        return [tahta.kare_adi(i) for i in range(64) if d[i] != okunan[i]]
    O.fark = desen_farki(O.board)
    if not O.hazir:
        # Oyun, fiziksel tahta oyunun pozisyonuyla (boş/dolu + renk) art arda eşleşince başlar
        O.adaylar = (O.adaylar + [not O.fark])[-O.kararlilik:]
        if len(O.adaylar) == O.kararlilik and all(O.adaylar):
            O.hazir, O.adaylar = True, []
            if O.renk == "siyah" and O.board.turn == chess.WHITE and not O.board.move_stack:
                oyun_motor_oynasin()
            else:
                O.mesaj = ["Tahta hazır. Sıra sende: hamleni yap, elini çek."]
        return
    if O.board.is_game_over():
        return
    hamle, _ = hamle_bul(O.board, p)
    if hamle is not None:
        O.board.push(hamle)
        sonra = desen_farki(O.board)
        O.board.pop()
        if len(sonra) > 1:  # hamleden sonraki pozisyon tahtayla uyuşmuyor: uydurma hamle, kabul etme
            hamle = None
    O.adaylar = (O.adaylar + [hamle])[-O.kararlilik:]
    if hamle is None or len(O.adaylar) < O.kararlilik or any(h != hamle for h in O.adaylar):
        return
    O.adaylar = []
    benim = chess.WHITE if O.renk == "beyaz" else chess.BLACK
    san = O.board.san(hamle)
    beklenen = O.beklenen
    O.board.push(hamle)
    O.son_hamle = hamle
    if beklenen is not None:
        O.beklenen = None
        O.mesaj = [f"Bilgisayarın hamlesi tahtada: {san}. Sıra sende."] if hamle == beklenen else \
            [f"Beklenen {beklenen.uci()} idi, {san} okundu. Geri al'a basıp düzelt."]
    else:
        O.mesaj = [f"Senin hamlen okundu: {san}"]
    if O.board.is_game_over():
        O.mesaj.append(f"Oyun bitti: {O.board.result()}")
        return
    if O.board.turn != benim and O.beklenen is None:
        oyun_motor_oynasin()
        O.mesaj.insert(0, f"Senin hamlen okundu: {san}.")


def oyun_bilgi() -> dict:
    with D.kilit:
        tah, sure = D.tahminler, D.sure_ms
    d = {"aktif": O.aktif, "saglayici": MODEL.saglayici, "sure_ms": round(sure, 1),
         "okunan_fen": tahta.etiketlerden_fen(tah) if tah else None, "mesaj": O.mesaj, "uyum": O.uyum,
         "hazir": O.hazir, "fark": O.fark}
    if O.board is not None:
        import chess
        b = chess.Board()
        san = []
        for m in O.board.move_stack:
            san.append(b.san(m))
            b.push(m)
        d.update({"fen": O.board.board_fen(), "sira": "Beyaz" if O.board.turn else "Siyah", "hamleler": san,
                  "son": [chess.square_name(O.son_hamle.from_square), chess.square_name(O.son_hamle.to_square)]
                  if O.son_hamle else None,
                  "beklenen": [chess.square_name(O.beklenen.from_square), chess.square_name(O.beklenen.to_square)]
                  if O.beklenen else None, "renk": O.renk})
    return d


OYUN_SAYFA = """<!doctype html><html lang=tr><head><meta charset=utf-8><title>gambit-edge · oyun</title>
<meta name=viewport content="width=device-width,initial-scale=1">
<style>
body{background:#14161a;color:#e8e8e8;font-family:system-ui,sans-serif;margin:0;padding:16px}
h1{font-size:20px;margin:0 0 12px;color:#bbb}.ana{display:flex;gap:20px;flex-wrap:wrap;align-items:flex-start}
.kutu{display:flex;flex-direction:column;gap:6px}.etiket{font-size:14px;color:#999}
#duz{width:min(40vw,72vh);border-radius:8px}
.tahta{display:grid;grid-template-columns:repeat(8,1fr);aspect-ratio:1;border:3px solid #555;border-radius:4px}
#dijital{width:min(40vw,72vh)}#ham{width:200px}
.tahta div{display:flex;align-items:center;justify-content:center;position:relative;line-height:1}
#dijital div{font-size:min(4vw,7vh)}#ham div{font-size:19px}
.a{background:#dee3e6}.k{background:#8ca2ad}
.w{color:#fff;-webkit-text-stroke:1.5px #000}.b{color:#000;-webkit-text-stroke:1px #fff}
.son{box-shadow:inset 0 0 0 4px #f5d142}.fark{box-shadow:inset 0 0 0 4px #e5484d}.hedef{box-shadow:inset 0 0 0 5px #2f8cff}.kaynak{box-shadow:inset 0 0 0 4px #ff9a2f}
.yan{flex:1;min-width:260px;max-width:420px;display:flex;flex-direction:column;gap:12px}
#mesaj{font-size:24px;font-weight:600;line-height:1.35;min-height:64px}
#durum{font-size:15px;color:#aaa}#hamleler{font-family:monospace;font-size:17px;line-height:1.6;color:#ddd}
button{font-size:16px;background:#2f6fde;color:#fff;border:0;border-radius:8px;padding:10px 14px;cursor:pointer}
button.ikincil{background:#3a3d44}a{color:#7fb0ff}
</style></head><body>
<h1>gambit-edge · kamerayla okunan gerçek tahtada Stockfish'e karşı oyun</h1>
<div class=ana>
 <div class=kutu><div class=etiket>Kamera (perspektifi düzeltilmiş)</div><img id=duz src="/duz.jpg?mod=sade"></div>
 <div class=kutu><div class=etiket>Oyunun tahtası (mavi: bilgisayarın hamlesi, sarı: son hamle, kırmızı: tahtayla uymayan kare)</div><div id=dijital class=tahta></div></div>
 <div class=yan>
  <div id=mesaj>Oyun başlamadı.</div>
  <div style="display:flex;gap:8px;flex-wrap:wrap">
   <button onclick="komut('/oyun/yeni?renk=beyaz')">Yeni oyun (ben beyaz)</button>
   <button class=ikincil onclick="komut('/oyun/yeni?renk=siyah')">Yeni oyun (ben siyah)</button>
   <button class=ikincil onclick="komut('/oyun/geri')">Geri al</button>
  </div>
  <div id=durum></div>
  <div class=etiket>Hamleler</div><div id=hamleler>–</div>
  <div class=etiket>Modelin bu anki ham okuması (64 kare, kural uygulanmadan)</div><div id=ham class=tahta></div>
  <small style="color:#777"><a href="/">Ana panel</a> · <a href="/toplama">Veri toplama</a></small>
 </div>
</div>
<script>
const SEKIL={
P:'<path d="M15 37 L18.5 25 L26.5 25 L30 37 Z"/><path d="M16.5 25 h12 v-3.5 h-12 z"/><circle cx="22.5" cy="15" r="5.5"/>',
R:'<path d="M13 37 L15.5 19 L29.5 19 L32 37 Z"/><path d="M12 19 V10 h4.5 v3.5 h3.8 v-3.5 h4.4 v3.5 h3.8 v-3.5 h4.5 v9 Z"/>',
B:'<path d="M15.5 37 L19 27 L26 27 L29.5 37 Z"/><path d="M22.5 9.5 C16.5 13.5 15 20 17.5 27 H27.5 C30 20 28.5 13.5 22.5 9.5 Z"/><circle cx="22.5" cy="7.5" r="2.6"/><path class="ic" d="M25 14.5 L20.5 20" fill="none"/>',
N:'<path d="M14 37 C14 30 18 26.5 20.5 23 C17 23.5 13 24.5 11.5 21.5 C10.5 19 14 14 18 11.5 L18.5 7 L22 10 C30.5 10 34.5 17 33 37 Z"/><circle class="ic" cx="18.5" cy="15.5" r="1.3"/>',
Q:'<path d="M12.5 37 L10 15 L16.5 25 L16.5 12 L21 24 L22.5 10 L24 24 L28.5 12 L28.5 25 L35 15 L32.5 37 Z"/><circle cx="10" cy="13.5" r="2.2"/><circle cx="16.5" cy="10.5" r="2.2"/><circle cx="22.5" cy="8.5" r="2.2"/><circle cx="28.5" cy="10.5" r="2.2"/><circle cx="35" cy="13.5" r="2.2"/>',
K:'<path d="M14 37 C12 29 13 21.5 22.5 21.5 C32 21.5 33 29 31 37 Z"/><path d="M19 21.5 L20 16.5 h5 l1 5 z"/><path d="M21.2 5 h2.6 v3.2 h3.2 v2.6 h-3.2 v5 h-2.6 v-5 h-3.2 v-2.6 h3.2 z"/>'};
function TAS(ch){const b=ch==ch.toUpperCase();const f=b?'#fafafa':'#2a2a2a',ic=b?'#222':'#eee';
 return '<svg viewBox="0 0 45 45" style="width:86%;height:86%"><g fill="'+f+'" stroke="#111" stroke-width="1.5" stroke-linejoin="round">'+
 SEKIL[ch.toUpperCase()].split('class="ic"').join('stroke="'+ic+'" fill="'+ic+'"')+
 '<rect x="10.5" y="37" width="24" height="4" rx="1.5"/></g></svg>'}
const onceki={};
function ciz(id,fen,isaret){const anahtar=fen+JSON.stringify(isaret);if(onceki[id]==anahtar)return;onceki[id]=anahtar;
 let h='',r=0;for(const satir of fen.split('/')){let c=0;for(const ch of satir){if(ch>='1'&&ch<='8'){for(let i=0;i<+ch;i++){h+=kare(r,c,'');c++}}else{h+=kare(r,c,ch);c++}}r++}
 function kare(r,c,ch){const ad='abcdefgh'[c]+(8-r);let cls=(r+c)%2?'k':'a';if(isaret[ad])cls+=' '+isaret[ad];
  const t=ch?TAS(ch):'';return '<div class="'+cls+'">'+t+'</div>'}
 document.getElementById(id).innerHTML=h}
function bip(){try{const c=new AudioContext(),o=c.createOscillator(),g=c.createGain();o.frequency.value=660;
 g.gain.value=0.2;o.connect(g);g.connect(c.destination);o.start();o.stop(c.currentTime+0.12)}catch(e){}}
function komut(u){fetch(u).then(r=>r.text()).then(t=>{document.getElementById('mesaj').textContent=t})}
let sonSayi=null;
setInterval(()=>{document.getElementById('duz').src='/duz.jpg?mod=sade&'+Date.now();
 fetch('/oyun/bilgi').then(r=>r.json()).then(d=>{
  if(d.okunan_fen)ciz('ham',d.okunan_fen,{});
  document.getElementById('durum').innerHTML='Hızlandırıcı: <b>'+d.saglayici+'</b> · 64 kare: <b>'+d.sure_ms+' ms</b>'+
   (d.uyum!=null?' · okunan/oyun uyumu: '+d.uyum:'')+(d.sira?' · sıra: <b>'+d.sira+'</b>':'');
  if(!d.fen){return}
  const is={};if(!d.hazir)(d.fark||[]).forEach(k=>is[k]='fark');if(d.son){is[d.son[0]]='son';is[d.son[1]]='son'}if(d.beklenen){is[d.beklenen[0]]='kaynak';is[d.beklenen[1]]='hedef'}
  ciz('dijital',d.fen,is);
  document.getElementById('mesaj').textContent=d.mesaj.join(' ')+(!d.hazir&&d.fark&&d.fark.length?' Uymayan kareler (kırmızı): '+d.fark.join(', '):'');
  let h='';d.hamleler.forEach((m,i)=>{if(i%2==0)h+=(i/2+1)+'. ';h+=m+(i%2?'<br>':' ')});
  document.getElementById('hamleler').innerHTML=h||'–';
  if(sonSayi!==null&&d.hamleler.length!==sonSayi)bip();sonSayi=d.hamleler.length;
 })},400);
</script></body></html>"""


TOPLAMA_SAYFA = """<!doctype html><html lang=tr><head><meta charset=utf-8><title>gambit-edge · veri toplama</title>
<meta name=viewport content="width=device-width,initial-scale=1">
<style>
body{background:#14161a;color:#e8e8e8;font-family:system-ui,sans-serif;margin:0;padding:16px;display:flex;gap:20px;
 align-items:flex-start;flex-wrap:wrap}
#duz{width:min(62vw,92vh);border-radius:8px}
.yan{flex:1;min-width:300px;max-width:520px;display:flex;flex-direction:column;gap:14px}
#adim{font-size:20px;color:#aaa}#cubuk{height:8px;background:#2a2d33;border-radius:4px;overflow:hidden}
#dolu{height:100%;width:0;background:#2f6fde;transition:width .3s}
#talimat{font-size:30px;line-height:1.35;font-weight:600}
#durum{font-size:24px;padding:14px;border-radius:8px;background:#1e2127;text-align:center}
.iyi{color:#5fd068}.kotu{color:#ff8a6b}.gri{color:#999}
button{font-size:17px;background:#2f6fde;color:#fff;border:0;border-radius:8px;padding:12px 16px;cursor:pointer}
button.ikincil{background:#3a3d44}.tuslar{display:flex;gap:8px;flex-wrap:wrap}
#canli{width:100%;border-radius:6px;opacity:.85}small{color:#888}a{color:#7fb0ff}
#hedef{display:grid;grid-template-columns:repeat(8,1fr);width:100%;max-width:420px;aspect-ratio:1;border:3px solid #555;border-radius:4px}
#hedef div{display:flex;align-items:center;justify-content:center;font-size:clamp(20px,3.6vw,44px);position:relative;line-height:1}
#hedef .a{background:#dee3e6}#hedef .k{background:#8ca2ad}
#hedef .w{color:#fff;-webkit-text-stroke:1.5px #000}#hedef .b{color:#000;-webkit-text-stroke:1px #fff}
#hedef .yeni{outline:4px solid #2f8cff;outline-offset:-4px}#hedef .eski{outline:3px dashed #ff9a2f;outline-offset:-4px}
#hedef .ad{position:absolute;left:2px;bottom:1px;font-size:10px;color:#888;-webkit-text-stroke:0}
.baslik{font-size:15px;color:#aaa;margin-bottom:-8px}
</style></head><body>
<img id=duz src="/duz.jpg?mod=toplama">
<div class=yan>
 <div id=adim>Hazır</div>
 <div id=cubuk><div id=dolu></div></div>
 <div id=talimat>Başlangıç dizilişini kur, sonra Başlat'a bas.</div>
 <div id=durum class=gri>–</div>
 <div class=tuslar>
  <button id=basla onclick="basla()">Başlat (30 adım)</button>
  <button class=ikincil onclick="komut('/toplama/duraklat')">Duraklat / devam</button>
  <button class=ikincil onclick="komut('/toplama/atla')">Elle çek</button>
 </div>
 <small id=mesaj></small>
 <div class=baslik>Olması gereken pozisyon (mavi çerçeve: taşın gideceği kare, turuncu kesik: boşalacak kare)</div>
 <div id=hedef></div>
 <img id=canli src="/canli.jpg">
 <small>Oklar: halkadaki taşı oktaki kareye koy. Kırmızı çerçeve: henüz hedefe uymayan kare.
 <a href="/">Ana panel</a></small>
</div>
<script>
function bip(){try{const c=new AudioContext(),o=c.createOscillator(),g=c.createGain();o.frequency.value=880;
 g.gain.value=0.2;o.connect(g);g.connect(c.destination);o.start();o.stop(c.currentTime+0.15)}catch(e){}}
function komut(u){fetch(u).then(r=>r.text()).then(t=>document.getElementById('mesaj').textContent=t)}
function basla(){if(!confirm('Yeni toplama başlasın mı? (30 adım, başlangıç dizilişinden)'))return;bip();komut('/toplama/basla?n=30')}
const SEKIL={
P:'<path d="M15 37 L18.5 25 L26.5 25 L30 37 Z"/><path d="M16.5 25 h12 v-3.5 h-12 z"/><circle cx="22.5" cy="15" r="5.5"/>',
R:'<path d="M13 37 L15.5 19 L29.5 19 L32 37 Z"/><path d="M12 19 V10 h4.5 v3.5 h3.8 v-3.5 h4.4 v3.5 h3.8 v-3.5 h4.5 v9 Z"/>',
B:'<path d="M15.5 37 L19 27 L26 27 L29.5 37 Z"/><path d="M22.5 9.5 C16.5 13.5 15 20 17.5 27 H27.5 C30 20 28.5 13.5 22.5 9.5 Z"/><circle cx="22.5" cy="7.5" r="2.6"/><path class="ic" d="M25 14.5 L20.5 20" fill="none"/>',
N:'<path d="M14 37 C14 30 18 26.5 20.5 23 C17 23.5 13 24.5 11.5 21.5 C10.5 19 14 14 18 11.5 L18.5 7 L22 10 C30.5 10 34.5 17 33 37 Z"/><circle class="ic" cx="18.5" cy="15.5" r="1.3"/>',
Q:'<path d="M12.5 37 L10 15 L16.5 25 L16.5 12 L21 24 L22.5 10 L24 24 L28.5 12 L28.5 25 L35 15 L32.5 37 Z"/><circle cx="10" cy="13.5" r="2.2"/><circle cx="16.5" cy="10.5" r="2.2"/><circle cx="22.5" cy="8.5" r="2.2"/><circle cx="28.5" cy="10.5" r="2.2"/><circle cx="35" cy="13.5" r="2.2"/>',
K:'<path d="M14 37 C12 29 13 21.5 22.5 21.5 C32 21.5 33 29 31 37 Z"/><path d="M19 21.5 L20 16.5 h5 l1 5 z"/><path d="M21.2 5 h2.6 v3.2 h3.2 v2.6 h-3.2 v5 h-2.6 v-5 h-3.2 v-2.6 h3.2 z"/>'};
function TAS(ch){const b=ch==ch.toUpperCase();const f=b?'#fafafa':'#2a2a2a',ic=b?'#222':'#eee';
 return '<svg viewBox="0 0 45 45" style="width:86%;height:86%"><g fill="'+f+'" stroke="#111" stroke-width="1.5" stroke-linejoin="round">'+
 SEKIL[ch.toUpperCase()].split('class="ic"').join('stroke="'+ic+'" fill="'+ic+'"')+
 '<rect x="10.5" y="37" width="24" height="4" rx="1.5"/></g></svg>'}
let sonHedef='';
function hedefCiz(fen,hamleler){const anahtar=fen+JSON.stringify(hamleler);if(anahtar==sonHedef)return;sonHedef=anahtar;
 const yeni=new Set(hamleler.map(h=>h[1])),eski=new Set(hamleler.map(h=>h[0]));let h='';
 fen.split('/').forEach((satir,r)=>{let c=0;for(const ch of satir){if(/[0-9]/.test(ch)){for(let i=0;i<+ch;i++){h+=kare(r,c,'');c++}}else{h+=kare(r,c,ch);c++}}});
 function kare(r,c,ch){const ad='abcdefgh'[c]+(8-r);const cls=((r+c)%2?'k':'a')+(yeni.has(ad)?' yeni':eski.has(ad)?' eski':'');
  const t=ch?TAS(ch):'';
  return '<div class="'+cls+'">'+t+'<span class=ad>'+ad+'</span></div>'}
 document.getElementById('hedef').innerHTML=h}
let sonKayit=null,say=0;
setInterval(()=>{const z=Date.now();document.getElementById('duz').src='/duz.jpg?mod=toplama&'+z;
 if(++say%4==0)document.getElementById('canli').src='/canli.jpg?genislik=480&'+z;
 fetch('/bilgi').then(r=>r.json()).then(d=>{
  const t=d.toplama,du=document.getElementById('durum');
  document.getElementById('basla').style.display=(t&&t.aktif)?'none':'';
  if(d.kamera_yasi>2){du.className='kotu';du.textContent='Kamera görüntüsü gelmiyor';return}
  hedefCiz(d.beklenen,(t&&t.aktif)?t.hamleler:[]);
  if(!t){du.className='gri';du.textContent='Toplama başlamadı';return}
  document.getElementById('adim').textContent=t.aktif?('Adım '+(t.adim+1)+' / '+t.toplam+(t.duraklat?' · duraklatıldı':''))
   :('Bitti: '+t.adim+' / '+t.toplam+' fotoğraf');
  document.getElementById('dolu').style.width=(100*t.adim/t.toplam)+'%';
  document.getElementById('talimat').textContent=t.talimat;
  const fark=d.desen_farki||[];
  if(!t.aktif){du.className='iyi';du.textContent='Toplama tamamlandı'}
  else if(t.duraklat){du.className='gri';du.textContent='Duraklatıldı'}
  else if(fark.length){du.className='kotu';du.innerHTML='Uymayan kareler: '+fark.join(', ')+
   (t.uymuyor_sn>3?'<br><small style="color:#ffd27a">Taşlar doğru yerdeyse model yanılıyor olabilir: <b>Elle çek</b>&#39;e bas.</small>':'')}
  else{du.className='iyi';du.textContent='Uyuyor, elini çek… '+(t.kalan??'')+' sn'}
  if(sonKayit!==null&&t.kayit_no!==sonKayit)bip();sonKayit=t.kayit_no;
 })},500);
</script></body></html>"""


class Isleyici(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def gonder(self, govde: bytes, tur: str):
        self.send_response(200)
        self.send_header("Content-Type", tur)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(govde)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/canli.jpg":
            return self.gonder(canli_jpg(int(q.get("genislik", ["1024"])[0])), "image/jpeg")
        if u.path == "/duz.jpg":
            mod = q.get("mod", [""])[0]
            return self.gonder(duz_jpg(mod == "toplama", mod == "sade"), "image/jpeg")
        if u.path == "/oyun":
            return self.gonder(OYUN_SAYFA.encode(), "text/html; charset=utf-8")
        if u.path == "/oyun/bilgi":
            return self.gonder(json.dumps(oyun_bilgi(), ensure_ascii=False).encode(), "application/json")
        if u.path == "/oyun/yeni":
            try:
                oyun_yeni(q.get("renk", ["beyaz"])[0])
                return self.gonder("Yeni oyun başladı".encode(), "text/plain; charset=utf-8")
            except Exception as e:
                return self.gonder(f"Oyun başlatılamadı: {e}".encode(), "text/plain; charset=utf-8")
        if u.path == "/oyun/geri":
            if O.board is not None and O.board.move_stack:
                O.board.pop()
                O.beklenen, O.adaylar, O.son_hamle, O.hazir = None, [], None, False
                O.mesaj = ["Son hamle geri alındı. Tahtayı ekrandaki gibi düzelt; eşleşince devam eder."]
            return self.gonder("Geri alındı".encode(), "text/plain; charset=utf-8")
        if u.path == "/toplama":
            return self.gonder(TOPLAMA_SAYFA.encode(), "text/html; charset=utf-8")
        if u.path == "/bilgi":
            return self.gonder(json.dumps(bilgi(), ensure_ascii=False).encode(), "application/json")
        if u.path == "/koseler":
            with D.kilit:
                h, w = D.goruntu.shape[:2]
            n = np.float32(json.loads(q["n"][0])) * [w, h]
            with D.kilit:
                D.koseler = n
            kamera.kalibrasyon_yaz(n)
            return self.gonder("Köşeler kaydedildi".encode(), "text/plain; charset=utf-8")
        if u.path == "/otomatik":
            with D.kilit:
                img = D.goruntu
            k = kamera.otomatik_koseler(img) if img is not None else None
            if k is None:
                return self.gonder("Bulunamadı: tahta boş ve tamamı görünür olmalı".encode(), "text/plain; charset=utf-8")
            with D.kilit:
                D.koseler = np.float32(k)
            kamera.kalibrasyon_yaz(k)
            return self.gonder("Köşeler otomatik bulundu (beyaz taraf altta varsayıldı)".encode(),
                               "text/plain; charset=utf-8")
        if u.path == "/beklenen":
            with D.kilit:
                D.beklenen = q.get("fen", [""])[0].split(" ")[0]
            return self.gonder("Beklenen pozisyon ayarlandı".encode(), "text/plain; charset=utf-8")
        if u.path == "/toplama/basla":
            n = int(q.get("n", ["30"])[0])
            tohum = int(q.get("tohum", [str(int(time.time()))])[0])
            return self.gonder(toplama_basla(n, tohum).encode(), "text/plain; charset=utf-8")
        if u.path == "/toplama/duraklat":
            T.duraklat = not T.duraklat
            T.eslesme = 0
            return self.gonder(("Duraklatıldı" if T.duraklat else "Devam").encode(), "text/plain; charset=utf-8")
        if u.path == "/toplama/atla":
            if T.aktif and T.adim < len(T.dizi):
                with D.kilit:
                    img, koseler = D.goruntu, D.koseler
                toplama_kaydet(img, koseler)
            return self.gonder("Elle kaydedildi".encode(), "text/plain; charset=utf-8")
        if u.path == "/yeniden":
            self.gonder("Panel yeniden başlıyor".encode(), "text/plain; charset=utf-8")
            komut = " ".join(["sleep 3; exec", sys.executable, *map(repr, sys.argv)])
            subprocess.Popen(["bash", "-c", komut], start_new_session=True, cwd=os.getcwd(),
                             stdout=open(KAYIT.parent.parent / "panel.log", "a"), stderr=subprocess.STDOUT)
            threading.Timer(0.5, lambda: os._exit(0)).start()
            return
        if u.path == "/kaydet":
            return self.gonder(kaydet().encode(), "text/plain; charset=utf-8")
        return self.gonder(SAYFA.encode(), "text/html; charset=utf-8")


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--kamera", default="hikrobot")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    MODEL = KareSiniflandirici(cpu=a.cpu)
    print(f"Model: {MODEL.saglayici}", flush=True)
    if kamera.KALIBRASYON.exists():
        D.koseler = kamera.kalibrasyon_oku()
    toplama_surdur()
    threading.Thread(target=kamera_dongusu, args=(a.kamera,), daemon=True).start()
    threading.Thread(target=model_dongusu, args=(MODEL,), daemon=True).start()
    print(f"Panel: http://0.0.0.0:{a.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), Isleyici).serve_forever()


if __name__ == "__main__":
    main()
