"""Kendi veri setimiz için kamera ile görüntü toplama aracı (Windows ya da Linux; yalnız OpenCV + numpy).

Fikstürdeki kartın üstünde bir inceleme bölgesi (yeşil çerçeve) gösterilir. Tuşlarla sağlam ya da hatalı
(hata türüyle) görüntü kaydedilir; hatalı görüntüde hatalı bölge fareyle dikdörtgen çizerek işaretlenir
(test setinin piksel maskesi). Her kayıt kayit.csv'ye yazılır; tam kare saklanır, bölge koordinatları
kayıtta tutulur (bölge sonradan değiştirilebilir). Eğitim/test ayrımı kart numarasıyla yapılır:
kendi_hazirla.py test kartlarının hiçbir görüntüsünü eğitime koymaz.

Kullanım:
  python veri_topla.py --kamera 0 --cikti %USERPROFILE%\\t3-kamera\\veri --kart 1
  python veri_topla.py --kamera http://<telefon-ip>:8080/video --cikti ... --kart 1   (telefon IP Webcam akışı;
      pozlama/odak/beyaz dengesi telefon uygulamasında kilitlenir, 'c' tuşu bu modda işlevsiz)

Tuşlar (önizleme penceresinde):
  s            sağlam kaydet
  1..6         hatalı kaydet: 1 bukuk_pin 2 eksik_pin 3 yabanci_cisim 4 eksik_parca 5 hasar 6 diger
               -> maske ekranı: fareyle dikdörtgen(ler) çiz, Enter kaydet, Backspace son dikdörtgeni sil,
                  Esc maskesiz kaydet (sonra işaretlenir)
  n / p        sonraki / önceki kart numarası
  o            otomatik sağlam kayıt aç/kapa (her --aralik saniyede bir; kartı arada oynatın)
  w a z d      bölgeyi kaydır (büyük harf: 10 kat)     b / k (ya da + / -)   bölgeyi büyüt / küçült
  c            kamera ayar penceresi (Windows: pozlama, beyaz dengesi elle sabitlenir)
  u            son kaydı geri al
  q / Esc      çık
"""
import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HATA_TURLERI = {ord('1'): 'bukuk_pin', ord('2'): 'eksik_pin', ord('3'): 'yabanci_cisim',
                ord('4'): 'eksik_parca', ord('5'): 'hasar', ord('6'): 'diger'}
EN_BOY = 1404 / 1070          # VisA pcb1 görüntülerinin en/boy oranı (aynı geometriyle karşılaştırma için)
ALANLAR = ['dosya', 'zaman', 'oturum', 'kart', 'sinif', 'tur', 'x', 'y', 'g', 'h', 'maske',
           'keskinlik', 'parlaklik']


class AgKamerasi:
    """Telefondaki IP Webcam'in MJPEG akışını (http://<ip>:8080/video) arka planda okur, yalnız en son kareyi tutar.
    - Maske çizerken biriken eski kareler kayda karışmaz: 's'ye basıldığında o anki kare kaydedilir.
    - Akış koparsa (uygulama kapandı, Wi-Fi gitti) kendi kendine yeniden bağlanır.
    - Son kare BAYAT_SN'den eskiyse read() başarısız döner: donmuş kare asla kaydedilmez."""
    BAYAT_SN = 1.5

    def __init__(self, url):
        import threading
        self.url, self.jpeg, self.zaman, self.sayac, self.calisiyor = url, None, 0.0, 0, True
        self._cozulen_sayac, self._cozulen = -1, None
        self.kilit = threading.Lock()
        self.is_parcacigi = threading.Thread(target=self._oku, daemon=True)
        self.is_parcacigi.start()
        print(f'akışa bağlanılıyor: {url} (en fazla 30 sn)', flush=True)
        bitis = time.time() + 30
        while self.jpeg is None and time.time() < bitis:
            time.sleep(0.05)

    def _oku(self):
        import urllib.request
        while self.calisiyor:
            try:
                with urllib.request.urlopen(self.url, timeout=3) as yanit:
                    while self.calisiyor:
                        satir = yanit.readline()
                        if not satir:
                            break
                        if satir.lower().startswith(b'content-length:'):
                            uzunluk = int(satir.split(b':', 1)[1])
                            while yanit.readline().strip():     # kalan başlıklar, boş satıra kadar
                                pass
                            veri = yanit.read(uzunluk)
                            with self.kilit:
                                self.jpeg, self.zaman, self.sayac = veri, time.time(), self.sayac + 1
            except (OSError, ValueError):
                pass
            time.sleep(0.5)                                     # kopuk: kısa bekleyip yeniden bağlan

    def isOpened(self):
        return self.jpeg is not None

    def canli_mi(self):
        return self.jpeg is not None and time.time() - self.zaman < self.BAYAT_SN

    def read(self):
        with self.kilit:
            jpeg, sayac, canli = self.jpeg, self.sayac, self.canli_mi()
        if not canli:
            return False, None
        if sayac != self._cozulen_sayac:
            kare = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if kare is None:
                return False, None
            self._cozulen_sayac, self._cozulen = sayac, kare
        return True, self._cozulen.copy()

    def set(self, *_):
        return False

    def release(self):
        self.calisiyor = False
        self.is_parcacigi.join(timeout=4)


def png_yaz(yol, goruntu):
    """cv2.imwrite Windows'ta ASCII dışı yollarda (ör. 'Ömer') sessizce başarısız olur; bu yüzden kodlayıp yazıyoruz."""
    ok, veri = cv2.imencode('.png', goruntu)
    if not ok:
        raise RuntimeError(f'PNG kodlanamadı: {yol}')
    Path(yol).write_bytes(veri.tobytes())


def kamera_ac(tanim, genislik, yukseklik):
    if str(tanim).startswith(('http://', 'https://')):          # MJPEG (IP Webcam); rtsp için aşağıdaki FFMPEG yolu
        cap = AgKamerasi(str(tanim))
        if not cap.isOpened():
            sys.exit(f'ağ akışı açılamadı: {tanim} -- telefonda IP Webcam sunucusu çalışıyor mu? '
                     'Tarayıcıda telefonun adresi (ör. http://<ip>:8080) açılıyor mu?')
        return cap
    if str(tanim).isdigit():
        arka = cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_V4L2
        cap = cv2.VideoCapture(int(tanim), arka)
    else:
        cap = cv2.VideoCapture(str(tanim))      # video dosyası (deneme için)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
    if not cap.isOpened():
        sys.exit(f'kamera açılamadı: {tanim}')
    return cap


def kart_olcumu(kare):
    """Mavi PCB'nin (HC-SR04) uzun kenar boyu, eğim açısı (derece) ve merkezi (piksel).
    Kamera kayması/yakınlaşması ve kartın yerleşimi denetimi. Kart görünmüyorsa None."""
    k = cv2.resize(kare, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.int16)
    b, g, r = k[..., 0], k[..., 1], k[..., 2]
    maske = ((b > r + 35) & (b > g + 5) & (b > 60)).astype(np.uint8)
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, etiket, ist, _ = cv2.connectedComponentsWithStats(maske)
    buyukler = [i for i in range(1, n) if ist[i, cv2.CC_STAT_AREA] >= 30]    # sensörler kartı parçalara böler
    if not buyukler or sum(ist[i, cv2.CC_STAT_AREA] for i in buyukler) < 300:
        return None
    ys, xs = np.nonzero(np.isin(etiket, buyukler))
    (cx, cy), (w, h), aci = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    if w < h:
        w, h, aci = h, w, aci - 90
    if aci > 45:
        aci -= 90
    elif aci < -45:
        aci += 90
    return float(w) * 4, float(aci), (float(cx) * 4, float(cy) * 4)


def kart_genisligi(kare):
    o = kart_olcumu(kare)
    return None if o is None else o[0]


def netlik_256(bolge):
    """Modelin gördüğü çözünürlükte (256x256) netlik: bulanıklaşma denetimi."""
    gri = cv2.resize(cv2.cvtColor(bolge, cv2.COLOR_BGR2GRAY), (256, 256), interpolation=cv2.INTER_LINEAR)
    return float(cv2.Laplacian(gri, cv2.CV_64F).var())


def olcutler(bolge):
    """Netlik (Laplace varyansı; odak/mesafe ayarı için) ve ortalama parlaklık."""
    gri = cv2.cvtColor(bolge, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gri, cv2.CV_64F).var()), float(gri.mean())


def maske_ciz(bolge, pencere, olcek=None, en_fazla=(1450, 740)):
    """Bölge büyütülmüş gösterilir; fareyle çizilen dikdörtgenler maske olur.
    Büyütme ekrana sığacak şekilde seçilir (en fazla 2 kat; en_fazla = genişlik, yükseklik piksel).
    Dönüş: maske veya None (maskesiz)."""
    if olcek is None:
        olcek = min(2.0, en_fazla[0] / bolge.shape[1], en_fazla[1] / bolge.shape[0])
    goster = cv2.resize(bolge, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_LINEAR)
    kutular, bas, simdi = [], None, None

    def fare(olay, x, y, *_):
        nonlocal bas, simdi
        if olay == cv2.EVENT_LBUTTONDOWN:
            bas, simdi = (x, y), (x, y)
        elif olay == cv2.EVENT_MOUSEMOVE and bas:
            simdi = (x, y)
        elif olay == cv2.EVENT_LBUTTONUP and bas:
            x0, y0 = bas
            if abs(x - x0) > 3 and abs(y - y0) > 3:
                kutular.append((min(x0, x), min(y0, y), max(x0, x), max(y0, y)))
            bas = simdi = None

    cv2.setMouseCallback(pencere, fare)
    while True:
        g = goster.copy()
        for x0, y0, x1, y1 in kutular:
            cv2.rectangle(g, (x0, y0), (x1, y1), (0, 0, 255), 2)
        if bas and simdi:
            cv2.rectangle(g, bas, simdi, (0, 255, 255), 1)
        cv2.putText(g, 'Hatali bolgeyi ciz | Enter kaydet  Backspace geri  Esc maskesiz', (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(pencere, g)
        t = cv2.waitKey(20) & 0xFF
        if t in (13, 10):                                   # Enter
            break
        if t == 8 and kutular:                              # Backspace
            kutular.pop()
        if t == 27:                                         # Esc: maskesiz
            cv2.setMouseCallback(pencere, lambda *a: None)
            return None
    cv2.setMouseCallback(pencere, lambda *a: None)
    maske = np.zeros(bolge.shape[:2], np.uint8)
    for x0, y0, x1, y1 in kutular:
        maske[int(y0 / olcek):int(y1 / olcek) + 1, int(x0 / olcek):int(x1 / olcek) + 1] = 1
    return maske if kutular else None


class Kayitci:
    def __init__(self, cikti):
        self.cikti = cikti
        for alt in ('ham', 'maske'):
            (cikti / alt).mkdir(parents=True, exist_ok=True)
        self.csv = cikti / 'kayit.csv'
        if not self.csv.exists():
            with open(self.csv, 'w', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow(ALANLAR)
        self.oturum = datetime.now().strftime('o%Y%m%d_%H%M')
        self.son = []          # geri alma için
        self._say()

    def _say(self):
        with open(self.csv, encoding='utf-8') as f:
            satirlar = list(csv.DictReader(f))
        self.n_saglam = sum(s['sinif'] == 'saglam' for s in satirlar)
        self.n_hata = sum(s['sinif'] == 'hata' for s in satirlar)

    def sayilar(self):
        return self.n_saglam, self.n_hata

    def kaydet(self, kare, bolge, kart, sinif, tur, maske=None):
        x, y, g, h = bolge
        sayac = len(list((self.cikti / 'ham').glob(f'{self.oturum}_*'))) + 1
        ad = f'{self.oturum}_kart{kart:02d}_{sinif}_{tur}_{sayac:04d}'
        png_yaz(self.cikti / 'ham' / f'{ad}.png', kare)
        if maske is not None:
            png_yaz(self.cikti / 'maske' / f'{ad}.png', maske)
        keskin, parlak = olcutler(kare[y:y + h, x:x + g])
        with open(self.csv, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([ad, datetime.now().isoformat(timespec='seconds'), self.oturum, kart, sinif,
                                    tur, x, y, g, h, int(maske is not None), round(keskin, 1), round(parlak, 1)])
        self.son.append(ad)
        self._say()
        return ad

    def geri_al(self):
        if not self.son:
            return None
        ad = self.son.pop()
        for alt in ('ham', 'maske'):
            (self.cikti / alt / f'{ad}.png').unlink(missing_ok=True)
        with open(self.csv, encoding='utf-8') as f:
            satirlar = [s for s in csv.reader(f) if not s or s[0] != ad]
        with open(self.csv, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerows(satirlar)
        self._say()
        return ad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--kamera', default='0', help='kamera numarası ya da deneme için video dosyası')
    p.add_argument('--cikti', type=Path, required=True)
    p.add_argument('--kart', type=int, default=1, help='fiziksel kart numarası (1..)')
    p.add_argument('--genislik', type=int, default=1280)
    p.add_argument('--yukseklik', type=int, default=720)
    p.add_argument('--aralik', type=float, default=1.5, help='otomatik kayıt aralığı (sn)')
    p.add_argument('--hedef-genislik', type=float, default=0,
                   help='kartın beklenen genişliği (px); %%2 sapmada kırmızı uyarı (0: kapalı)')
    p.add_argument('--en-fazla-aci', type=float, default=2.5, help='kart eğimi bundan büyükse uyarı (derece)')
    p.add_argument('--hedef-merkez', type=float, nargs=2, default=None, metavar=('X', 'Y'),
                   help='kartın beklenen merkezi (px); sapma --merkez-toleransi üstündeyse yön gösterir')
    p.add_argument('--merkez-toleransi', type=float, default=30)
    p.add_argument('--kilavuz', action='store_true', help='kart ölçümünü konsola sürekli yaz')
    p.add_argument('--min-netlik', type=float, default=0,
                   help='bölgenin 256 px netliği bunun altına düşerse kırmızı uyarı (0: kapalı)')
    a = p.parse_args()

    cap = kamera_ac(a.kamera, a.genislik, a.yukseklik)
    ok, kare = cap.read()
    if not ok:
        sys.exit('kameradan görüntü alınamadı')
    H, W = kare.shape[:2]
    print(f'kamera: {W}x{H}', flush=True)
    gh = int(H * 0.8)
    bolge = [(W - int(gh * EN_BOY)) // 2, (H - gh) // 2, int(gh * EN_BOY), gh]
    kayit = Kayitci(a.cikti)
    kart, oto, son_oto, mesaj, mesaj_t = a.kart, False, 0.0, '', 0.0
    pencere = 'veri_topla'
    cv2.namedWindow(pencere, cv2.WINDOW_AUTOSIZE)

    def bildir(m):
        nonlocal mesaj, mesaj_t
        mesaj, mesaj_t = m, time.time()
        print(m, flush=True)

    while True:
        ok, kare = cap.read()
        if not ok and isinstance(cap, AgKamerasi):            # akış koptu: bekle, hiçbir şey kaydetme
            bekle = np.full((H, W, 3), 40, np.uint8)
            for i, s in enumerate(['AKIS YOK - kayit yapilmiyor', 'Telefonda IP Webcam acik mi? Yeniden baglaniliyor...',
                                   'Uygulama yeniden acildiysa kamera ayarlari sifirlanmis olabilir!', 'q: cik']):
                cv2.putText(bekle, s, (30, 60 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            cv2.imshow(pencere, bekle)
            if (cv2.waitKey(200) & 0xFF) in (ord('q'), 27):
                break
            continue
        if not ok:
            if not str(a.kamera).isdigit():                 # video dosyası bitti: başa sar
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            bildir('kare okunamadı')
            time.sleep(0.1)
            continue
        x, y, g, h = bolge
        x, y = max(0, min(x, W - g)), max(0, min(y, H - h))
        bolge[:2] = [x, y]
        keskin, parlak = olcutler(kare[y:y + h, x:x + g])
        uyarilar = []
        if a.hedef_genislik:
            o = kart_olcumu(kare)
            if o is not None:
                kg, aci, (cx, cy) = o
                if abs(kg / a.hedef_genislik - 1) > 0.02:
                    uyarilar.append(f'KAMERA KAYDI? kart {kg:.0f} px (hedef {a.hedef_genislik:.0f}) - kayit yapmayin')
                if abs(aci) > a.en_fazla_aci:
                    uyarilar.append(f'KART EGIK: {aci:+.1f} derece (en fazla {a.en_fazla_aci:.1f})')
                if a.hedef_merkez:
                    dx, dy = cx - a.hedef_merkez[0], cy - a.hedef_merkez[1]
                    if max(abs(dx), abs(dy)) > a.merkez_toleransi:
                        yon = ('sola' if dx > 0 else 'saga') + f' {abs(dx):.0f}px, ' + ('yukari' if dy > 0 else 'asagi') + f' {abs(dy):.0f}px'
                        uyarilar.append(f'KART YERINDE DEGIL: ekranda {yon} kaydirin')
                if a.kilavuz:
                    print(f'kart {kg:.0f}px aci {aci:+.1f} merkez {cx:.0f},{cy:.0f}', end=chr(13), flush=True)
        if a.min_netlik:
            n256 = netlik_256(kare[y:y + h, x:x + g])
            if n256 < a.min_netlik:
                uyarilar.append(f'BULANIK? netlik(256) {n256:.0f} < {a.min_netlik:.0f} - kayit yapmayin')
        if oto and time.time() - son_oto >= a.aralik:
            bildir('kaydedildi ' + kayit.kaydet(kare, bolge, kart, 'saglam', 'yok'))
            son_oto = time.time()

        goster = kare.copy()
        cv2.rectangle(goster, (x, y), (x + g, y + h), (0, 255, 0), 2)
        n_s, n_h = kayit.sayilar()
        satirlar = [f'kart {kart:02d}   saglam {n_s}   hatali {n_h}   {"OTOMATIK" if oto else ""}',
                    f'netlik {keskin:.0f}   parlaklik {parlak:.0f}   bolge {g}x{h}',
                    's saglam | 1-6 hatali | n/p kart | o oto | u geri al | c kamera | q cik']
        if time.time() - mesaj_t < 3:
            satirlar.append(mesaj[-80:])
        if uyarilar:
            cv2.rectangle(goster, (0, 0), (W - 1, H - 1), (0, 0, 255), 8)
            for i, u in enumerate(uyarilar):
                cv2.putText(goster, u, (10, H - 20 - 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 5)
                cv2.putText(goster, u, (10, H - 20 - 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
        for i, s in enumerate(satirlar):
            cv2.putText(goster, s, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(goster, s, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.imshow(pencere, goster)

        t = cv2.waitKey(1) & 0xFF
        if t in (ord('q'), 27):
            break
        elif t == ord('s'):
            bildir('kaydedildi ' + kayit.kaydet(kare, bolge, kart, 'saglam', 'yok'))
        elif t in HATA_TURLERI:
            donmus = kare.copy()
            maske = maske_ciz(donmus[y:y + h, x:x + g], pencere)
            ad = kayit.kaydet(donmus, bolge, kart, 'hata', HATA_TURLERI[t], maske)
            bildir(f'kaydedildi {ad}' + ('' if maske is not None else ' (MASKESIZ)'))
        elif t == ord('n'):
            kart += 1
        elif t == ord('p'):
            kart = max(1, kart - 1)
        elif t == ord('o'):
            oto, son_oto = not oto, time.time()
        elif t == ord('u'):
            ad = kayit.geri_al()
            bildir(f'geri alindi {ad}' if ad else 'geri alinacak kayit yok')
        elif t == ord('c'):
            cap.set(cv2.CAP_PROP_SETTINGS, 1)
        elif t in (ord('w'), ord('W')):
            bolge[1] -= 1 if t == ord('w') else 10
        elif t in (ord('z'), ord('Z')):
            bolge[1] += 1 if t == ord('z') else 10
        elif t in (ord('a'), ord('A')):
            bolge[0] -= 1 if t == ord('a') else 10
        elif t in (ord('d'), ord('D')):
            bolge[0] += 1 if t == ord('d') else 10
        elif t in (ord('+'), ord('='), ord('b')) and bolge[3] + 10 <= H and int((bolge[3] + 10) * EN_BOY) <= W:
            bolge[3] += 10
            bolge[2] = int(bolge[3] * EN_BOY)
        elif t in (ord('-'), ord('k')) and bolge[3] > 100:
            bolge[3] -= 10
            bolge[2] = int(bolge[3] * EN_BOY)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
