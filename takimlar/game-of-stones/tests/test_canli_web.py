"""src/canli.py web sunucusu testleri: /, /durum, /referans ve /akis.mjpg.

Kamera, OpenCV ve model gerekmez; sunucu sahte bir Yayin durumu ile rastgele bir portta açılır.
Çalıştırma (takım klasöründen): python3 -m unittest discover -s tests
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import canli  # noqa: E402
from canli import Yayin, sunucu_olustur  # noqa: E402

JPEG = b"\xff\xd8sahte-jpeg\xff\xd9"


class KareYardimcilariTesti(unittest.TestCase):
    """canli.py'nin OpenCV gerektirmeyen kare yardımcıları (BGR kamera karesi)."""

    def setUp(self):
        rng = np.random.default_rng(1)
        self.bgr = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)

    def test_model_girdisi_kirpilmis_rgb_bolgedir(self):
        import onisleme

        kutu = (0.25, 0.5, 0.75, 1.0)
        beklenen = onisleme.dizi_hazirla(np.ascontiguousarray(self.bgr[60:120, 40:120, ::-1]))
        np.testing.assert_array_equal(canli.model_girdisi(self.bgr, kutu, kirpma=True), beklenen)

    def test_tam_kare_modunda_kutu_yok_sayilir(self):
        import onisleme

        beklenen = onisleme.dizi_hazirla(np.ascontiguousarray(self.bgr[..., ::-1]))
        np.testing.assert_array_equal(canli.model_girdisi(self.bgr, (0.25, 0.5, 0.75, 1.0), kirpma=False), beklenen)

    def test_kutu_ciz_yalniz_cerceveyi_boyar(self):
        kare = np.zeros((120, 160, 3), dtype=np.uint8)
        canli.kutu_ciz(kare, (0.25, 0.25, 0.75, 0.75), renk=(0, 200, 255), kalinlik=2)
        self.assertEqual(tuple(kare[30, 80]), (0, 200, 255))   # üst kenar
        self.assertEqual(tuple(kare[89, 80]), (0, 200, 255))   # alt kenar
        self.assertEqual(tuple(kare[60, 40]), (0, 200, 255))   # sol kenar
        self.assertEqual(tuple(kare[60, 80]), (0, 0, 0))       # iç kısım boyanmaz
        self.assertEqual(tuple(kare[10, 10]), (0, 0, 0))       # dış kısım boyanmaz

    def test_uyumsuz_model_baslangicta_reddedilir(self):
        class SahteGirdi:
            name, shape, type = "x", [1, 3, 256, 256], "tensor(float)"

        class SahteOturum:
            def get_inputs(self):
                return [SahteGirdi()]

        import contextlib
        import io

        hata_akisi = io.StringIO()
        with contextlib.redirect_stderr(hata_akisi):
            self.assertFalse(canli.model_uygun_mu(SahteOturum(), 4, "model.onnx"))
        self.assertIn("giris_boyutu", hata_akisi.getvalue())

    def test_kaynak_turu_dosyayi_canli_kaynaktan_ayirir(self):
        self.assertEqual(canli.kaynak_turu(0), "kamera")
        self.assertEqual(canli.kaynak_turu("/dev/video2"), "kamera")
        self.assertEqual(canli.kaynak_turu("v4l2src device=/dev/video2 ! videoconvert ! appsink"), "kamera")
        self.assertEqual(canli.kaynak_turu("rtsp://kamera/akis"), "kamera")
        self.assertEqual(canli.kaynak_turu("demo_ham.mp4"), "dosya")

    def test_hatali_argumanlar_anlasilir_mesajla_reddedilir(self):
        import contextlib
        import io

        for hatali in (["--pencere", "0"], ["--sabit-kare", "0"], ["--jpeg-kalite", "0"],
                       ["--jpeg-kalite", "101"], ["--nesne-orani", "0"], ["--hareket-orani", "1"],
                       ["--piksel-esigi", "-1"], ["--isinma-kare", "-1"], ["--port", "70000"],
                       ["--kutu-alan-siniri", "0"], ["--kutu-alan-siniri", "1.5"]):
            with self.subTest(hatali=hatali), contextlib.redirect_stderr(io.StringIO()) as hata, \
                    self.assertRaises(SystemExit) as cikis:
                canli.argumanlar(hatali)
            self.assertEqual(cikis.exception.code, 2)
            self.assertIn(hatali[0], hata.getvalue())
        self.assertEqual(canli.argumanlar([]).pencere, 5)  # varsayılanlar geçerli
        self.assertEqual(canli.argumanlar([]).kutu_alan_siniri, 0.85)
        self.assertEqual(canli.argumanlar(["--kutu-alan-siniri", "1"]).kutu_alan_siniri, 1.0)  # 1 = kapalı

    def test_windows_ta_ikinci_ornek_ayni_portu_alamaz(self):
        # Windows'ta SO_REUSEADDR, ikinci bir canli.py'nin dolu 8080'e sessizce bağlanmasına izin verir;
        # o zaman "port dolu" yerine yanıltıcı "kamera açılamadı" görülür.
        import socket

        for windows, beklenen in ((False, True), (True, False)):
            with self.subTest(windows=windows), mock.patch.object(canli, "_windows", return_value=windows):
                sunucu = sunucu_olustur("127.0.0.1", 0, Yayin(), lambda: None)
                try:
                    acik = bool(sunucu.socket.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR))
                finally:
                    sunucu.server_close()
                self.assertEqual(acik, beklenen)

    def test_turkce_cikti_cp1252_akista_cokmez(self):
        # Windows'ta çıktı dosyaya yönlendirilince akış cp1252 olabilir; "çık"taki ı çökertiyordu.
        import io

        akis = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        canli.konsolu_guvenli_yap(akis)
        print("web: http://<kart-ip>:8080/ (Ctrl+C ile çık)", file=akis)
        akis.flush()
        self.assertIn(b"ile \xe7?k", akis.buffer.getvalue())

    def test_sayfa_buyuk_degisimi_gosterir(self):
        for ad in ("const KUTU=", "const BEKLEME="):
            satir = canli.SAYFA.split(ad, 1)[1].split(";", 1)[0]
            self.assertIn("buyuk_degisim:", satir)

    def test_gstreamer_destegi_derleme_bilgisinden_okunur(self):
        self.assertTrue(canli.gstreamer_destekli("Video I/O:\n    GStreamer:   YES (1.20.3)\n"))
        self.assertFalse(canli.gstreamer_destekli("Video I/O:\n    GStreamer:   NO\n"))
        self.assertFalse(canli.gstreamer_destekli("Video I/O:\n    FFMPEG:   YES\n"))

    def test_kutu_yoksa_kare_degismez(self):
        kare = self.bgr.copy()
        canli.kutu_ciz(kare, None)
        np.testing.assert_array_equal(kare, self.bgr)


class WebSunucusuTesti(unittest.TestCase):
    def setUp(self):
        self.yayin = Yayin()
        self.referans_istendi = threading.Event()
        self.sunucu = sunucu_olustur("127.0.0.1", 0, self.yayin, self.referans_istendi.set)
        self.adres = f"http://127.0.0.1:{self.sunucu.server_address[1]}"
        threading.Thread(target=self.sunucu.serve_forever, daemon=True).start()

    def tearDown(self):
        self.yayin.kapat()
        self.sunucu.shutdown()
        self.sunucu.server_close()

    def test_ana_sayfa_html_doner(self):
        with urllib.request.urlopen(self.adres + "/", timeout=5) as yanit:
            govde = yanit.read().decode("utf-8")
            self.assertIn("text/html", yanit.headers["Content-Type"])
        self.assertIn("/akis.mjpg", govde)
        self.assertIn("/durum", govde)

    def isleyici(self, yazma_hatasi):
        """Yazınca hata veren sahte bağlantılı istek işleyici (gerçek soket açılmaz)."""
        isleyici = self.sunucu.RequestHandlerClass.__new__(self.sunucu.RequestHandlerClass)
        isleyici.send_response = isleyici.send_header = isleyici.end_headers = mock.Mock()
        isleyici.wfile = mock.Mock(write=mock.Mock(side_effect=yazma_hatasi))
        return isleyici

    def test_tarayici_kopunca_windows_hatasi_da_sessiz_gecer(self):
        # Windows'ta sekme kapanınca/akış yenilenince ConnectionAbortedError (WinError 10053) gelir;
        # yakalanmazsa her yenilemede konsola ~20 satır traceback düşer.
        self.yayin.guncelle(b"jpeg", {"durum": "bos"})
        for hata in (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            with self.subTest(hata=hata.__name__):
                self.isleyici(hata)._akis()
                self.isleyici(hata)._gonder(200, "text/plain", b"x")

    def test_sayfada_guven_satiri_var(self):
        self.assertIn('id="guven"', canli.SAYFA)
        self.assertIn("d.guven", canli.SAYFA)

    def test_baglanti_kopunca_tum_satirlar_temizlenir(self):
        # catch dalı yalnız kararı değil, eski değerleri gösteren tüm satırları "-" yapmalı.
        catch = canli.SAYFA.split("catch(e){", 1)[1].split("}", 1)[0]
        self.assertIn("temizle()", catch)
        temizle = canli.SAYFA.split("function temizle(){", 1)[1].split("}", 1)[0]
        for kimlik in canli.SATIR_KIMLIKLERI:
            self.assertIn(f'id="{kimlik}"', canli.SAYFA)
        self.assertIn("SATIRLAR", temizle)

    def test_goruntu_akisi_kopunca_yeniden_baglanir(self):
        # Sunucu yeniden başlarsa ya da ağ kısa süre koparsa <img> son karede donmamalı.
        self.assertIn("onerror", canli.SAYFA)
        self.assertIn('"/akis.mjpg?t="', canli.SAYFA)
        catch = canli.SAYFA.split("catch(e){", 1)[1].split("}", 1)[0]
        self.assertIn("kopuk=true", catch)

    def test_durum_istegi_zaman_asimina_ugrar(self):
        self.assertIn("AbortController", canli.SAYFA)

    def test_durum_kare_sayacini_icerir_ve_artar(self):
        # Sayfa donmuş işleme döngüsünü kart saatine bakmadan, bu sayacın artmamasından anlar.
        self.yayin.guncelle(JPEG, {"karar": None})
        self.yayin.guncelle(JPEG, {"karar": None})
        with urllib.request.urlopen(self.adres + "/durum", timeout=5) as yanit:
            self.assertEqual(json.loads(yanit.read())["sira"], 2)
        self.assertIn("akış durdu", canli.SAYFA)
        self.assertIn("d.sira", canli.SAYFA)

    def test_sayfada_ortalama_cikarim_satiri_var(self):
        self.assertIn("ort_ms", canli.SATIR_KIMLIKLERI)
        self.assertIn("d.ort_cikarim_ms", canli.SAYFA)

    def test_sayfada_alt_bilgi_var_ve_baglanti_kopunca_silinir(self):
        self.assertIn('id="alt"', canli.SAYFA)
        self.assertIn("d.alt_bilgi", canli.SAYFA)
        temizle = canli.SAYFA.split("function temizle(){", 1)[1].split("}", 1)[0]
        self.assertIn("'alt'", temizle)

    def test_sunum_modu_kisayol_ve_dugmeyle_acilir(self):
        sayfa = canli.SAYFA
        self.assertIn('id="sunumDugme"', sayfa)
        self.assertIn("body.sunum", sayfa)  # sunum modunda teknik ayrıntılar gizlenir
        self.assertIn("requestFullscreen", sayfa)
        self.assertIn("t==='f'", sayfa)
        self.assertIn("'Escape'", sayfa)

    def test_karar_ilerlemesi_gosterilir(self):
        for parca in ('id="adim1"', 'id="adim2"', 'id="adim3"', "d.sabit_sayac", "d.oy_sayisi", "d.oy_gerekli"):
            self.assertIn(parca, canli.SAYFA)

    def test_son_kararlar_listesi_ve_kopyalama(self):
        sayfa = canli.SAYFA
        self.assertIn('id="gecmis"', sayfa)
        self.assertIn('id="kopyalaDugme"', sayfa)
        # http://<kart-ip> güvenli bağlam değildir: navigator.clipboard yoksa eski yöntem
        self.assertIn("isSecureContext", sayfa)
        self.assertIn("execCommand('copy')", sayfa)

    def test_referans_dugmesi_geri_bildirim_verir_ve_nesne_varken_sorar(self):
        sayfa = canli.SAYFA
        self.assertIn('id="referansDugme"', sayfa)
        self.assertIn("t==='r'", sayfa)
        govde = sayfa.split("async function referansAl(){", 1)[1].split("\nfunction ", 1)[0]
        self.assertIn("confirm(", govde)
        self.assertIn('bildir(r.ok?"✓ Boş kutu referansı alındı"', govde)
        self.assertIn('catch(h){bildir("✗ Referans alınamadı', govde)

    def test_sunum_modunda_referans_onay_penceresi_acmaz(self):
        # Tarayıcı JS onay penceresi açılınca tam ekranı kapatır; video kaydı panoya döner.
        govde = canli.SAYFA.split("async function referansAl(){", 1)[1].split("\nfunction ", 1)[0]
        sunum_kontrolu = govde.index("classList.contains('sunum')")
        self.assertLess(sunum_kontrolu, govde.index("confirm("))

    @unittest.skipUnless(shutil.which("node"), "node yok")
    def test_referans_dugmesi_duruma_gore(self):
        govde = canli.SAYFA.split("async function referansAl(){", 1)[1].split("\nfunction ", 1)[0]
        betik = """
let kayit=[];const SUNUM=JSON.parse(process.argv[1]),son=JSON.parse(process.argv[2]),CEVAP=JSON.parse(process.argv[3]);
const document={body:{classList:{contains:c=>c==='sunum'&&SUNUM}}};
function confirm(m){kayit.push("sor");return CEVAP;}
async function fetch(u,o){kayit.push(o.method+" "+u);return {ok:true,status:200};}
function bildir(m,t){kayit.push(t);}
async function referansAl(){""" + govde + """
referansAl().then(()=>process.stdout.write(JSON.stringify(kayit)));"""

        def dene(durum, sunum=False, cevap=False):
            cikti = subprocess.run(["node", "-e", betik, json.dumps(sunum), json.dumps({"durum": durum}),
                                    json.dumps(cevap)], capture_output=True, text=True, timeout=20, check=True)
            return json.loads(cikti.stdout)

        alindi = ["POST /referans", "iyi"]
        self.assertEqual(dene("bos"), alindi)
        self.assertEqual(dene("sabit"), ["sor"])
        self.assertEqual(dene("sabit", sunum=True), ["kotu"])
        # Kadrajda büyük değişim: kişi de olabilir, ışık da. Sorulur; sunumda ise ışık değişimini
        # düzeltmenin tek yolu olduğu için soru penceresi açmadan alınır.
        self.assertEqual(dene("buyuk_degisim"), ["sor"])
        self.assertEqual(dene("buyuk_degisim", cevap=True), ["sor", *alindi])
        self.assertEqual(dene("buyuk_degisim", sunum=True), alindi)

    def test_sunum_modunda_olcumler_gorunur(self):
        # K-34 / video senaryosu: kayıtta FPS, gecikme ve sağlayıcı görünmeli.
        self.assertIn("body.sunum .ikili.ayrinti{display:grid}", canli.SAYFA)
        self.assertIn("body.sunum .durumSatiri.ayrinti{display:flex}", canli.SAYFA)
        self.assertIn("sağlayıcı: <span id=\"saglayici\">", canli.SAYFA)

    def test_cizgi_sunucunun_son_cikarimlarindan_ve_kopunca_temizlenir(self):
        self.assertIn("d.son_cikarim_ms", canli.SAYFA)
        temizle = canli.SAYFA.split("function temizle(){", 1)[1].split("\n", 1)[0]
        self.assertIn("cizgiYol", temizle)

    def test_karar_kutusu_neyin_beklendigini_yazar(self):
        bekleme = canli.SAYFA.split("const BEKLEME=", 1)[1].split(";", 1)[0]
        self.assertIn('hareketli:"nesne oynuyor"', bekleme)
        self.assertIn('sabit:"inceleniyor"', bekleme)

    def test_baglanti_gostergesi_var(self):
        self.assertIn('id="baglanti"', canli.SAYFA)
        catch = canli.SAYFA.split("catch(e){", 1)[1].split("}", 1)[0]
        self.assertIn("baglanti(", catch)

    def test_teknik_pano_enerji_olcegi_esigi_ve_degeri_gosterir(self):
        sayfa = canli.SAYFA
        for kimlik in ("enerjiCubuk", "kabulBolge", "esikIsaret", "enerjiNokta"):
            self.assertIn(f'id="{kimlik}"', sayfa)
        self.assertIn("function enerjiKonum(", sayfa)

    def test_guven_cubugu_ve_cikarim_cizgisi(self):
        sayfa = canli.SAYFA
        for kimlik in ("guvenCubuk", "cizgi", "cizgiYol"):
            self.assertIn(f'id="{kimlik}"', sayfa)
        self.assertIn("d.p95_cikarim_ms", sayfa)
        self.assertIn("function cizgiNoktalari(", sayfa)

    def test_gecmis_renkli_ciplerle_gosterilir(self):
        betik = canli.SAYFA.split("function gecmisiCiz(){", 1)[1].split("\nfunction ", 1)[0]
        self.assertIn("'cip '", betik)
        self.assertIn("textContent", betik)  # sınıf adı sayfaya HTML olarak girmez

    def test_kamera_yeniden_baglanirken_akis_durdu_denmez(self):
        # R6: okuma takılınca sira artmaz; "kamera bağlanıyor" ile "akış durdu" arasında gidip gelmesin.
        kosul = canli.SAYFA.split("if(d.sira&&", 1)[1].split("){", 1)[0]
        self.assertIn('d.durum!=="yeniden_baglaniyor"', kosul)
        self.assertIn('d.durum!=="bitti"', kosul)

    def test_sayfa_dis_kaynak_yuklemez(self):
        # Kart internetsiz: yazı tipi, betik ya da stil dışarıdan gelmemeli.
        self.assertNotIn("http://", canli.SAYFA.replace("http://<", ""))
        self.assertNotIn("https://", canli.SAYFA)

    def test_durumda_sunucu_oturumu_var(self):
        # Sunucu yeniden başlayınca nesne_no 1'den başlar; sayfa kayıtları oturumla ayırır.
        ilk = self.yayin.durum()["oturum"]
        self.assertEqual(self.yayin.durum()["oturum"], ilk)
        self.assertNotEqual(Yayin().durum()["oturum"], ilk)

    def test_durum_json_doner(self):
        self.yayin.guncelle(JPEG, {"karar": "DOA'ya uygun", "fps": 12.5})
        with urllib.request.urlopen(self.adres + "/durum", timeout=5) as yanit:
            veri = json.loads(yanit.read())
        self.assertEqual(veri["karar"], "DOA'ya uygun")
        self.assertEqual(veri["fps"], 12.5)

    def test_referans_istegi_iletilir(self):
        istek = urllib.request.Request(self.adres + "/referans", method="POST", data=b"")
        with urllib.request.urlopen(istek, timeout=5) as yanit:
            self.assertEqual(yanit.status, 200)
        self.assertTrue(self.referans_istendi.wait(2))

    def test_mjpeg_akisi_kareyi_gonderir(self):
        self.yayin.guncelle(JPEG, {})
        beklenen = (b"--kare\r\nContent-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(JPEG)}\r\n\r\n".encode() + JPEG + b"\r\n")
        with urllib.request.urlopen(self.adres + "/akis.mjpg", timeout=5) as yanit:
            self.assertIn("multipart/x-mixed-replace; boundary=kare", yanit.headers["Content-Type"])
            parca = yanit.read(len(beklenen))
        self.assertEqual(parca, beklenen)

    def test_tek_kare_istegi_son_kareyi_verir(self):
        self.yayin.guncelle(JPEG, {})
        self.yayin.guncelle(JPEG + b"yeni", {})
        with urllib.request.urlopen(self.adres + "/kare.jpg?t=1", timeout=5) as r:
            self.assertEqual(r.headers["Content-Type"], "image/jpeg")
            self.assertEqual(r.headers["Cache-Control"], "no-store")
            self.assertEqual(r.read(), JPEG + b"yeni")

    def test_kare_yokken_tek_kare_istegi_503(self):
        with self.assertRaises(urllib.error.HTTPError) as hata:
            urllib.request.urlopen(self.adres + "/kare.jpg", timeout=5)
        self.addCleanup(hata.exception.close)
        self.assertEqual(hata.exception.code, 503)

    @unittest.skipUnless(shutil.which("node"), "node yok")
    def test_tunel_modu_yalniz_istenince_acilir(self):
        """Varsayılan sayfa MJPEG akışında kalır; /?tunel'de kare gelmeden yenisi istenmez."""
        yardimci = canli.SAYFA.split('<script id="yardimcilar">', 1)[1].split("</script>", 1)[0]
        akis = canli.SAYFA.split("// Görüntü akışı.", 1)[1].split("\nfunction ilerleme", 1)[0]
        betik = yardimci + """
const location={search:process.argv[1]},istekler=[],ekran=[];let bekleyen=0,enCok=0,cozuldu=false,no=0;
const uyku=ms=>new Promise(r=>setTimeout(r,ms));
const img={set src(u){ekran.push(u.startsWith("blob:")?cozuldu:u.split("?")[0]);cozuldu=false;}};
class Image{async decode(){await uyku(2);cozuldu=true;}}
URL.createObjectURL=()=>"blob:"+(++no);URL.revokeObjectURL=()=>{};
async function fetch(u){
 istekler.push(u.split("?")[0]);enCok=Math.max(enCok,++bekleyen);
 if(istekler.length>3)await uyku(5000);
 await uyku(5);bekleyen--;return {ok:true,blob:async()=>({})};
}
// Görüntü akışı.""" + akis + """
setTimeout(()=>{process.stdout.write(JSON.stringify([ekran,istekler,enCok]));process.exit();},600);"""

        def dene(arama):
            cikti = subprocess.run(["node", "-e", betik, arama], capture_output=True, text=True,
                                   timeout=20, check=True)
            return json.loads(cikti.stdout)

        # Etikette adres olursa tünel modunda da MJPEG açılıp yavaş hattı doldurur.
        self.assertNotRegex(canli.SAYFA, r'<img[^>]*\ssrc=')
        self.assertEqual(dene(""), [["/akis.mjpg"], [], 0])
        # Ekrandaki kare ancak yenisi çözülünce değişir (True); yoksa yavaş hatta görüntü titrer.
        self.assertEqual(dene("?tunel"), [[True] * 3, ["/kare.jpg"] * 4, 1])

    def test_bilinmeyen_yol_404(self):
        with self.assertRaises(urllib.error.HTTPError) as hata:
            urllib.request.urlopen(self.adres + "/yok", timeout=5)
        self.assertEqual(hata.exception.code, 404)



@unittest.skipUnless(shutil.which("node"), "node yok")
class SayfaYardimcilariTesti(unittest.TestCase):
    """Sayfadaki saf hesap işlevleri (DOM'suz) node ile gerçekten çalıştırılır."""

    def calistir(self, ifade: str):
        yardimci = canli.SAYFA.split('<script id="yardimcilar">', 1)[1].split("</script>", 1)[0]
        betik = yardimci + "\nprocess.stdout.write(JSON.stringify(" + ifade + "));"
        cikti = subprocess.run(["node", "-e", betik], capture_output=True, text=True, timeout=20, check=True)
        return json.loads(cikti.stdout)

    def test_tunelde_kareler_arasi_bekleme(self):
        """Hızlı bağlantıda istekler sınırlanır, yavaşta hemen yenisi istenir."""
        self.assertEqual(self.calistir("[kareBekleme(0),kareBekleme(10),kareBekleme(400)]"), [40, 30, 0])

    def test_esik_olcegin_ucte_ikisinde(self):
        self.assertAlmostEqual(self.calistir("enerjiKonum(-1.0159,-1.0159)"), 200 / 3, places=3)

    def test_olcek_uclarda_kirpilir_ve_gecersizde_null(self):
        self.assertEqual(self.calistir("[enerjiKonum(-9,-1),enerjiKonum(5,-1),enerjiKonum(NaN,-1),enerjiKonum(null,-1)]"),
                         [0, 100, None, None])

    def test_esik_kapaliyken_sabit_olcek(self):
        self.assertAlmostEqual(self.calistir("enerjiKonum(-2,null)"), 50.0, places=3)

    def test_sayfa_betiklerinin_soz_dizimi_gecerli(self):
        betikler = re.findall(r"<script[^>]*>(.*?)</script>", canli.SAYFA, re.S)
        self.assertEqual(len(betikler), 2)
        for betik in betikler:
            sonuc = subprocess.run(["node", "-e", "new Function(process.argv[1])", betik],
                                   capture_output=True, text=True, timeout=20)
            self.assertEqual(sonuc.returncode, 0, sonuc.stderr)

    def test_gecmis_islemi_kaydi_nesneye_baglar(self):
        d = '{oturum:"a",nesne_no:1,karar:"mavi kutuya",kesin_sinif:"kagit-karton"}'
        son = '{oturum:"a",nesne_no:1,karar:"mavi kutuya",sinif:"kagit-karton"}'
        self.assertEqual(self.calistir("[" + ",".join([
            f"gecmisIslemi(null,{d})",                                   # ilk karar
            f"gecmisIslemi({son},{d})",                                  # aynı nesne, aynı karar
            f"gecmisIslemi({son},Object.assign({d},{{karar:null}}))",   # kıpırdadı / oylama sürüyor
            f"gecmisIslemi({son},Object.assign({d},{{karar:'emin değilim',kesin_sinif:null,anlik_sinif:'cam'}}))",
            f"gecmisIslemi({son},Object.assign({d},{{nesne_no:2}}))",    # yeni nesne
            f"gecmisIslemi({son},Object.assign({d},{{oturum:'b'}}))",    # sunucu yeniden başladı
        ]) + "]"), ["ekle", None, None, "guncelle", "ekle", "ekle"])

    def test_cizgi_noktalari(self):
        self.assertEqual(self.calistir("cizgiNoktalari([5])"), "")
        noktalar = self.calistir("cizgiNoktalari([2,4])").split(" ")
        self.assertEqual([n.split(",")[0] for n in noktalar], ["0.0", "100.0"])
        y = [float(n.split(",")[1]) for n in noktalar]
        self.assertGreater(y[0], y[1])  # büyük değer yukarıda (SVG'de küçük y)
        self.assertTrue(all(0 <= v <= 24 for v in y))


if __name__ == "__main__":
    unittest.main()
