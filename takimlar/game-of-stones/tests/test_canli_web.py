"""src/canli.py web sunucusu testleri: /, /durum, /referans ve /akis.mjpg.

Kamera, OpenCV ve model gerekmez; sunucu sahte bir Yayin durumu ile rastgele bir portta açılır.
Çalıştırma (takım klasöründen): python3 -m unittest discover -s tests
"""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import canli  # noqa: E402
from canli import Yayin, sunucu_olustur  # noqa: E402

JPEG = b"\xff\xd8sahte-jpeg\xff\xd9"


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

    def test_bilinmeyen_yol_404(self):
        with self.assertRaises(urllib.error.HTTPError) as hata:
            urllib.request.urlopen(self.adres + "/yok", timeout=5)
        self.assertEqual(hata.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
