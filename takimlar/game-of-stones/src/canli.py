"""Canlı demo: kamera -> nesne/sabitlik kapısı -> model -> kare oylaması -> yerel web ekranı.

degerlendir.sh tarafından KULLANILMAZ. Ekran (X11, cv2.imshow) gerektirmez: kart kendi
üzerinde küçük bir web sunucusu açar, aynı ağdaki (ya da doğrudan Ethernet ile bağlı)
bir bilgisayarın tarayıcısından http://<kart-ip>:8080 adresi açılır. İnternet gerekmez;
sayfa dış kaynak (yazı tipi, betik) yüklemez.

Karar mantığı src/canli_mantik.py'dedir (tasarım: docs/canli_tasarim.md):
  - kutu boşken çıkarım yapılmaz,
  - nesne oynarken (el kadrajdayken) çıkarım yapılmaz,
  - nesne sabitken son karelerin çoğunluk kararı gösterilir,
  - model tüm kareyi değil, boş kutuya göre değişen bölgeyi (nesne kutusu) görür; kutu
    yayında çerçeve olarak çizilir.

Kullanım (takım klasöründen):
  python3 src/canli.py                         # kamera 0, port 8080
  python3 src/canli.py --kamera /dev/video2    # V4L2 aygıtı
  python3 src/canli.py --kamera "v4l2src device=/dev/video2 ! videoconvert ! appsink"  # GStreamer
  python3 src/canli.py --kamera deneme.mp4         # video dosyası: kendi FPS'inde oynar,
                                                  # bitince son kareyle yayında kalır
  python3 src/canli.py --kamera deneme.mp4 --dongu  # bitince başa sar

Uygulama boş ışık kutusuyla başlatılmalıdır: kamera pozlamayı ayarlarken geçen ısınma karelerinden
(--isinma-kare, kamerada 30) sonraki ilk kare "boş kutu" referansı olur. Işık ya da kamera
değişirse web sayfasındaki "Boş kutuyu referans al" düğmesine basın.

O1'de TIDL ile (root ve Edge AI ortamı gerekir; video çekiminde CPU'ya düşmesin diye --tidl-zorunlu):
  sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --kamera /dev/video2 --tidl-zorunlu'

Web uç noktaları: /  (sayfa), /akis.mjpg (MJPEG görüntü), /durum (JSON), POST /referans.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import karar  # noqa: E402
import onisleme  # noqa: E402
from canli_mantik import (CanliKarar, KareKapisi, OkumaDenetimi, OynatmaSaati, Oylama,  # noqa: E402
                          dosya_fps, kirp, kutu_pikselleri)

SINIR = b"kare"
DUZ_METIN = "text/plain; charset=utf-8"
BULUNAMADI = "bulunamadı".encode("utf-8")
KUTU_RENGI = (0, 200, 255)  # BGR: turuncu-sarı


def model_girdisi(kare_bgr: np.ndarray, kutu, kirpma: bool = True) -> np.ndarray:
    """Kamera karesinden (BGR) model girdisi: nesne kutusu kırpılır, RGB'ye çevrilir, önişlenir."""
    parca = kirp(kare_bgr, kutu) if kirpma else kare_bgr
    return onisleme.dizi_hazirla(np.ascontiguousarray(parca[..., ::-1]))


def model_uygun_mu(oturum, sinif_sayisi: int, model_yolu) -> bool:
    """Kamerayı açmadan önce modelin giriş/çıkış biçimini sınar; hataları stderr'e yazar."""
    from model_kontrol import HATA, hizli_denetim

    hatalar = [b for b in hizli_denetim(oturum, sinif_sayisi) if b.seviye == HATA]
    for b in hatalar:
        print(f"HATA: {model_yolu}: {b.kontrol}: {b.mesaj}", file=sys.stderr)
    if hatalar:
        print("Ayrıntı için: python3 src/model_kontrol.py", file=sys.stderr)
    return not hatalar


def kutu_ciz(kare: np.ndarray, kutu, renk=KUTU_RENGI, kalinlik: int = 3) -> None:
    """Modelin gördüğü bölgeyi yayındaki karede çerçeveler (yerinde değiştirir)."""
    if kutu is None:
        return
    x0, y0, x1, y1 = kutu_pikselleri(kutu, kare.shape[0], kare.shape[1])
    k = max(1, min(kalinlik, (x1 - x0) // 2, (y1 - y0) // 2))
    kare[y0:y0 + k, x0:x1] = renk
    kare[y1 - k:y1, x0:x1] = renk
    kare[y0:y1, x0:x0 + k] = renk
    kare[y0:y1, x1 - k:x1] = renk


class Yayin:
    """İşleme döngüsü ile web sunucusu arasında paylaşılan son kare (JPEG) ve son durum."""

    def __init__(self):
        self._kosul = threading.Condition()
        self._jpeg: bytes | None = None
        self._durum: dict = {}
        self._sira = 0
        self._kapali = False

    def guncelle(self, jpeg: bytes, durum: dict) -> None:
        with self._kosul:
            self._jpeg, self._durum = jpeg, dict(durum)
            self._sira += 1
            self._kosul.notify_all()

    def durum(self) -> dict:
        """Son durum; `sira` her yeni karede artar (sayfa donmuş akışı buradan anlar)."""
        with self._kosul:
            return {**self._durum, "sira": self._sira}

    def sonraki_kare(self, son_sira: int, zaman_asimi: float = 5.0) -> tuple[int, bytes] | None:
        """`son_sira`'dan yeni bir kare gelince (sira, jpeg) döndürür; zaman aşımında ya da
        yayın kapanınca None."""
        with self._kosul:
            self._kosul.wait_for(
                lambda: self._kapali or (self._jpeg is not None and self._sira != son_sira), zaman_asimi
            )
            if self._kapali or self._jpeg is None or self._sira == son_sira:
                return None
            return self._sira, self._jpeg

    @property
    def kapali(self) -> bool:
        with self._kosul:
            return self._kapali

    def kapat(self) -> None:
        with self._kosul:
            self._kapali = True
            self._kosul.notify_all()


# Sayfadaki değer satırları; bağlantı kopunca JS temizle() hepsini "-" yapar (eski değer kalmasın).
SATIR_KIMLIKLERI = ("durum", "anlik", "guven", "enerji", "ms", "ort_ms", "fps", "saglayici")
SAYFA = """<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DOA ön kabul: canlı</title>
<style>
 :root{--zemin:#111;--kart:#1d1d1d;--cizgi:#2e2e2e;--soluk:#9a9a9a}
 *{box-sizing:border-box}
 body{margin:0;background:var(--zemin);color:#eee;font:16px/1.4 system-ui,sans-serif}
 header{display:flex;align-items:center;gap:12px;padding:10px 16px;border-bottom:1px solid var(--cizgi)}
 header h1{font-size:17px;font-weight:600;margin:0;flex:1}
 #baglanti{font-size:14px;color:var(--soluk);white-space:nowrap}
 #baglanti::before{content:"●";margin-right:6px;color:#666}
 #baglanti.canli::before{color:#2ecc71}#baglanti.kopuk::before{color:#e74c3c}#baglanti.durgun::before{color:#f39c12}
 .kap{display:flex;flex-wrap:wrap;gap:16px;padding:16px;align-items:flex-start}
 .goruntu{flex:1 1 480px;max-width:760px}
 img{display:block;width:100%;min-height:200px;border-radius:8px;background:#000}
 .panel{flex:1 1 300px;min-width:280px;max-width:560px}
 #karar{font-size:44px;font-weight:800;padding:18px;border-radius:10px;background:#333;text-align:center;transition:background .2s}
 #karar.doa{background:#0a7d3b}#karar.mavi{background:#1450b8}#karar.emin{background:#a86b00}
 #sinif{min-height:1.4em;margin-top:8px;font-size:20px;font-weight:600;text-align:center}
 #alt{min-height:1.4em;margin-top:2px;font-size:17px;color:#ddd;text-align:center}
 #adimlar{display:flex;gap:6px;margin:12px 0 0;padding:0;list-style:none}
 #adimlar li{flex:1;padding:6px 4px;border-radius:6px;background:var(--kart);color:var(--soluk);font-size:13px;text-align:center}
 #adimlar li.tamam{background:#1f3b2a;color:#bfe8cc}#adimlar li.simdi{background:#3a3220;color:#ffe1a6}
 table{border-collapse:collapse;width:100%}td{padding:4px 6px;border-bottom:1px solid var(--cizgi)}
 #ayrintiTablo{margin-top:14px}#ayrintiTablo td:first-child{color:var(--soluk)}
 .dugmeler{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
 button{padding:9px 13px;font-size:15px;border-radius:8px;border:1px solid #444;background:#2a2a2a;color:#eee;cursor:pointer}
 button:hover{background:#353535}button:focus-visible{outline:2px solid #6aa3ff;outline-offset:2px}
 kbd{padding:1px 5px;border:1px solid #555;border-radius:4px;color:#ccc;font:12px ui-monospace,monospace}
 #bildirim{min-height:1.4em;margin-top:8px;font-size:14px}#bildirim.iyi{color:#7ee2a0}#bildirim.kotu{color:#ff8a80}
 details{margin-top:12px}summary{cursor:pointer;color:var(--soluk)}
 #gecmis{margin-top:6px;font-size:14px}#gecmis td{padding:3px 6px}#gecmis td:first-child{color:var(--soluk)}
 .ipucu{margin-top:12px;font-size:13px;color:var(--soluk)}
 #cikisIpucu{display:none}
 /* Sunum modu (video çekimi, jüri): yalnızca görüntü, karar ve adımlar; teknik ayrıntılar gizli */
 body.sunum header,body.sunum .ayrinti{display:none}
 body.sunum .kap{flex-wrap:nowrap;align-items:center;height:100vh;padding:2vh 2vw}
 body.sunum .goruntu{flex:1 1 auto;max-width:none;display:flex;justify-content:center}
 body.sunum img{width:auto;max-width:100%;max-height:96vh}
 body.sunum .panel{flex:0 0 34vw;max-width:none}
 body.sunum #karar{padding:4vh 1vw;font-size:clamp(40px,5vw,84px)}
 body.sunum #sinif{font-size:clamp(20px,2.2vw,34px)}body.sunum #alt{font-size:clamp(16px,1.6vw,26px)}
 body.sunum #cikisIpucu{display:block;position:fixed;right:12px;bottom:8px;padding:4px 8px;border:0;
  background:transparent;color:#777;font-size:12px;opacity:.5}
 @media (max-width:760px){body.sunum .kap{flex-wrap:wrap;height:auto}body.sunum .panel{flex-basis:100%}}
</style></head><body>
<header><h1>DOA ön kabul · canlı</h1><span id="baglanti">bağlanıyor</span>
<button id="sunumDugme" title="Tam ekran: görüntü ve karar">Sunum modu <kbd>F</kbd></button></header>
<div class="kap">
<div class="goruntu"><img id="akis" src="/akis.mjpg" alt="Kamera görüntüsü"></div>
<div class="panel">
<div id="karar">bağlanıyor</div><div id="sinif"></div><div id="alt"></div>
<ol id="adimlar" aria-label="Karar adımları">
 <li id="adim1">nesne algılandı</li><li id="adim2">sabitleniyor</li><li id="adim3">karar veriliyor</li></ol>
<div class="ayrinti">
<table id="ayrintiTablo">
 <tr><td>Kutu</td><td id="durum">-</td></tr>
 <tr><td>Anlık tahmin</td><td id="anlik">-</td></tr>
 <tr><td>Güven (en yüksek olasılık)</td><td id="guven">-</td></tr>
 <tr><td>Enerji skoru / eşik</td><td id="enerji">-</td></tr>
 <tr><td>Çıkarım (önişleme dahil)</td><td id="ms">-</td></tr>
 <tr><td>Ort. çıkarım (son 100)</td><td id="ort_ms">-</td></tr>
 <tr><td>Kare hızı</td><td id="fps">-</td></tr>
 <tr><td>Sağlayıcı</td><td id="saglayici">-</td></tr>
</table>
<div class="dugmeler"><button id="referansDugme" title="Kutu boşken basın">Boş kutuyu referans al <kbd>R</kbd></button></div>
<div id="bildirim" role="status"></div>
<details open><summary>Son kararlar (<span id="gecmisSayi">0</span>)</summary>
<table id="gecmis"><tbody></tbody></table>
<div class="dugmeler"><button id="kopyalaDugme">Kopyala</button><button id="gecmisSilDugme">Listeyi temizle</button></div>
</details>
<p class="ipucu">Kısayollar: <kbd>R</kbd> boş kutu referansı · <kbd>F</kbd> sunum modu (çıkış: <kbd>F</kbd> ya da <kbd>Esc</kbd>)</p>
</div></div></div>
<button id="cikisIpucu" title="Sunum modundan çık">çıkış: F / Esc</button>
<script>
const KUTU={bos:"boş",hareketli:"nesne oynuyor",sabit:"nesne sabit",bitti:"video bitti",
 yeniden_baglaniyor:"kamera yeniden bağlanıyor",hazirlaniyor:"kamera hazırlanıyor"};
const BEKLEME={bos:"kutu boş",hareketli:"nesne oynuyor",sabit:"inceleniyor",bitti:"video bitti",
 yeniden_baglaniyor:"kamera bağlanıyor",hazirlaniyor:"hazırlanıyor"};
const SINIF={"DOA'ya uygun":"doa","mavi kutuya":"mavi","emin değilim":"emin"};
const ADIM=["nesne algılandı","sabitleniyor","karar veriliyor"];
const y=(v,b)=>v==null?"-":v.toFixed(b);
const yuzde=v=>v==null?"-":"%"+Math.round(100*v);
const SATIRLAR=__SATIRLAR__;
const DURGUN_MS=2000;  // bu süre yeni kare gelmezse işleme döngüsü donmuş sayılır
const GECMIS_EN_FAZLA=10;
const $=i=>document.getElementById(i);
const img=$('akis');
let kopuk=false,sonSira=null,sonDegisim=Date.now(),son=null,sonKayit=null,bildirimZamani=null;
const gecmis=[];
function yaz(i,m){const e=$(i);if(e.textContent!==m)e.textContent=m;}
function temizle(){for(const i of SATIRLAR)yaz(i,"-");yaz('alt',"");yaz('sinif',"");adimlar(0,"");}
function baglanti(sinif,metin){$('baglanti').className=sinif;yaz('baglanti',metin);}
// tamam: biten adım sayısı (0-3); ek: süren adımın yanına yazılan ilerleme ("" ise adım sürmüyor)
function adimlar(tamam,ek){
 for(let i=0;i<ADIM.length;i++){
  const e=$('adim'+(i+1)),simdi=i===tamam&&ek!=="";
  e.className=i<tamam?"tamam":(simdi?"simdi":"");
  const m=ADIM[i]+(simdi?" "+ek:"");if(e.textContent!==m)e.textContent=m;}
}
function bildir(metin,tur){
 const e=$('bildirim');e.textContent=metin;e.className=tur;clearTimeout(bildirimZamani);
 bildirimZamani=setTimeout(()=>{e.textContent="";e.className="";},3000);
}
// Sunucu yeniden başlar ya da ağ kısa süre koparsa görüntü akışı kendini yeniden açar.
function akisiAc(){img.src="/akis.mjpg?t="+Date.now();}
img.onerror=()=>setTimeout(akisiAc,1000);
function ilerleme(d){
 if(d.karar)return adimlar(3,"");
 if(d.durum==="hareketli")return adimlar(1,Math.min(d.sabit_sayac||0,d.sabit_gerekli)+"/"+d.sabit_gerekli);
 if(d.durum==="sabit")return adimlar(2,(d.oy_sayisi||0)+"/"+d.oy_gerekli+" oy");
 adimlar(0,"");
}
function gecmiseEkle(d){
 // Aynı nesnenin kararı bir kez yazılır; karar değişir ya da kutu boşalıp yeni nesne gelirse yeni satır.
 const anahtar=d.karar?d.karar+"|"+(d.kesin_sinif||""):null;
 if(anahtar&&anahtar!==sonKayit){
  gecmis.unshift({saat:new Date().toLocaleTimeString("tr-TR",{hour12:false}),
   sinif:d.kesin_sinif||d.anlik_sinif||"-",karar:d.karar,guven:d.guven});
  if(gecmis.length>GECMIS_EN_FAZLA)gecmis.pop();
  gecmisiCiz();}
 sonKayit=anahtar;
}
function gecmisiCiz(){
 const govde=$('gecmis').tBodies[0];govde.replaceChildren();
 for(const g of gecmis){const tr=govde.insertRow();
  for(const v of [g.saat,g.sinif,g.karar,yuzde(g.guven)])tr.insertCell().textContent=v;}
 yaz('gecmisSayi',String(gecmis.length));
}
function gecmisMetni(){
 return ["saat\\tsınıf\\tkarar\\tgüven",...gecmis.map(g=>[g.saat,g.sinif,g.karar,yuzde(g.guven)].join("\\t"))].join("\\n");
}
function eskiKopyala(metin){
 const t=document.createElement('textarea');t.value=metin;t.setAttribute('readonly','');
 t.style.position='fixed';t.style.opacity='0';document.body.appendChild(t);t.select();
 let ok=false;try{ok=document.execCommand('copy');}catch(h){ok=false;}
 t.remove();return ok;
}
function kopyala(){
 if(!gecmis.length)return bildir("Listede karar yok","kotu");
 const metin=gecmisMetni(),tamam=()=>bildir("✓ "+gecmis.length+" karar panoya kopyalandı","iyi");
 const eski=()=>eskiKopyala(metin)?tamam():bildir("Kopyalanamadı; tabloyu elle seçip kopyalayın","kotu");
 // http://<kart-ip> güvenli bağlam değildir; orada navigator.clipboard yoktur.
 if(navigator.clipboard&&window.isSecureContext)navigator.clipboard.writeText(metin).then(tamam,eski);
 else eski();
}
async function referansAl(){
 if(son&&(son.durum==="hareketli"||son.durum==="sabit")&&!confirm(
  "Kutuda nesne var görünüyor. Referans BOŞ kutudan alınmalı; nesne varken alınırsa nesne zemin sayılır.\\nYine de alınsın mı?"))return;
 try{const r=await fetch('/referans',{method:'POST'});
  bildir(r.ok?"✓ Boş kutu referansı alındı":"✗ Referans alınamadı ("+r.status+")",r.ok?"iyi":"kotu");}
 catch(h){bildir("✗ Referans alınamadı: bağlantı yok","kotu");}
}
function sunum(ac){
 document.body.classList.toggle('sunum',ac);
 const tam=document.fullscreenElement,kok=document.documentElement;
 if(ac&&!tam&&kok.requestFullscreen)kok.requestFullscreen().catch(()=>{});
 if(!ac&&tam&&document.exitFullscreen)document.exitFullscreen().catch(()=>{});
}
document.addEventListener('fullscreenchange',()=>{if(!document.fullscreenElement)document.body.classList.remove('sunum');});
document.addEventListener('keydown',ev=>{
 if(ev.ctrlKey||ev.metaKey||ev.altKey||ev.repeat)return;
 const t=ev.key.toLowerCase();
 if(t==='f'){ev.preventDefault();sunum(!document.body.classList.contains('sunum'));}
 else if(t==='r'){ev.preventDefault();referansAl();}
 else if(ev.key==='Escape'&&document.body.classList.contains('sunum'))sunum(false);
});
$('sunumDugme').onclick=()=>sunum(true);
$('cikisIpucu').onclick=()=>sunum(false);
$('referansDugme').onclick=referansAl;
$('kopyalaDugme').onclick=kopyala;
$('gecmisSilDugme').onclick=()=>{gecmis.length=0;gecmisiCiz();};
async function yenile(){
 const ac=new AbortController();const z=setTimeout(()=>ac.abort(),1000);
 try{const d=await (await fetch('/durum',{signal:ac.signal,cache:'no-store'})).json();
  son=d;
  if(kopuk){kopuk=false;akisiAc();}
  if(d.sira!==sonSira){sonSira=d.sira;sonDegisim=Date.now();}
  const k=$('karar');
  if(d.sira&&d.durum!=="bitti"&&Date.now()-sonDegisim>DURGUN_MS){
   baglanti('durgun',"akış durdu");k.textContent="akış durdu";k.className="";temizle();return;}
  if(d.durum==="bitti")baglanti('',"video bitti");else baglanti('canli',"canlı");
  yaz('karar',d.karar||BEKLEME[d.durum]||"bekleniyor");k.className=SINIF[d.karar]||"";
  yaz('sinif',d.karar&&d.kesin_sinif?d.kesin_sinif+" · güven "+yuzde(d.guven):
   (d.karar&&d.anlik_sinif?"en yakın sınıf: "+d.anlik_sinif:""));
  yaz('alt',d.alt_bilgi||"");
  ilerleme(d);gecmiseEkle(d);
  yaz('durum',KUTU[d.durum]||"-");
  yaz('anlik',d.anlik_sinif?d.anlik_sinif+" → "+d.anlik_karar:"-");
  yaz('guven',yuzde(d.guven));
  yaz('enerji',y(d.enerji,2)+" / "+(d.esik==null?"kapalı":d.esik));
  yaz('ms',d.cikarim_ms==null?"-":y(d.cikarim_ms,1)+" ms");
  yaz('ort_ms',d.ort_cikarim_ms==null?"-":y(d.ort_cikarim_ms,1)+" ms (n="+d.cikarim_sayisi+")");
  yaz('fps',d.fps==null?"-":y(d.fps,1)+" FPS");
  yaz('saglayici',d.saglayici||"-");
 }catch(e){kopuk=true;baglanti('kopuk',"bağlantı yok");const k=$('karar');k.textContent="bağlantı yok";k.className="";temizle();}
 finally{clearTimeout(z);}
}
setInterval(yenile,250);yenile();
</script></body></html>
"""
SAYFA = SAYFA.replace("__SATIRLAR__", json.dumps(list(SATIR_KIMLIKLERI)))


def sunucu_olustur(host: str, port: int, yayin: Yayin, referans_iste: Callable[[], None]) -> ThreadingHTTPServer:
    """Web ekranını sunan HTTP sunucusunu kurar (başlatmaz: serve_forever çağrılmalı)."""

    class Isleyici(BaseHTTPRequestHandler):
        def log_message(self, *_):  # her istek için konsola yazma
            pass

        def _gonder(self, kod: int, tur: str, govde: bytes) -> None:
            self.send_response(kod)
            self.send_header("Content-Type", tur)
            self.send_header("Content-Length", str(len(govde)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(govde)

        def do_GET(self):
            yol = self.path.split("?", 1)[0]
            if yol == "/":
                self._gonder(200, "text/html; charset=utf-8", SAYFA.encode("utf-8"))
            elif yol == "/durum":
                govde = json.dumps(yayin.durum(), ensure_ascii=False).encode("utf-8")
                self._gonder(200, "application/json; charset=utf-8", govde)
            elif yol == "/akis.mjpg":
                self._akis()
            else:
                self._gonder(404, DUZ_METIN, BULUNAMADI)

        def do_POST(self):
            if self.path.split("?", 1)[0] == "/referans":
                referans_iste()
                self._gonder(200, DUZ_METIN, b"tamam")
            else:
                self._gonder(404, DUZ_METIN, BULUNAMADI)

        def _akis(self):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={SINIR.decode()}")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            son = 0
            try:
                while not yayin.kapali:
                    sonraki = yayin.sonraki_kare(son)
                    if sonraki is None:
                        continue
                    son, jpeg = sonraki
                    self.wfile.write(b"--" + SINIR + b"\r\nContent-Type: image/jpeg\r\n"
                                     + f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # tarayıcı sekmeyi kapattı

    sunucu = ThreadingHTTPServer((host, port), Isleyici)
    sunucu.daemon_threads = True
    return sunucu


def kaynak_coz(kamera: str):
    """'0' -> 0 (aygıt numarası); '!' içeren metin GStreamer boru hattı; diğerleri yol/adres."""
    return int(kamera) if kamera.isdigit() else kamera


def kaynak_turu(kaynak) -> str:
    """'kamera' (canlı kaynak: aygıt no, /dev/videoN, GStreamer, ağ akışı) ya da 'dosya'.

    Dosya kendi FPS'inde oynatılır ve sonu vardır; kamera kendi hızında kare verir.
    """
    if isinstance(kaynak, int):
        return "kamera"
    metin = str(kaynak)
    if "!" in metin or metin.startswith("/dev/") or "://" in metin:
        return "kamera"
    return "dosya"


def _bir_ondalik(deger) -> str:
    return "-" if deger is None else f"{deger:.1f}"


def _bekle(sure: float, durdur: threading.Event | None) -> bool:
    """`sure` saniye bekler; beklerken durdurulursa True döner."""
    if durdur is None:
        time.sleep(max(0.0, sure))
        return False
    return durdur.wait(max(0.0, sure))


def gstreamer_destekli(derleme_bilgisi: str) -> bool:
    """cv2.getBuildInformation() metninde GStreamer desteği var mı ('GStreamer: YES ...')."""
    for satir in derleme_bilgisi.splitlines():
        ad, _, deger = satir.partition(":")
        if ad.strip() == "GStreamer":
            return deger.strip().upper().startswith("YES")
    return False


def argumanlar(argv: list[str] | None = None) -> argparse.Namespace:
    """Komut satırını okur ve değerleri sınar (hatalı değerde anlaşılır mesajla 2 koduyla çıkar)."""
    kok = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Canlı DOA ön kabul demosu (yerel web ekranı)")
    ap.add_argument("--kamera", default="0", help="aygıt numarası, /dev/videoN, GStreamer boru hattı ya da video dosyası")
    ap.add_argument("--model", type=Path, default=kok / "model" / "model.onnx")
    ap.add_argument("--artifacts", type=Path, default=kok / "model" / "artifacts")
    ap.add_argument("--siniflar", type=Path, default=kok / "test-seti" / "siniflar.txt")
    ap.add_argument("--esik", type=Path, default=kok / "model" / "esik.json")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--piksel-esigi", type=float, default=25.0,
                    help="bir pikselin 'değişti' sayılması için herhangi bir renk kanalındaki fark (kamera gürültüsünün üstünde)")
    ap.add_argument("--nesne-orani", type=float, default=0.02,
                    help="boş kutuya göre değişen piksel oranı; üstü = nesne var (ışık kutusunda ayarla)")
    ap.add_argument("--hareket-orani", type=float, default=0.01,
                    help="önceki kareye göre değişen piksel oranı; üstü = nesne oynuyor")
    ap.add_argument("--sabit-kare", type=int, default=3, help="çıkarımdan önce kaç kare sabit kalmalı")
    ap.add_argument("--pencere", type=int, default=5, help="oylama penceresi (kare)")
    ap.add_argument("--jpeg-kalite", type=int, default=70)
    ap.add_argument("--isinma-kare", type=int, default=None,
                    help="açılışta atlanacak kare (kamera pozlamayı ayarlarken boş kutu referansı alınmasın); "
                         "varsayılan: kamerada 30, video dosyasında 0")
    ap.add_argument("--tidl-zorunlu", action="store_true",
                    help="TIDL hızlandırıcısı açılamazsa CPU'ya düşme, hatayla çık (O1'de video çekimi için)")
    ap.add_argument("--dongu", action="store_true", help="video dosyası bitince başa sar (deneme için)")
    ap.add_argument("--bitince-cik", action="store_true",
                    help="video dosyası bitince çık (varsayılan: son kareyle yayında kal, Ctrl+C ile çık)")
    ap.add_argument("--tam-kare", action="store_true",
                    help="modele nesne kutusu yerine tüm kareyi ver (karşılaştırma için; doğruluk düşer)")
    a = ap.parse_args(argv)
    kurallar = [
        (a.pencere >= 1, "--pencere en az 1 olmalı"),
        (a.sabit_kare >= 1, "--sabit-kare en az 1 olmalı"),
        (1 <= a.jpeg_kalite <= 100, "--jpeg-kalite 1-100 arasında olmalı"),
        (0 < a.nesne_orani < 1, "--nesne-orani 0 ile 1 arasında olmalı"),
        (0 < a.hareket_orani < 1, "--hareket-orani 0 ile 1 arasında olmalı"),
        (a.piksel_esigi > 0, "--piksel-esigi pozitif olmalı"),
        (a.isinma_kare is None or a.isinma_kare >= 0, "--isinma-kare negatif olamaz"),
        (0 <= a.port <= 65535, "--port 0-65535 arasında olmalı"),
    ]
    for gecerli, mesaj in kurallar:
        if not gecerli:
            ap.error(mesaj)
    return a


def main(argv: list[str] | None = None, durdur: threading.Event | None = None) -> int:
    """`durdur` (testler için): kurulunca döngü Ctrl+C'ye basılmış gibi temizce biter."""
    a = argumanlar(argv)
    try:
        import cv2  # yalnızca canlı demo için; degerlendir.sh OpenCV istemez
    except ImportError:
        print("HATA: OpenCV (cv2) yok; canlı demo için gerekir (degerlendir.sh istemez).\n"
              "  Denetim: python3 -c 'import cv2; print(cv2.__version__)'\n"
              "  O1'de kurulum (karttaki numpy/TIDL bozulmasın): docs/canli_tasarim.md, 'O1'de çalıştırma'",
              file=sys.stderr)
        return 1

    from degerlendir import oturum_ac

    siniflar = [s.strip() for s in a.siniflar.read_text(encoding="utf-8").splitlines() if s.strip()]
    ayar = karar.esik_yukle(a.esik)
    oturum, saglayici = oturum_ac(a.model, a.artifacts)
    if a.tidl_zorunlu and saglayici != "TIDLExecutionProvider":
        print(f"HATA: --tidl-zorunlu verildi ama sağlayıcı {saglayici}; TIDLExecutionProvider açılamadı.\n"
              "  O1'de: sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py ...' "
              f"ve {a.artifacts} klasörünü denetleyin.", file=sys.stderr)
        return 1
    if not model_uygun_mu(oturum, len(siniflar), a.model):
        return 1
    girdi = oturum.get_inputs()[0].name
    kirpma = not a.tam_kare
    kaynak = kaynak_coz(a.kamera)
    gstreamer = isinstance(kaynak, str) and "!" in kaynak
    if gstreamer and not gstreamer_destekli(cv2.getBuildInformation()):
        print("HATA: bu OpenCV GStreamer desteği olmadan derlenmiş; boru hattı açılamaz.\n"
              "  /dev/videoN deneyin ya da GStreamer'lı OpenCV kullanın (pip paketi GStreamer içermez).",
              file=sys.stderr)
        return 1

    # Web sunucusu kameradan önce kurulur: port doluysa kamera hiç açılmaz.
    yayin = Yayin()
    referans_istegi = threading.Event()
    try:
        sunucu = sunucu_olustur(a.host, a.port, yayin, referans_istegi.set)
    except OSError as hata:
        print(f"HATA: {a.host}:{a.port} dinlenemiyor ({hata.strerror or hata}); "
              "başka bir port verin: --port 8081", file=sys.stderr)
        return 1

    def kamera_ac():
        return cv2.VideoCapture(kaynak, cv2.CAP_GSTREAMER) if gstreamer else cv2.VideoCapture(kaynak)

    kap = kamera_ac()
    if not kap.isOpened():
        print(f"HATA: kamera açılamadı: {a.kamera}", file=sys.stderr)
        sunucu.server_close()
        return 1

    ck = CanliKarar(siniflar, ayar, KareKapisi(a.piksel_esigi, a.nesne_orani, a.hareket_orani, a.sabit_kare), Oylama(a.pencere))
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    print(f"saglayici={saglayici} T={ayar['T']} esik={ayar['esik']} kirpma={'acik' if kirpma else 'kapali'} "
          f"web: http://<kart-ip>:{sunucu.server_address[1]}/ (Ctrl+C ile çık)", flush=True)

    # Video dosyası kendi FPS'inde oynatılır (hızlı işlenip saniyeler içinde bitmesin).
    dosya = kaynak_turu(kaynak) == "dosya"
    saat = OynatmaSaati(dosya_fps(kap.get(cv2.CAP_PROP_FPS)), time.perf_counter()) if dosya else None
    fps, onceki_zaman = None, time.perf_counter()
    son_jpeg, dosya_bitti, cikis = None, False, 0
    isinma = a.isinma_kare if a.isinma_kare is not None else (0 if dosya else 30)
    kare_sayisi, baslangic = 0, time.perf_counter()
    okuma = OkumaDenetimi()  # canlı kamerada anlık okuma hatası demoyu kapatmasın
    try:
        while durdur is None or not durdur.is_set():
            ok, kare = kap.read()
            if not ok:
                if dosya and a.dongu and kap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                    saat.sifirla(time.perf_counter())
                    continue
                if dosya:
                    dosya_bitti = True
                    print("Video bitti.", file=sys.stderr)
                    break
                eylem = okuma.basarisiz()
                if eylem == "vazgec":
                    print("HATA: kamera yanıt vermiyor (yeniden açmak da işe yaramadı); bağlantıyı "
                          "denetleyin: ls /dev/video*", file=sys.stderr)
                    cikis = 2
                    break
                if eylem == "yeniden_ac":
                    print("UYARI: kameradan kare gelmiyor; kamera yeniden açılıyor.", file=sys.stderr, flush=True)
                    kap.release()
                    kap = kamera_ac()
                if son_jpeg is not None:
                    yayin.guncelle(son_jpeg, {"durum": "yeniden_baglaniyor", "karar": None, "fps": None,
                                              "saglayici": saglayici, "esik": ayar["esik"], "zaman": time.time()})
                if _bekle(0.03, durdur):
                    break
                continue
            okuma.basarili()
            kare_sayisi += 1
            if isinma > 0:
                # Kamera pozlama/beyaz dengesini ayarlarken: kapıya verilmez, referans olmaz.
                isinma -= 1
                durum = {"durum": "hazirlaniyor", "karar": None}
            else:
                kucuk = cv2.resize(kare, (160, 120))  # renkli: gri, zeminle aynı parlaklıktaki nesneyi kaçırır
                if referans_istegi.is_set():
                    referans_istegi.clear()
                    ck.kapi.referans_al(kucuk)
                # Model yalnızca nesne sabitken, isle() içinde bu karede ve nesne kutusunda çağrılır.
                durum = ck.isle(kucuk, lambda kutu, bgr=kare: oturum.run(
                    None, {girdi: model_girdisi(bgr, kutu, kirpma)})[0])
                kutu_ciz(kare, durum["kutu"] if kirpma else None)

            simdi = time.perf_counter()
            anlik_fps = 1.0 / max(simdi - onceki_zaman, 1e-6)
            fps = anlik_fps if fps is None else 0.9 * fps + 0.1 * anlik_fps
            onceki_zaman = simdi
            durum.update(fps=fps, saglayici=saglayici, esik=ayar["esik"], zaman=time.time())
            ok, jpeg = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_kalite])
            if ok:
                son_jpeg = jpeg.tobytes()
                yayin.guncelle(son_jpeg, durum)
            if saat is not None:
                bekleme, atla = saat.sonraki(time.perf_counter())
                for _ in range(atla):  # işleme yavaş kaldı: zamanı geçmiş kareleri atla
                    if not kap.grab():
                        break
                if _bekle(bekleme, durdur):
                    break
        if dosya_bitti and not a.bitince_cik and son_jpeg is not None:
            # Sayfa "bağlantı yok"a düşmesin: son kare ve "video bitti" durumu yayında kalır.
            yayin.guncelle(son_jpeg, {"durum": "bitti", "karar": None, "fps": None,
                                      "saglayici": saglayici, "esik": ayar["esik"], "zaman": time.time()})
            print("Yayın açık; çıkmak için Ctrl+C.", file=sys.stderr, flush=True)
            while not _bekle(0.5, durdur):
                pass
    except KeyboardInterrupt:
        pass
    finally:
        yayin.kapat()
        sunucu.shutdown()
        kap.release()
        ist, gecen = ck.istatistik, time.perf_counter() - baslangic
        print(f"Özet: kare={kare_sayisi} cikarim={ist.sayi} ort_ms={_bir_ondalik(ist.ortalama())} "
              f"p95_ms={_bir_ondalik(ist.p95())} ort_fps={_bir_ondalik(kare_sayisi / gecen if gecen > 0 else None)} "
              f"saglayici={saglayici}", flush=True)
    return cikis


if __name__ == "__main__":
    sys.exit(main())
