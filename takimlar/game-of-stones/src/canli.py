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

Web uç noktaları: /  (sayfa), /akis.mjpg (MJPEG görüntü), /kare.jpg (son kare; /?tunel bunu kullanır),
/durum (JSON), POST /referans.
"""
from __future__ import annotations

import argparse
import json
import secrets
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
from canli_mantik import (CanliKarar, KareHizi, KareKapisi, OkumaDenetimi, OynatmaSaati, Oylama,  # noqa: E402
                          dosya_fps, kirp, kutu_pikselleri)

SINIR = b"kare"
DUZ_METIN = "text/plain; charset=utf-8"
BULUNAMADI = "bulunamadı".encode("utf-8")
KARE_YOK = "henüz kare yok".encode("utf-8")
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
        # Sunucu yeniden başlayınca nesne_no 1'den başlar; sayfa eski kayıtlarla karıştırmasın.
        self._oturum = secrets.token_hex(4)

    def guncelle(self, jpeg: bytes, durum: dict) -> None:
        with self._kosul:
            self._jpeg, self._durum = jpeg, dict(durum)
            self._sira += 1
            self._kosul.notify_all()

    def son_kare(self) -> bytes | None:
        with self._kosul:
            return self._jpeg

    def durum(self) -> dict:
        """Son durum; `sira` her yeni karede artar (sayfa donmuş akışı buradan anlar)."""
        with self._kosul:
            return {**self._durum, "sira": self._sira, "oturum": self._oturum}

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
 :root{--zemin:#16181d;--kart:#1e2128;--cizgi:#2a2e37;--metin:#e5e7eb;--soluk:#9ca3af;--sonuk:#6b7280;
  --doa:#0a7d3b;--mavi:#1450b8;--emin:#a86b00;--kabul:#24476f;--ret:#3a2a12;--esik:#f59e0b;--deger:#60a5fa;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
 *{box-sizing:border-box}
 body{margin:0;background:var(--zemin);color:var(--metin);font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
 .mono{font-family:var(--mono)}
 header{display:flex;align-items:center;gap:12px;padding:10px 16px;border-bottom:1px solid var(--cizgi)}
 header h1{font-size:16px;font-weight:600;margin:0;flex:1}
 #baglanti{font:13px var(--mono);color:var(--soluk);white-space:nowrap}
 #baglanti::before{content:"●";margin-right:6px;color:var(--sonuk)}
 #baglanti.canli::before{color:#22c55e}#baglanti.kopuk::before{color:#ef4444}#baglanti.durgun::before{color:var(--esik)}
 .kap{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(300px,1fr);gap:16px;padding:16px;max-width:1280px;margin:0 auto}
 .sol,.sag{display:flex;flex-direction:column;gap:12px;min-width:0}
 img{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;border-radius:10px;background:#000}
 .kart{background:var(--kart);border-radius:10px;padding:10px 12px}
 .kartBaslik{display:flex;justify-content:space-between;gap:8px;font-size:12px;color:var(--soluk)}
 .kartBaslik .mono{color:var(--metin)}
 .kararSatir{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
 #karar{font-size:30px;font-weight:700;line-height:1.15;padding:8px 18px;border-radius:12px;background:var(--cizgi);color:#fff}
 #karar.doa{background:var(--doa)}#karar.mavi{background:var(--mavi)}#karar.emin{background:var(--emin)}
 #sinif{font-size:15px;color:var(--soluk)}
 #alt{min-height:1.4em;font-size:14px;color:#d1d5db}
 #adimlar{display:flex;flex-wrap:wrap;gap:4px 14px;margin:0;padding:0;list-style:none;font:12px var(--mono);color:#4b5563}
 #adimlar li::before{content:"○ "}
 #adimlar li.tamam{color:#22c55e}#adimlar li.tamam::before{content:"✓ "}
 #adimlar li.simdi{color:var(--esik)}#adimlar li.simdi::before{content:"• "}
 .olcek{position:relative;height:10px;border-radius:5px;margin:10px 0 4px;background:var(--ret)}
 #kabulBolge{position:absolute;left:0;top:0;bottom:0;width:0;border-radius:5px 0 0 5px;background:var(--kabul)}
 #esikIsaret{position:absolute;top:-4px;bottom:-4px;width:2px;margin-left:-1px;background:var(--esik)}
 #enerjiNokta{position:absolute;top:-3px;width:16px;height:16px;margin-left:-8px;border-radius:50%;
  background:var(--deger);border:2px solid var(--kart);transition:left .2s}
 #enerjiNokta.ret{background:var(--esik)}
 .olcekEtiket{display:flex;justify-content:space-between;font-size:11px;color:var(--sonuk)}
 .ikili{display:grid;grid-template-columns:1fr 1fr;gap:10px}
 .cubuk{height:6px;border-radius:3px;background:var(--cizgi);margin-top:8px;overflow:hidden}
 #guvenCubuk{height:100%;width:0;background:#22c55e;transition:width .2s}
 #cizgi{display:block;width:100%;height:26px;margin-top:6px}
 .kucuk{font-size:11px;color:var(--soluk);margin-top:2px}
 .durumSatiri{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;color:var(--sonuk)}
 .durumSatiri span span{color:var(--metin)}
 .gecmisBaslik{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--soluk)}
 .gecmisBaslik span{flex:1}
 #gecmis{display:flex;flex-wrap:wrap;gap:6px;min-height:24px;font:12px var(--mono)}
 .cip{padding:3px 8px;border-radius:6px;border:1px solid var(--cizgi);color:var(--soluk)}
 .cip.doa{background:#0d2a1b;color:#b7f0cd;border-color:#1f8a4c}
 .cip.mavi{background:#10243f;color:#c7d7ff;border-color:#2f6fc0}
 .cip.emin{background:#2e2108;color:#fde3a7;border-color:#b7791f}
 .dugmeler{display:flex;flex-wrap:wrap;gap:8px}
 button{padding:7px 12px;font:14px system-ui,sans-serif;border-radius:8px;border:1px solid #3a3f4b;background:var(--kart);color:var(--metin);cursor:pointer}
 button:hover{background:#262a33}button:focus-visible{outline:2px solid var(--deger);outline-offset:2px}
 button.kucukDugme{padding:3px 9px;font-size:12px}
 kbd{padding:0 5px;border:1px solid #4b5563;border-radius:4px;color:#d1d5db;font:11px var(--mono)}
 #bildirim{min-height:1.3em;font-size:13px}#bildirim.iyi{color:#86efac}#bildirim.kotu{color:#fca5a5}
 .ipucu{margin:0;font-size:12px;color:var(--sonuk)}
 #cikisIpucu{display:none}
 @media (max-width:760px){.kap{grid-template-columns:1fr;padding:12px}#karar{font-size:26px}
  /* dar ekranda sıra: görüntü, karar paneli, son kararlar */
  .sol{display:contents}.sol>img{order:1}.sag{order:2}.sol>.ayrinti{order:3}}
 /* Sunum modu (video çekimi, jüri): görüntü, karar, adımlar ve enerji ölçeği kalır; teknik ayrıntılar gizlenir */
 body.sunum header,body.sunum .ayrinti{display:none}
 body.sunum .ikili.ayrinti{display:grid}body.sunum .durumSatiri.ayrinti{display:flex}
 body.sunum .kap{max-width:none;height:100vh;align-items:center;padding:2vh 2vw;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr)}
 body.sunum img{max-height:94vh}
 body.sunum #karar{font-size:clamp(36px,4.6vw,80px);padding:2vh 2vw}
 body.sunum #sinif{font-size:clamp(16px,1.7vw,28px)}
 body.sunum #alt{font-size:clamp(15px,1.5vw,24px)}
 body.sunum #adimlar{font-size:clamp(12px,1.1vw,18px)}
 body.sunum #cikisIpucu{display:block;position:fixed;right:12px;bottom:8px;padding:2px 8px;border:0;background:transparent;color:#4b5563;font-size:12px}
 @media (max-width:760px){body.sunum .kap{grid-template-columns:1fr;height:auto}}
</style></head><body>
<header><h1>DOA ön kabul · canlı</h1><span id="baglanti">bağlanıyor</span>
<button id="sunumDugme" title="Tam ekran: görüntü, karar ve enerji ölçeği">Sunum modu <kbd>F</kbd></button></header>
<main class="kap">
<section class="sol">
 <img id="akis" alt="Kamera görüntüsü">
 <div class="ayrinti">
  <div class="gecmisBaslik"><span>Son kararlar (<span id="gecmisSayi">0</span>)</span>
   <button id="kopyalaDugme" class="kucukDugme">Kopyala</button><button id="gecmisSilDugme" class="kucukDugme">Temizle</button></div>
  <div id="gecmis" aria-label="Son kararlar"></div>
 </div>
</section>
<section class="sag">
 <div class="kararSatir"><div id="karar" aria-live="polite">bağlanıyor</div><span id="sinif" class="mono"></span></div>
 <div id="alt"></div>
 <ol id="adimlar" aria-label="Karar adımları">
  <li id="adim1">nesne algılandı</li><li id="adim2">sabitleniyor</li><li id="adim3">karar veriliyor</li></ol>
 <div class="kart">
  <div class="kartBaslik"><span>enerji skoru / eşik</span><span id="enerji" class="mono">-</span></div>
  <div class="olcek" id="enerjiCubuk"><div id="kabulBolge"></div><div id="esikIsaret"></div><div id="enerjiNokta" hidden></div></div>
  <div class="olcekEtiket"><span>← emin (kabul)</span><span>sınıf dışı olabilir →</span></div>
 </div>
 <div class="ikili ayrinti">
  <div class="kart"><div class="kartBaslik"><span>güven (en yüksek olasılık)</span><span id="guven" class="mono">-</span></div>
   <div class="cubuk"><div id="guvenCubuk"></div></div></div>
  <div class="kart"><div class="kartBaslik"><span>çıkarım (son 30)</span><span id="ms" class="mono">-</span></div>
   <svg id="cizgi" viewBox="0 0 100 24" preserveAspectRatio="none" aria-hidden="true"><polyline id="cizgiYol" points=""
    fill="none" stroke="#60a5fa" stroke-width="1.5" vector-effect="non-scaling-stroke"/></svg>
   <div class="kucuk mono" id="ort_ms">-</div></div>
 </div>
 <div class="durumSatiri mono ayrinti">
  <span>kutu: <span id="durum">-</span></span><span>anlık: <span id="anlik">-</span></span>
  <span id="fps">-</span><span>sağlayıcı: <span id="saglayici">-</span></span></div>
 <div class="dugmeler ayrinti"><button id="referansDugme" title="Kutu boşken basın">Boş kutuyu referans al <kbd>R</kbd></button></div>
 <div id="bildirim" role="status"></div>
 <p class="ipucu ayrinti">Kısayollar: <kbd>R</kbd> boş kutu referansı · <kbd>F</kbd> sunum modu (çıkış: <kbd>F</kbd> ya da <kbd>Esc</kbd>)</p>
</section>
</main>
<button id="cikisIpucu" title="Sunum modundan çık">çıkış: F / Esc</button>
<script id="yardimcilar">
// Saf hesaplar (DOM'a dokunmaz; tests/test_canli_web.py node ile çalıştırır).
// Enerji ölçeği: eşiğin 2 birim solu ile 1 birim sağı; sol = düşük enerji = daha emin.
const OLCEK_SOL=2,OLCEK_SAG=1;
// Tünel modunda iki kare isteği arası en az 40 ms (en çok 25 FPS); yavaş bağlantıda beklenmez.
function kareBekleme(gecenMs){return Math.max(0,40-gecenMs);}
function enerjiKonum(e,esik){
 if(e==null||!Number.isFinite(e))return null;
 const alt=esik==null?-4:esik-OLCEK_SOL,ust=esik==null?0:esik+OLCEK_SAG;
 return Math.max(0,Math.min(100,(e-alt)/(ust-alt)*100));
}
// SVG çizgisi için "x,y x,y ..." (viewBox 0 0 100 24; büyük değer yukarıda)
function cizgiNoktalari(dizi){
 if(dizi.length<2)return "";
 const ust=(Math.max(...dizi)*1.15)||1;
 return dizi.map((v,i)=>(i/(dizi.length-1)*100).toFixed(1)+","+(23-v/ust*21).toFixed(1)).join(" ");
}
// "Son kararlar": her nesneye (sunucu oturumu + nesne_no) tek kayıt. son = son kayıt, d = /durum.
// Döner: "ekle" (yeni nesne), "guncelle" (aynı nesnenin kararı değişti) ya da null.
function gecmisIslemi(son,d){
 if(!d.karar)return null;
 if(!son||son.oturum!==d.oturum||son.nesne_no!==d.nesne_no)return "ekle";
 return son.karar===d.karar&&son.sinif===(d.kesin_sinif||d.anlik_sinif||"-")?null:"guncelle";
}
</script>
<script>
const KUTU={bos:"boş",hareketli:"nesne oynuyor",sabit:"nesne sabit",buyuk_degisim:"büyük değişim",bitti:"video bitti",
 yeniden_baglaniyor:"kamera yeniden bağlanıyor",hazirlaniyor:"kamera hazırlanıyor"};
const BEKLEME={bos:"kutu boş",hareketli:"nesne oynuyor",sabit:"inceleniyor",buyuk_degisim:"kadrajda büyük değişim",bitti:"video bitti",
 yeniden_baglaniyor:"kamera bağlanıyor",hazirlaniyor:"hazırlanıyor"};
const SINIF={"DOA'ya uygun":"doa","mavi kutuya":"mavi","emin değilim":"emin"};
const KISA={"DOA'ya uygun":"DOA","mavi kutuya":"mavi","emin değilim":"emin değil"};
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
function temizle(){for(const i of SATIRLAR)yaz(i,"-");yaz('alt',"");yaz('sinif',"");adimlar(0,"");olcekCiz(null,null);guvenCiz(null);$('cizgiYol').setAttribute('points','');}
function baglanti(sinif,metin){$('baglanti').className=sinif;yaz('baglanti',metin);}
// tamam: biten adım sayısı (0-3); ek: süren adımın yanına yazılan ilerleme ("" ise adım sürmüyor)
function adimlar(tamam,ek){
 for(let i=0;i<ADIM.length;i++){
  const e=$('adim'+(i+1)),simdi=i===tamam&&ek!=="";
  e.className=i<tamam?"tamam":(simdi?"simdi":"");
  const m=ADIM[i]+(simdi?" "+ek:"");if(e.textContent!==m)e.textContent=m;}
}
function olcekCiz(e,esik){
 const sinir=enerjiKonum(esik,esik),nokta=$('enerjiNokta'),k=enerjiKonum(e,esik);
 $('kabulBolge').style.width=(sinir==null?0:sinir)+"%";
 $('esikIsaret').hidden=sinir==null;if(sinir!=null)$('esikIsaret').style.left=sinir+"%";
 nokta.hidden=k==null;
 if(k!=null){nokta.style.left=k+"%";nokta.className=esik!=null&&e>esik?"ret":"";}
}
function guvenCiz(g){$('guvenCubuk').style.width=(g==null?0:Math.round(100*g))+"%";}
function cizgiCiz(d){
 // Sunucu son 30 çıkarımın süresini gönderir (yoklama aralığındaki tepeler de görünür).
 if(Array.isArray(d.son_cikarim_ms))$('cizgiYol').setAttribute('points',cizgiNoktalari(d.son_cikarim_ms));
}
function bildir(metin,tur){
 const e=$('bildirim');e.textContent=metin;e.className=tur;clearTimeout(bildirimZamani);
 bildirimZamani=setTimeout(()=>{e.textContent="";e.className="";},3000);
}
// Görüntü akışı. Sunucu yeniden başlar ya da ağ kısa süre koparsa kendini yeniden açar.
// /?tunel: SSH tüneli gibi yavaş bağlantıda MJPEG kareleri yolda birikir, görüntü saniyelerce geride
// kalır. Bu modda kare gelmeden yenisi istenmez: FPS düşer, görüntü güncel kalır.
const TUNEL=new URLSearchParams(location.search).has('tunel');
let akisZamani=0,kareIptal=null,kareAdresi="";
function akisiErtele(ms){clearTimeout(akisZamani);akisZamani=setTimeout(akisiAc,ms);}
function akisiAc(){
 clearTimeout(akisZamani);
 if(TUNEL)kareAl();else img.src="/akis.mjpg?t="+Date.now();
}
async function kareAl(){
 if(kareIptal)kareIptal.abort();  // bağlantı dönünce takılı kalan eski istek bırakılır
 const ac=kareIptal=new AbortController(),bas=Date.now();let bekle=1000;
 try{
  const r=await fetch("/kare.jpg?t="+bas,{signal:ac.signal,cache:'no-store'});
  if(r.ok){
   // Önce arka planda çözülür: doğrudan img.src verilirse yavaş hatta görüntü titrer.
   const adres=URL.createObjectURL(await r.blob()),on=new Image();on.src=adres;await on.decode();
   img.src=adres;URL.revokeObjectURL(kareAdresi);kareAdresi=adres;bekle=kareBekleme(Date.now()-bas);
  }
 }catch{/* kare gelmedi: 1 sn sonra yeniden istenir */}
 if(!ac.signal.aborted)akisiErtele(bekle);
}
img.onerror=()=>akisiErtele(1000);
akisiAc();
function ilerleme(d){
 if(d.karar)return adimlar(3,"");
 if(d.durum==="hareketli")return adimlar(1,Math.min(d.sabit_sayac||0,d.sabit_gerekli)+"/"+d.sabit_gerekli);
 if(d.durum==="sabit")return adimlar(2,(d.oy_sayisi||0)+"/"+d.oy_gerekli+" oy");
 adimlar(0,"");
}
function gecmiseEkle(d){
 // Her nesneye tek kayıt: kıpırdama, oy titremesi ya da kamera aksaması yeni kayıt açmaz;
 // aynı nesnenin kararı değişirse kaydı güncellenir. Liste silinse de son kayıt hatırlanır.
 const islem=gecmisIslemi(sonKayit,d);
 if(!islem)return;
 const bilgi={oturum:d.oturum,nesne_no:d.nesne_no,sinif:d.kesin_sinif||d.anlik_sinif||"-",karar:d.karar,guven:d.guven};
 if(islem==="guncelle")Object.assign(sonKayit,bilgi);
 else{sonKayit={saat:new Date().toLocaleTimeString("tr-TR",{hour12:false}),...bilgi};
  gecmis.unshift(sonKayit);
  if(gecmis.length>GECMIS_EN_FAZLA)gecmis.pop();}
 gecmisiCiz();
}
function gecmisiCiz(){
 const kutu=$('gecmis');kutu.replaceChildren();
 for(const g of gecmis){const c=document.createElement('span');
  c.className='cip '+(SINIF[g.karar]||"");c.title=g.saat+" · "+g.sinif+" · "+g.karar+" · güven "+yuzde(g.guven);
  c.textContent=g.saat.slice(0,5)+" "+g.sinif+" → "+(KISA[g.karar]||g.karar);kutu.appendChild(c);}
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
 const eski=()=>eskiKopyala(metin)?tamam():bildir("Kopyalanamadı; listeyi elle seçip kopyalayın","kotu");
 // http://<kart-ip> güvenli bağlam değildir; orada navigator.clipboard yoktur.
 if(navigator.clipboard&&window.isSecureContext)navigator.clipboard.writeText(metin).then(tamam,eski);
 else eski();
}
async function referansAl(){
 // Sunumda onay penceresi açılmaz: tarayıcı pencere açınca tam ekrandan çıkar, kayıt bozulur.
 const sunumda=document.body.classList.contains('sunum'),durum=son&&son.durum;
 if(durum==="hareketli"||durum==="sabit"){
  if(sunumda)return bildir("✗ Kutuda nesne var; referans boş kutudan alınır","kotu");
  if(!confirm("Kutuda nesne var görünüyor. Referans BOŞ kutudan alınmalı; nesne varken alınırsa nesne zemin sayılır.\\nYine de alınsın mı?"))return;}
 // Büyük değişim ışıktan da olabilir, kişiden de; ışık değiştiyse tek çare referanstır. Sunumda sorulmadan alınır.
 else if(durum==="buyuk_degisim"&&!sunumda&&!confirm("Kadrajda büyük değişim var. Sahnede kişi, el ya da nesne yoksa (ışık değiştiyse) referans alınmalı.\\nSahne boş mu, alınsın mı?"))return;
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
  // video bittiyse ya da kamera yeniden bağlanıyorsa (okuma takılı) kare gelmemesi beklenen durumdur
  if(d.sira&&d.durum!=="bitti"&&d.durum!=="yeniden_baglaniyor"&&Date.now()-sonDegisim>DURGUN_MS){
   baglanti('durgun',"akış durdu");k.textContent="akış durdu";k.className="";temizle();return;}
  if(d.durum==="bitti")baglanti('',"video bitti");else baglanti('canli',"canlı");
  yaz('karar',d.karar||BEKLEME[d.durum]||"bekleniyor");k.className=SINIF[d.karar]||"";
  yaz('sinif',d.karar&&d.kesin_sinif?d.kesin_sinif+" · güven "+yuzde(d.guven):
   (d.karar&&d.anlik_sinif?"en yakın sınıf: "+d.anlik_sinif:""));
  yaz('alt',d.alt_bilgi||"");
  ilerleme(d);gecmiseEkle(d);cizgiCiz(d);
  olcekCiz(d.enerji,d.esik);guvenCiz(d.guven);
  yaz('durum',KUTU[d.durum]||"-");
  yaz('anlik',d.anlik_sinif?d.anlik_sinif+" → "+d.anlik_karar:"-");
  yaz('guven',yuzde(d.guven));
  yaz('enerji',y(d.enerji,2)+" / "+(d.esik==null?"kapalı":d.esik));
  yaz('ms',d.cikarim_ms==null?"-":y(d.cikarim_ms,1)+" ms");
  yaz('ort_ms',d.ort_cikarim_ms==null?"-":"ort "+y(d.ort_cikarim_ms,1)+" · p95 "+y(d.p95_cikarim_ms,1)+" ms (n="+d.cikarim_sayisi+")");
  yaz('fps',d.fps==null?"-":y(d.fps,1)+" FPS");
  yaz('saglayici',d.saglayici||"-");
 }catch(e){kopuk=true;baglanti('kopuk',"bağlantı yok");const k=$('karar');k.textContent="bağlantı yok";k.className="";temizle();}
 finally{clearTimeout(z);}
}
setInterval(yenile,250);yenile();
</script></body></html>
"""
SAYFA = SAYFA.replace("__SATIRLAR__", json.dumps(list(SATIR_KIMLIKLERI)))


def _windows() -> bool:
    return sys.platform == "win32"


class _Sunucu(ThreadingHTTPServer):
    def __init__(self, adres, isleyici):
        # Windows'ta SO_REUSEADDR, ikinci bir canli.py'nin dolu porta sessizce bağlanmasına izin verir
        # ("port dolu" yerine yanıltıcı "kamera açılamadı" görülür). Orada kapatılır: ikinci bağlama
        # WSAEADDRINUSE ile reddedilir. Bağlamadan önce okunduğu için kurucuda ayarlanır.
        if _windows():
            self.allow_reuse_address = False
        super().__init__(adres, isleyici)


def sunucu_olustur(host: str, port: int, yayin: Yayin, referans_iste: Callable[[], None]) -> ThreadingHTTPServer:
    """Web ekranını sunan HTTP sunucusunu kurar (başlatmaz: serve_forever çağrılmalı)."""

    class Isleyici(BaseHTTPRequestHandler):
        def log_message(self, *_):  # her istek için konsola yazma
            pass

        def _gonder(self, kod: int, tur: str, govde: bytes) -> None:
            try:
                self.send_response(kod)
                self.send_header("Content-Type", tur)
                self.send_header("Content-Length", str(len(govde)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(govde)
            except ConnectionError:
                pass  # sayfa yenilendi ya da kapandı; /durum isteği yarıda kaldı

        def do_GET(self):
            yol = self.path.split("?", 1)[0]
            if yol == "/":
                self._gonder(200, "text/html; charset=utf-8", SAYFA.encode("utf-8"))
            elif yol == "/durum":
                govde = json.dumps(yayin.durum(), ensure_ascii=False).encode("utf-8")
                self._gonder(200, "application/json; charset=utf-8", govde)
            elif yol == "/akis.mjpg":
                self._akis()
            elif yol == "/kare.jpg":
                jpeg = yayin.son_kare()
                if jpeg is None:
                    self._gonder(503, DUZ_METIN, KARE_YOK)
                else:
                    self._gonder(200, "image/jpeg", jpeg)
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
            except ConnectionError:
                pass  # tarayıcı sekmeyi kapattı (Windows'ta ConnectionAbortedError gelir)

    sunucu = _Sunucu((host, port), Isleyici)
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
    ap.add_argument("--kutu-alan-siniri", type=float, default=0.85,
                    help="nesne kutusu (paysız) karenin bu oranından büyükse modele verilmez: ışık değişimi, "
                         "gürültü ya da kameraya çok yakın kişi (1 = kapalı)")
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
        (0 < a.kutu_alan_siniri <= 1, "--kutu-alan-siniri 0'dan büyük, en çok 1 olmalı"),
    ]
    for gecerli, mesaj in kurallar:
        if not gecerli:
            ap.error(mesaj)
    return a


def konsolu_guvenli_yap(*akislar) -> None:
    """Windows'ta çıktı dosyaya/boruya yönlendirilince akış cp1252 olabilir; Türkçe harfler (ı, ş, ğ)
    UnicodeEncodeError ile demoyu çökertmesin: kodlanamayan harf '?' yazılır."""
    for akis in akislar:
        if hasattr(akis, "reconfigure"):
            akis.reconfigure(errors="replace")


def _cv2_yukle():
    """OpenCV modülü; yoksa hata yazar ve None döner (degerlendir.sh OpenCV istemez)."""
    try:
        import cv2  # yalnızca canlı demo için
    except ImportError:
        print("HATA: OpenCV (cv2) yok; canlı demo için gerekir (degerlendir.sh istemez).\n"
              "  Denetim: python3 -c 'import cv2; print(cv2.__version__)'\n"
              "  O1'de kurulum (karttaki numpy/TIDL bozulmasın): docs/canli_tasarim.md, 'O1'de çalıştırma'",
              file=sys.stderr)
        return None
    return cv2


def _model_hazirla(a: argparse.Namespace):
    """(siniflar, eşik ayarı, ONNX oturumu, sağlayıcı); model kullanılamazsa hata yazar, None döner."""
    from degerlendir import oturum_ac

    siniflar = [s.strip() for s in a.siniflar.read_text(encoding="utf-8").splitlines() if s.strip()]
    ayar = karar.esik_yukle(a.esik)
    oturum, saglayici = oturum_ac(a.model, a.artifacts)
    if a.tidl_zorunlu and saglayici != "TIDLExecutionProvider":
        print(f"HATA: --tidl-zorunlu verildi ama sağlayıcı {saglayici}; TIDLExecutionProvider açılamadı.\n"
              "  O1'de: sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py ...' "
              f"ve {a.artifacts} klasörünü denetleyin.", file=sys.stderr)
        return None
    if not model_uygun_mu(oturum, len(siniflar), a.model):
        return None
    return siniflar, ayar, oturum, saglayici


def _kaynak_hazirla(a: argparse.Namespace, cv2):
    """(kaynak, GStreamer boru hattı mı); OpenCV bu boru hattını açamıyorsa hata yazar, None döner."""
    kaynak = kaynak_coz(a.kamera)
    gstreamer = isinstance(kaynak, str) and "!" in kaynak
    if gstreamer and not gstreamer_destekli(cv2.getBuildInformation()):
        print("HATA: bu OpenCV GStreamer desteği olmadan derlenmiş; boru hattı açılamaz.\n"
              "  /dev/videoN deneyin ya da GStreamer'lı OpenCV kullanın (pip paketi GStreamer içermez).",
              file=sys.stderr)
        return None
    return kaynak, gstreamer


def _sunucu_kur(a: argparse.Namespace, yayin: Yayin, referans_iste: Callable[[], None]):
    """Web sunucusu; port dinlenemiyorsa hata yazar, None döner."""
    try:
        return sunucu_olustur(a.host, a.port, yayin, referans_iste)
    except OSError as hata:
        print(f"HATA: {a.host}:{a.port} dinlenemiyor ({hata.strerror or hata}); "
              "başka bir port verin: --port 8081", file=sys.stderr)
        return None


class CanliDongu:
    """Kare okuma → (ısınma | kapı + model) → yayın → video hızı döngüsü ve sayaçları.

    `kamera_ac()` yeni bir VideoCapture döndürür (takılan kamera yeniden açılırken de kullanılır);
    `cikarim(bgr, kutu)` modelin ham logitlerini döndürür.
    """

    def __init__(self, a: argparse.Namespace, cv2, kap, kamera_ac: Callable, ck: CanliKarar,
                 cikarim: Callable, yayin: Yayin, referans_istegi: threading.Event, saglayici: str,
                 durdur: threading.Event | None):
        self.a, self.cv2, self.kap, self.kamera_ac = a, cv2, kap, kamera_ac
        self.ck, self.cikarim, self.yayin, self.referans_istegi = ck, cikarim, yayin, referans_istegi
        self.saglayici, self.durdur = saglayici, durdur
        self.kirpma = not a.tam_kare
        # Video dosyası kendi FPS'inde oynatılır (hızlı işlenip saniyeler içinde bitmesin).
        self.dosya = kaynak_turu(kaynak_coz(a.kamera)) == "dosya"
        self.saat = OynatmaSaati(dosya_fps(kap.get(cv2.CAP_PROP_FPS)), time.perf_counter()) if self.dosya else None
        self.kare_hizi = KareHizi()  # son 30 karenin zaman damgasından; yetişme anlarında şişmez
        self.okuma = OkumaDenetimi()  # canlı kamerada anlık okuma hatası demoyu kapatmasın
        varsayilan_isinma = 0 if self.dosya else 30  # video dosyasında pozlama oturmuş gelir
        self.ilk_isinma = a.isinma_kare if a.isinma_kare is not None else varsayilan_isinma
        self.isinma = self.ilk_isinma
        self.son_jpeg: bytes | None = None
        self.dosya_bitti, self.cikis = False, 0
        self.kare_sayisi, self.sarma_sonrasi = 0, 0  # toplam / dosyanın başından (ya da son başa sarıştan) beri
        self.baslangic, self.isleme_bitti = time.perf_counter(), None

    def ara_durum(self, ad: str) -> dict:
        """Kare işlenmeyen durumların (ısınma, video bitti, kamera yeniden bağlanıyor) yayın durumu.
        Ortalama/p95 çıkarım süresi ekrandan kaybolmasın diye istatistik de eklenir."""
        ist = self.ck.istatistik
        return {"durum": ad, "karar": None, "fps": None, "saglayici": self.saglayici, "esik": self.ck.esik,
                "zaman": time.time(), "ort_cikarim_ms": ist.ortalama(), "p95_cikarim_ms": ist.p95(),
                "cikarim_sayisi": ist.sayi, "nesne_no": self.ck.nesne_no, "son_cikarim_ms": self.ck.son_sureler()}

    def calistir(self) -> int:
        """Döngüyü çalıştırır; çıkış kodunu döndürür (0 olağan, 1 okunamayan video, 2 kamera yanıtsız)."""
        try:
            self._dongu()
            self.isleme_bitti = time.perf_counter()  # özetteki ort_fps yayında bekleme süresini saymasın
            self._bitince_yayinda_kal()
        except KeyboardInterrupt:
            pass  # Ctrl+C olağan çıkış; özet main'in finally'sinde yazılır
        return self.cikis

    def _durdu(self) -> bool:
        return self.durdur is not None and self.durdur.is_set()

    def _dongu(self) -> None:
        while not self._durdu():
            ok, kare = self.kap.read()
            if not ok:
                if self._okunamadi():
                    return
                continue
            self.okuma.basarili()
            self.kare_sayisi += 1
            self.sarma_sonrasi += 1
            self._kare_isle(kare)
            if self._hizla():
                return

    def _okunamadi(self) -> bool:
        """Kare gelmedi. True dönerse döngü biter."""
        if self.dosya:
            return self._dosya_sonu()
        eylem = self.okuma.basarisiz()
        if eylem == "vazgec":
            print("HATA: kamera yanıt vermiyor (yeniden açmak da işe yaramadı); bağlantıyı "
                  "denetleyin: ls /dev/video*", file=sys.stderr)
            self.cikis = 2
            return True
        if eylem == "yeniden_ac":
            print("UYARI: kameradan kare gelmiyor; kamera yeniden açılıyor.", file=sys.stderr, flush=True)
            self.kap.release()
            self.kap = self.kamera_ac()
            self.isinma = self.ilk_isinma  # yeniden açılan kamera da pozlamayı karanlıktan başlayıp ayarlar
        if self.son_jpeg is not None:
            self.yayin.guncelle(self.son_jpeg, self.ara_durum("yeniden_baglaniyor"))
        return _bekle(0.03, self.durdur)

    def _dosya_sonu(self) -> bool:
        """Video dosyasından kare gelmedi. True dönerse döngü biter."""
        if self.sarma_sonrasi == 0:
            # Bozuk/boş dosya: --dongu ile sonsuz döngüye girmesin, başarı gibi de bitmesin.
            print(f"HATA: video dosyasından kare okunamadı: {self.a.kamera}", file=sys.stderr)
            self.cikis = 1
            return True
        if self.a.dongu and self.kap.set(self.cv2.CAP_PROP_POS_FRAMES, 0):
            self.sarma_sonrasi = 0
            self.saat.sifirla(time.perf_counter())
            return False
        self.dosya_bitti = True
        print("Video bitti.", file=sys.stderr)
        return True

    def _kare_isle(self, kare: np.ndarray) -> None:
        if self.isinma > 0:
            # Kamera pozlama/beyaz dengesini ayarlarken: kapıya verilmez, referans olmaz.
            self.isinma -= 1
            durum = self.ara_durum("hazirlaniyor")
        else:
            durum = self._modelden_gecir(kare)
        durum.update(fps=self.kare_hizi.ekle(time.perf_counter()), saglayici=self.saglayici,
                     esik=self.ck.esik, zaman=time.time())
        ok, jpeg = self.cv2.imencode(".jpg", kare, [self.cv2.IMWRITE_JPEG_QUALITY, self.a.jpeg_kalite])
        if ok:
            self.son_jpeg = jpeg.tobytes()
            self.yayin.guncelle(self.son_jpeg, durum)

    def _modelden_gecir(self, kare: np.ndarray) -> dict:
        # Renkli kalır (gri, zeminle aynı parlaklıktaki nesneyi kaçırır). INTER_AREA blok ortalaması alır:
        # karanlıkta kamera kazancının gürültüsünü INTER_LINEAR'dan ~2 kat fazla bastırır, daha da hızlıdır.
        kucuk = self.cv2.resize(kare, (160, 120), interpolation=self.cv2.INTER_AREA)
        if self.referans_istegi.is_set():
            self.referans_istegi.clear()
            self.ck.kapi.referans_al(kucuk)
        # Model yalnızca nesne sabitken, isle() içinde bu karede ve nesne kutusunda çağrılır.
        durum = self.ck.isle(kucuk, lambda kutu: self.cikarim(kare, kutu))
        kutu_ciz(kare, durum["kutu"] if self.kirpma else None)
        return durum

    def _hizla(self) -> bool:
        """Video dosyasını kendi FPS'inde oynatır. True dönerse döngü biter."""
        if self.saat is None:
            return False
        bekleme, atla = self.saat.sonraki(time.perf_counter())
        for _ in range(atla):  # işleme yavaş kaldı: zamanı geçmiş kareleri atla
            if not self.kap.grab():
                break
        return _bekle(bekleme, self.durdur)

    def _bitince_yayinda_kal(self) -> None:
        if not self.dosya_bitti or self.a.bitince_cik or self.son_jpeg is None:
            return
        # Sayfa "bağlantı yok"a düşmesin: son kare ve "video bitti" durumu yayında kalır.
        self.yayin.guncelle(self.son_jpeg, self.ara_durum("bitti"))
        print("Yayın açık; çıkmak için Ctrl+C.", file=sys.stderr, flush=True)
        yayinda = True
        while yayinda:
            yayinda = not _bekle(0.5, self.durdur)

    def ozet_yaz(self, bitis: float) -> None:
        ist, gecen = self.ck.istatistik, bitis - self.baslangic
        print(f"Özet: kare={self.kare_sayisi} cikarim={ist.sayi} ort_ms={_bir_ondalik(ist.ortalama())} "
              f"p95_ms={_bir_ondalik(ist.p95())} "
              f"ort_fps={_bir_ondalik(self.kare_sayisi / gecen if gecen > 0 else None)} "
              f"saglayici={self.saglayici}", flush=True)


def main(argv: list[str] | None = None, durdur: threading.Event | None = None) -> int:
    """`durdur` (testler için): kurulunca döngü Ctrl+C'ye basılmış gibi temizce biter."""
    konsolu_guvenli_yap(sys.stdout, sys.stderr)
    a = argumanlar(argv)
    cv2 = _cv2_yukle()
    if cv2 is None:
        return 1
    model = _model_hazirla(a)
    if model is None:
        return 1
    siniflar, ayar, oturum, saglayici = model
    kaynak_bilgisi = _kaynak_hazirla(a, cv2)
    if kaynak_bilgisi is None:
        return 1
    kaynak, gstreamer = kaynak_bilgisi

    # Web sunucusu kameradan önce kurulur: port doluysa kamera hiç açılmaz.
    yayin = Yayin()
    referans_istegi = threading.Event()
    sunucu = _sunucu_kur(a, yayin, referans_istegi.set)
    if sunucu is None:
        return 1

    def kamera_ac():
        return cv2.VideoCapture(kaynak, cv2.CAP_GSTREAMER) if gstreamer else cv2.VideoCapture(kaynak)

    kap = kamera_ac()
    if not kap.isOpened():
        print(f"HATA: kamera açılamadı: {a.kamera}", file=sys.stderr)
        sunucu.server_close()
        return 1

    girdi, kirpma = oturum.get_inputs()[0].name, not a.tam_kare

    def cikarim(bgr: np.ndarray, kutu) -> np.ndarray:
        return oturum.run(None, {girdi: model_girdisi(bgr, kutu, kirpma)})[0]

    ck = CanliKarar(siniflar, ayar, KareKapisi(a.piksel_esigi, a.nesne_orani, a.hareket_orani, a.sabit_kare),
                    Oylama(a.pencere), kutu_alan_siniri=a.kutu_alan_siniri)
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    print(f"saglayici={saglayici} T={ayar['T']} esik={ayar['esik']} kirpma={'acik' if kirpma else 'kapali'} "
          f"web: http://<kart-ip>:{sunucu.server_address[1]}/ (Ctrl+C ile çık)", flush=True)

    dongu = CanliDongu(a, cv2, kap, kamera_ac, ck, cikarim, yayin, referans_istegi, saglayici, durdur)
    try:
        return dongu.calistir()
    finally:
        # Ctrl+C yolunda isleme_bitti yok: bitiş, sunucu kapanış beklemesinden (~0,5 sn) önce alınır.
        bitis = dongu.isleme_bitti if dongu.isleme_bitti is not None else time.perf_counter()
        yayin.kapat()
        sunucu.shutdown()
        dongu.kap.release()
        dongu.ozet_yaz(bitis)

if __name__ == "__main__":
    sys.exit(main())
