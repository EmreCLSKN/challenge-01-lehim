"""Takipçi kararlılık metrikleri: bir takipçiyi bir senaryoda çalıştırıp doğru cevapla karşılaştırır.

Ölçülen her şey ana.py'nin kullanıcıya gösterdiği ve alarm verdiği izler üzerinden:
onaylı (kimlik almış) ve bu karede görülen (kayip == 0) izler. Arada tahminle sürdürülüp
ekranda gösterilmeyen izler sayılmaz; çünkü alarm da onları kullanmaz.

Her karede gösterilen izler gerçek nesnelerle eşleştirilir (aynı sınıf, IoU >= iou_esik,
açgözlü). Sonra:

  kapsama        drone'un görünür olduğu karelerin yüzde kaçında onaylı bir izle eşleşti (↑)
  onay_sn        drone ilk göründükten ne kadar sonra onaylı izle eşleşti (↓)
  kimlik_degisim aynı drone'u gösteren kimlik numarası kaç kez değişti (↓) — kopan izin yeni
                 numarayla geri gelmesi de sayılır; kontrol katmanı için en zararlısı bu
  kopma          eşleşme kaç kez kesilip yeniden başladı (↓) — kimlik korunsa bile titreme
  yanlis_iz      gerçek bir drone'a karşılık gelmeyen onaylı drone kimliği sayısı (↓)
  yanlis_sn/dk   o yanlış izlerin ekranda kaldığı süre, dakika başına (↓)
  boyut_hata%    eşleşen karelerde iz kutusu boyutunun gerçeğe göre hatası, RMS (↓)
  boyut_titreme% bu hatanın bir kareden ötekine değişimi, RMS (↓) — TTC'yi asıl bozan bu
  merkez_hata%   iz merkezinin gerçeğe uzaklığı / boyut, RMS (↓)
  ttc_hata%      gerçek TTC <= 4 sn olan karelerde tahmini TTC'nin bağıl hatası, ortanca (↓)
  ttc_p90%       aynı hatanın 90. yüzdeliği (↓)
  alarm_gecikme  ilk doğru alarmın, gerçek TTC'nin eşiğe indiği andan farkı, sn (0'a yakın iyi;
                 negatif = erken)
  alarm_kesinti  ilk doğru alarmdan sonra alarmın kaç kez düşüp yeniden başladığı (↓)
  yanlis_alarm   yaklaşmayan nesneye ya da hiçbir nesneye verilen alarm başlangıcı sayısı (↓)
  sure_ms        takipçinin kare başına harcadığı süre (bu makinede) (↓)
"""
import time

import numpy as np

from analiz import alarm_nedenleri, yaklasma_hesapla
from takip import iou

DRONE = 0


def _eslestir(izler, nesneler, k, iou_esik):
    """Gösterilen izleri görünür gerçek nesnelerle eşleştirir: {nesne.no: iz}."""
    adaylar = []
    for o in nesneler:
        if not o.gorunur[k]:
            continue
        for iz in izler:
            if iz.sinif != o.sinif:
                continue
            u = iou(iz.kutu, o.kutular[k])
            if u >= iou_esik:
                adaylar.append((u, o.no, id(iz), iz))
    adaylar.sort(key=lambda a: -a[0])
    eslesme, kullanilan = {}, set()
    for u, no, izid, iz in adaylar:
        if no in eslesme or izid in kullanilan:
            continue
        eslesme[no] = iz
        kullanilan.add(izid)
    return eslesme


def _boyut(kutu):
    return float(np.sqrt(max(1e-6, kutu[2] - kutu[0]) * max(1e-6, kutu[3] - kutu[1])))


def _merkez(kutu):
    return np.array([(kutu[0] + kutu[2]) / 2, (kutu[1] + kutu[3]) / 2])


def degerlendir(senaryo, takipci, ttc_esik=2.0, iou_esik=0.3, alarm_siniflari=(DRONE,)):
    """Takipçiyi senaryonun bütün karelerinden geçirir, metrik sözlüğü döndürür."""
    sc = senaryo
    nes = {o.no: o for o in sc.nesneler}
    drone_no = [o.no for o in sc.nesneler if o.sinif == DRONE]
    gorunur_kare = {no: 0 for no in drone_no}
    eslesen_kare = {no: 0 for no in drone_no}
    ilk_gorulme, ilk_eslesme = {}, {}
    son_kimlik, onceki_eslesti, hic_eslesti = {}, {}, set()
    kimlik_degisim = kopma = 0
    log_oran = {no: [] for no in nes}  # (kare, log(iz boyutu / gerçek boyut))
    merkez_hata = []
    ttc_hata = []
    kimlik_gosterim, kimlik_dogru, kimlik_sinif = {}, {}, {}
    alarmdaki, alarm_ilk_dogru = set(), None
    alarm_baslangic_dogru = 0
    yanlis_alarm = 0
    sureler = []

    for k, (zaman, tespitler) in enumerate(zip(sc.zamanlar, sc.tespitler)):
        t0 = time.perf_counter()
        izler = takipci.guncelle(tespitler, float(zaman))
        sureler.append(time.perf_counter() - t0)

        gosterilen = [iz for iz in izler if iz.onayli and iz.kayip == 0]
        eslesme = _eslestir(gosterilen, sc.nesneler, k, iou_esik)
        iz_nesne = {id(iz): no for no, iz in eslesme.items()}

        for iz in gosterilen:
            kimlik_gosterim[iz.kimlik] = kimlik_gosterim.get(iz.kimlik, 0) + 1
            kimlik_sinif[iz.kimlik] = iz.sinif
            if id(iz) in iz_nesne:
                kimlik_dogru[iz.kimlik] = kimlik_dogru.get(iz.kimlik, 0) + 1

        for no in drone_no:
            o = nes[no]
            if not o.gorunur[k]:
                continue
            gorunur_kare[no] += 1
            ilk_gorulme.setdefault(no, zaman)
            iz = eslesme.get(no)
            if iz is None:
                onceki_eslesti[no] = False
                continue
            eslesen_kare[no] += 1
            ilk_eslesme.setdefault(no, zaman)
            if no in son_kimlik and son_kimlik[no] != iz.kimlik:
                kimlik_degisim += 1
            if no in hic_eslesti and not onceki_eslesti.get(no, False):
                kopma += 1
            son_kimlik[no] = iz.kimlik
            onceki_eslesti[no] = True
            hic_eslesti.add(no)

        for no, iz in eslesme.items():
            g = nes[no].kutular[k]
            log_oran[no].append((k, np.log(_boyut(iz.kutu) / _boyut(g))))
            merkez_hata.append(np.linalg.norm(_merkez(iz.kutu) - _merkez(g)) / _boyut(g))

        # TTC ve alarm: ana.py ile aynı karar yolu
        simdi_alarmda = {}
        for iz in gosterilen:
            yk = yaklasma_hesapla(iz.gecmis)
            no = iz_nesne.get(id(iz))
            o = nes.get(no) if no is not None else None
            if o is not None and o.ttc is not None and yk is not None and yk.ttc is not None \
                    and o.ttc[k] <= 4.0 and yk.durum == "yaklasiyor":
                ttc_hata.append(abs(yk.ttc - o.ttc[k]) / o.ttc[k])
            if alarm_nedenleri(iz, yk, None, sc.gen, sc.yuk, set(alarm_siniflari), ttc_esik):
                simdi_alarmda[iz.ic_kimlik] = o
        for ic, o in simdi_alarmda.items():
            if ic in alarmdaki:
                continue
            # Alarm başlangıcı: gerçek TTC eşiğin 1,5 katının altındaysa doğru sayılır
            dogru = o is not None and o.ttc is not None and o.ttc[k] <= 1.5 * ttc_esik
            if dogru:
                alarm_baslangic_dogru += 1
                if alarm_ilk_dogru is None:
                    alarm_ilk_dogru = zaman
            else:
                yanlis_alarm += 1
        alarmdaki = set(simdi_alarmda)

    sure_sn = float(sc.zamanlar[-1] - sc.zamanlar[0]) if len(sc.zamanlar) > 1 else 1.0
    tum_log = [v for no in nes for _, v in log_oran[no]]
    titreme = []
    for no in nes:
        seri = log_oran[no]
        titreme += [b - a for (ka, a), (kb, b) in zip(seri, seri[1:]) if kb == ka + 1]
    yanlis = [kim for kim, n in kimlik_gosterim.items()
              if kimlik_sinif.get(kim) == DRONE and kimlik_dogru.get(kim, 0) < 0.5 * n]
    yanlis_kare = sum(kimlik_gosterim[kim] - kimlik_dogru.get(kim, 0) for kim in yanlis)
    kare_sn = sure_sn / max(1, len(sc.zamanlar) - 1)

    def rms(x):
        return float(np.sqrt(np.mean(np.square(x)))) * 100 if len(x) else float("nan")

    toplam_gorunur = sum(gorunur_kare.values())
    gecikme = [ilk_eslesme[no] - ilk_gorulme[no] for no in ilk_eslesme]
    alarm_gecikme = float("nan")
    if sc.ttc_beklenen is not None and alarm_ilk_dogru is not None:
        alarm_gecikme = float(alarm_ilk_dogru - (sc.ttc_beklenen - ttc_esik))
    return {
        "kapsama": 100.0 * sum(eslesen_kare.values()) / toplam_gorunur if toplam_gorunur else float("nan"),
        "onay_sn": float(np.mean(gecikme)) if gecikme else float("nan"),
        "kimlik_degisim": kimlik_degisim,
        "kopma": kopma,
        "yanlis_iz": len(yanlis),
        "yanlis_sn/dk": yanlis_kare * kare_sn / (sure_sn / 60.0),
        "boyut_hata%": rms(tum_log),
        "boyut_titreme%": rms(titreme),
        "merkez_hata%": rms(merkez_hata),
        "ttc_hata%": float(np.median(ttc_hata)) * 100 if ttc_hata else float("nan"),
        "ttc_p90%": float(np.percentile(ttc_hata, 90)) * 100 if ttc_hata else float("nan"),
        "alarm_gecikme": alarm_gecikme,
        "alarm_kesinti": max(0, alarm_baslangic_dogru - 1),
        "yanlis_alarm": yanlis_alarm,
        "sure_ms": float(np.mean(sureler)) * 1000,
    }
