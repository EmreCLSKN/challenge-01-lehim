"""Eğitim verisini ve jüri test-setini hazırlar.

Girdi (--kaynak): sınıf başına klasör, içinde WAV (Speech Commands düzeni ya da kendi kayıtların):
  kaynak/<sinif>/<konusmaci>_nohash_<i>.wav ,  kaynak/_background_noise_/*.wav
  --kelimeler ile verilenler anahtar kelimedir; diğer bütün klasörler 'diger' sınıfına girer.
  'gurultu' sınıfı benzetimle üretilir (taşıyıcısız alıcı gürültüsü, boş taşıyıcı,
  squelch kuyruğu, kanaldan geçmiş arka plan sesi).

Her temiz kayıt, telsiz/yayın kanalından geçirilir: NFM (PMR446 benzeri) ya da WFM (FM radyo),
rastgele C/N, taşıyıcı kayması, başta boş taşıyıcı, sonda squelch kuyruğu, arka plan sesi,
zaman kaydırma. Ayrım konuşmacıya göredir: test konuşmacıları eğitimde hiç görülmez.

--gercek: gerçek alınmış (RTL-SDR ile kaydedip kayit_bol.py ile kesilmiş) klipler,
  gercek/<sinif>/*.wav. Bunlar kanaldan geçirilmeden test-setine 'gercek_' adıyla girer.

Çıktı: <egitim>/egitim.npz (X float16 [N,40,98], y, konusmaci) ve <test_seti>/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsp  # noqa: E402

N1 = int(dsp.FS_SES * dsp.SURE_S)
TEST_CN = [6, 9, 12, 18, 30]          # test-setindeki C/N seviyeleri (dB)
ARKA = []                              # süreç başına yüklenen arka plan sesleri
YARIM_EK = 0                           # --yarim-ek: kelime kaydı başına ek ilk-yarı + son-yarı negatifi
DUSUK_CN = 0.0                         # --dusuk-cn-orani: eğitim örneğinin 3-6 dB C/N'den çekilme olasılığı


def konusmaci(p: Path) -> str:
    return p.stem.split("_nohash_")[0].split("_")[0]


def test_mi(k: str, yuzde: int) -> bool:
    return zlib.crc32(k.encode()) % 100 < yuzde


def sadece_egitim_mi(k: str, onek: str = "") -> bool:
    """Boş önek eski ayrımı korur; eşleşen konuşmacı yalnız eğitimde kullanılır."""
    return bool(onek) and k.startswith(onek)


def oku16(p: Path) -> np.ndarray:
    x, fs = dsp.ses_oku(p)
    return dsp.yeniden_ornekle(x, fs, dsp.FS_SES)


def arka_parca(rng, n=N1):
    if not ARKA:
        return np.zeros(n, np.float32)
    a = ARKA[rng.integers(len(ARKA))]
    b = rng.integers(0, max(1, len(a) - n))
    p = a[b:b + n]
    return np.pad(p, (0, n - len(p))) / (np.std(p) + 1e-6)


def kanaldan_gecir(ses, rng, kanal, cn, gurultu_tipi=None, kaydir_s=None):
    """1 s ses -> kanal -> demod -> 1 s ses. gurultu_tipi verilirse konuşma yoktur."""
    kaydir = int((rng.uniform(-0.12, 0.12) if kaydir_s is None else kaydir_s) * dsp.FS_SES)
    s = dsp.sabit_uzunluk(ses, N1, kaydir) if ses is not None else np.zeros(N1, np.float32)
    if rng.random() < 0.5 or gurultu_tipi == "arka":
        snr = rng.uniform(0, 20) if gurultu_tipi != "arka" else -40
        guc = np.std(s) + 1e-6 if gurultu_tipi != "arka" else 0.1
        s = s + arka_parca(rng) * guc / 10 ** (snr / 20) * (1 if gurultu_tipi != "arka" else 0.01)
    if kanal == "temiz":
        return s
    if kanal == "wfm":
        return dsp.wfm_demodule(dsp.wfm_kanali(s, cn, rng, seviye=rng.uniform(0.4, 1.0)))
    if gurultu_tipi == "tasiyicisiz":
        return dsp.nfm_demodule(dsp.tasiyicisiz(1.0, rng))[:N1]
    on = rng.uniform(0, 0.15)
    kuyruk = rng.uniform(0.05, 0.3) if (gurultu_tipi == "kuyruk" or rng.random() < 0.4) else 0.0
    if gurultu_tipi == "kuyruk":
        s = np.zeros(N1, np.float32)
        on = 0.0
    iq = dsp.telsiz_kanali(s, cn, rng, on_tasiyici_s=on, kuyruk_s=kuyruk,
                           seviye=rng.uniform(0.5, 1.5), kayma_hz=rng.uniform(-1500, 1500),
                           ust_hz=rng.uniform(2400, 3400))
    a = dsp.nfm_demodule(iq)
    bas = int(on * dsp.FS_SES)
    if gurultu_tipi == "kuyruk":
        return a[-N1:]
    return a[bas:bas + N1] if len(a) >= bas + N1 else dsp.sabit_uzunluk(a)


def _is_egitim(arg):
    yol, etiket, k, tohum, tekrar, yarim_etiket = arg
    rng = np.random.default_rng(tohum)
    ses = oku16(Path(yol)) if yol else None
    cikti = []
    for _ in range(tekrar):
        kanal = rng.choice(["nfm", "wfm", "temiz"], p=[0.55, 0.3, 0.15])
        cn = rng.uniform(3, 6) if (DUSUK_CN > 0 and rng.random() < DUSUK_CN) else rng.uniform(4, 35)
        tip = None
        if ses is None:
            tip = rng.choice(["tasiyicisiz", "bos", "kuyruk", "arka"]) if kanal == "nfm" else rng.choice(["bos", "arka"])
        a = kanaldan_gecir(ses, rng, kanal, cn, tip)
        a = a * 10 ** (rng.uniform(-20, 6) / 20)
        cikti.append((dsp.log_mel(a).astype(np.float16), etiket, k))
    if yarim_etiket is not None:
        # kelimenin yalnız bir kısmı pencerede: 'diger' (canlı hatta kayan pencerenin kenarları)
        kanal = rng.choice(["nfm", "wfm"])
        s1 = dsp.sabit_uzunluk(ses)
        b0, b1 = dsp.etkin_aralik(s1)
        f = rng.uniform(0.45, 0.75) * (b1 - b0)
        kay = (N1 + f - b1) if rng.random() < 0.5 else -(b0 + f)
        a = kanaldan_gecir(s1, rng, kanal, rng.uniform(6, 35), kaydir_s=kay / dsp.FS_SES)
        cikti.append((dsp.log_mel(a).astype(np.float16), yarim_etiket, k))
        # --yarim-ek: kelimenin yalnız ilk ya da yalnız son yarısı söylenmiş gibi ("yar-", "-dım"):
        # yarı kesilir (10 ms yumuşak kenar), kalan kısım yerinde kalır, 'diger' etiketiyle eklenir
        b0, b1 = dsp.etkin_aralik(s1)
        orta = int(np.clip((b0 + b1) // 2, 160, N1 - 160))
        kenar = np.hanning(2 * 160)[160:].astype(np.float32)
        for _ in range(YARIM_EK):
            for ilk in (True, False):
                p = s1.copy()
                if ilk:
                    p[orta:orta + 160] *= kenar
                    p[orta + 160:] = 0
                else:
                    p[orta - 160:orta] *= kenar[::-1]
                    p[:orta - 160] = 0
                kanal = rng.choice(["nfm", "wfm", "temiz"], p=[0.55, 0.3, 0.15])
                cn = rng.uniform(3, 6) if (DUSUK_CN > 0 and rng.random() < DUSUK_CN) else rng.uniform(4, 35)
                a = kanaldan_gecir(p, rng, kanal, cn)
                a = a * 10 ** (rng.uniform(-20, 6) / 20)
                cikti.append((dsp.log_mel(a).astype(np.float16), yarim_etiket, k))
    return cikti


def _baslat(arka_yollar):
    ARKA.extend(oku16(p) for p in arka_yollar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", required=True)
    ap.add_argument("--kelimeler", default="", help="virgülle: acil,dur,tamam")
    ap.add_argument("--tum-kelimeler", action="store_true",
                    help="gömme modeli için: her klasör kendi sınıfı (en az --en-az eğitim klibi olanlar) + gurultu")
    ap.add_argument("--en-az", type=int, default=40)
    ap.add_argument("--sinif-en-cok", type=int, default=150, help="gömme eğitiminde kelime başına en çok klip")
    ap.add_argument("--yalniz-test", action="store_true", help="eğitim verisi üretme, yalnız test-seti")
    ap.add_argument("--test-yok", action="store_true", help="test-seti üretme")
    ap.add_argument("--egitim", default="training/veri")
    ap.add_argument("--test-seti", default="test-seti")
    ap.add_argument("--gercek", default=None)
    ap.add_argument("--test-yuzde", type=int, default=15)
    ap.add_argument("--sadece-egitim-onek", default="",
                    help="bu önekli konuşmacılar yalnız eğitimde kullanılır (ör. tts)")
    ap.add_argument("--ayar-haric", type=int, default=0,
                    help="test dilimini izleyen bu yüzdelik konuşmacılar (akis_kur ayar grubu) eğitime de girmez")
    ap.add_argument("--tekrar", type=int, default=3, help="her kelime kaydı için kanal benzetimi sayısı")
    ap.add_argument("--diger-orani", type=float, default=1.5, help="diger / kelime başına örnek oranı")
    ap.add_argument("--test-sayisi", type=int, default=400)
    ap.add_argument("--akis-s", type=int, default=120, help="yanlış alarm akışının süresi (s)")
    ap.add_argument("--is-sayisi", type=int, default=os.cpu_count())
    ap.add_argument("--yarim-ek", type=int, default=0,
                    help="kelime kaydı başına kaç kez ilk-yarı ve son-yarı 'diger' negatifi eklensin (0: yok)")
    ap.add_argument("--dusuk-cn-orani", type=float, default=0.0,
                    help="eğitim örneklerinin bu oranı 3-6 dB C/N'den çekilir (0: hep 4-35 dB)")
    a = ap.parse_args()
    global YARIM_EK, DUSUK_CN
    YARIM_EK, DUSUK_CN = a.yarim_ek, a.dusuk_cn_orani      # Pool (fork) işçileri bunları devralır
    rng = np.random.default_rng(7)

    kok = Path(a.kaynak)
    kelimeler = [k for k in a.kelimeler.split(",") if k]
    arka_yollar = sorted((kok / "_background_noise_").glob("*.wav"))
    klasorler = [d for d in sorted(kok.iterdir()) if d.is_dir() and not d.name.startswith("_")]
    if a.tum_kelimeler:
        kelimeler = [d.name for d in klasorler
                     if sum(sadece_egitim_mi(konusmaci(p), a.sadece_egitim_onek)
                            or not test_mi(konusmaci(p), a.test_yuzde)
                            for p in d.glob("*.wav")) >= a.en_az]
        a.test_yok = True
        print(f"gömme eğitimi: {len(kelimeler)} kelime sınıfı")
    if not kelimeler:
        sys.exit("--kelimeler ya da --tum-kelimeler gerekli")
    siniflar = kelimeler + (["gurultu"] if a.tum_kelimeler else ["diger", "gurultu"])
    eksik = [k for k in kelimeler if not (kok / k).is_dir()]
    if eksik:
        sys.exit(f"kaynakta klasör yok: {eksik}")

    egit, test = {s: [] for s in siniflar}, {s: [] for s in siniflar}
    for d in klasorler:
        s = d.name if d.name in kelimeler else "diger"
        if s == "diger" and a.tum_kelimeler:
            continue
        dosyalar = sorted(d.glob("*.wav"))
        # Sentetik ses eklemek gerçek konuşmacıların mevcut ayrımını değiştirmesin.
        az = len({konusmaci(p) for p in dosyalar
                  if not sadece_egitim_mi(konusmaci(p), a.sadece_egitim_onek)}) < 4
        if az and dosyalar:
            print(f"uyarı: {d.name} az konuşmacılı, test ayrımı dosyaya göre (sonuç iyimser olur)")
        for p in dosyalar:
            # Az konuşmacıda dosya CRC'sine geçilmeden önce bu kural uygulanır.
            if sadece_egitim_mi(konusmaci(p), a.sadece_egitim_onek):
                egit[s].append(p)
                continue
            anahtar = p.stem if az else konusmaci(p)
            if (not az and a.ayar_haric and not test_mi(anahtar, a.test_yuzde)
                    and test_mi(anahtar, a.test_yuzde + a.ayar_haric)):
                continue                       # eşik ayarı konuşmacısı (akis_kur 'ayar' grubu): ne eğitim ne test
            (test if test_mi(anahtar, a.test_yuzde) else egit)[s].append(p)
    kelime_ort = int(np.mean([len(egit[k]) for k in kelimeler]))
    for hedef in (egit, test):
        for v in hedef.values():
            rng.shuffle(v)
    if a.tum_kelimeler:
        for k in kelimeler:
            egit[k] = egit[k][: a.sinif_en_cok]
    if "diger" in egit:
        egit["diger"] = egit["diger"][: int(kelime_ort * a.diger_orani)]
    print("eğitim kayıtları:", {s: len(v) for s, v in egit.items() if s != "gurultu"})
    print("test kayıtları:", {s: len(v) for s, v in test.items() if s != "gurultu"})

    konusmaci_id = {}
    isler = []
    for s in siniflar:
        e = siniflar.index(s)
        if s == "gurultu":
            n = int(kelime_ort * a.tekrar)
            isler += [(None, e, -1, int(rng.integers(2**31)), 1, None) for _ in range(n)]
            continue
        tekrar = a.tekrar if s in kelimeler else max(1, a.tekrar // 2)
        for p in egit[s]:
            k = konusmaci_id.setdefault(konusmaci(p), len(konusmaci_id))
            isler.append((str(p), e, k, int(rng.integers(2**31)), tekrar,
                          siniflar.index("diger") if (s in kelimeler and "diger" in siniflar) else None))

    if a.yalniz_test:
        isler = []
    with Pool(a.is_sayisi, initializer=_baslat, initargs=(arka_yollar,)) as havuz:
        sonuc = [x for parca in havuz.imap_unordered(_is_egitim, isler, chunksize=16) for x in parca]
    out = Path(a.egitim)
    if sonuc:
        egitim_yaz(sonuc, siniflar, out)
    if a.test_yok:
        return
    test_seti_yaz(a, rng, siniflar, test, arka_yollar)


def egitim_yaz(sonuc, siniflar, out):
    X = np.stack([r[0] for r in sonuc])
    y = np.array([r[1] for r in sonuc], np.int64)
    kk = np.array([r[2] for r in sonuc], np.int64)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "egitim.npz", X=X, y=y, konusmaci=kk)
    (out / "siniflar.json").write_text(json.dumps(siniflar, ensure_ascii=False))
    print("eğitim örnekleri:", X.shape, np.bincount(y, minlength=len(siniflar)).tolist()[:20])


def test_seti_yaz(a, rng, siniflar, test, arka_yollar):
    _baslat(arka_yollar)
    ts = Path(a.test_seti)
    (ts / "siniflar.txt").parent.mkdir(parents=True, exist_ok=True)
    (ts / "siniflar.txt").write_text("\n".join(siniflar) + "\n", encoding="utf-8")
    hucre = [(k, cn) for k in ("nfm", "wfm") for cn in TEST_CN]
    n_hucre_sinif = max(1, a.test_sayisi // (len(hucre) * len(siniflar)))
    sayac = {s: 0 for s in siniflar}
    for s in siniflar:
        havuz = list(test[s])
        rng.shuffle(havuz)
        j = 0
        for kanal, cn in hucre:
            for _ in range(n_hucre_sinif):
                if s == "gurultu":
                    tip = rng.choice(["tasiyicisiz", "bos", "kuyruk", "arka"]) if kanal == "nfm" else rng.choice(["bos", "arka"])
                    a1 = kanaldan_gecir(None, rng, kanal, cn, tip)
                else:
                    if not havuz:
                        break
                    a1 = kanaldan_gecir(oku16(havuz[j % len(havuz)]), rng, kanal, cn)
                    j += 1
                sayac[s] += 1
                dsp.wav_yaz(ts / "sesler" / s / f"{kanal}_snr{cn:02d}_{sayac[s]:04d}.wav", 0.9 * a1 / (np.abs(a1).max() + 1e-6))
    if a.gercek:
        for s in siniflar:
            for i, p in enumerate(sorted((Path(a.gercek) / s).glob("*.wav"))):
                if sadece_egitim_mi(konusmaci(p), a.sadece_egitim_onek):
                    continue
                dsp.wav_yaz(ts / "sesler" / s / f"gercek_{i + 1:04d}.wav", dsp.sabit_uzunluk(oku16(p)))

    # yanlış alarm akışı: yalnız kelime-dışı konuşma ve gürültü, telsiz açılıp kapanarak
    akis, t = [], 0.0
    diger = list(test["diger"])
    while t < a.akis_s:
        kanal = rng.choice(["nfm", "wfm"])
        cn = float(rng.choice(TEST_CN))
        if diger and rng.random() < 0.7:
            parca = kanaldan_gecir(oku16(diger[rng.integers(len(diger))]), rng, kanal, cn)
        else:
            tip = rng.choice(["tasiyicisiz", "bos", "kuyruk", "arka"]) if kanal == "nfm" else "arka"
            parca = kanaldan_gecir(None, rng, kanal, cn, tip)
        akis.append(0.5 * parca / (np.abs(parca).max() + 1e-6))
        t += dsp.SURE_S
    akis = np.concatenate(akis)
    dsp.wav_yaz(ts / "akis" / "negatif_01.wav", akis)
    (ts / "README.md").write_text(TEST_README, encoding="utf-8")
    print("test-seti:", sayac, f"akış {len(akis) / dsp.FS_SES:.0f} s")


TEST_README = """# Test seti

- `siniflar.txt`: sınıflar, satır başına bir tane. Son ikisi `diger` (anahtar kelime olmayan konuşma) ve `gurultu`.
- `sesler/<sinif>/<kanal>_snrNN_XXXX.wav`: 1 saniyelik, 16 kHz, mono, 16 bit ses. Konuşma, eğitimde hiç
  bulunmayan konuşmacılardan alındı ve NFM telsiz (`nfm`) ya da FM yayın (`wfm`) kanalından NN dB C/N ile
  geçirilip demodüle edildi. `gercek_XXXX.wav`: RTL-SDR ile gerçekten alınmış kayıtlar (kanal benzetimi yok).
- `akis/negatif_01.wav`: içinde anahtar kelime olmayan uzun akış. Saatlik yanlış alarm sayısı bundan ölçülür.

Ham IQ ve başkalarına ait telsiz konuşması bu klasörde yoktur.
"""

if __name__ == "__main__":
    main()
