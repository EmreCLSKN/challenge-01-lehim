import sys, csv, json, numpy as np
from pathlib import Path
T = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(T / "training")]
import dsp, degerlendir
from akis_olc import pencere_skorlari, alarmlar
from model import KelimeModeli
M = T / ("training/modeller/" + sys.argv[1]); km = KelimeModeli(str(M)); K = 6; ard = 1
c = Path("deney/ayar_" + sys.argv[1] + "_P.npz")
if c.exists(): z = np.load(c); t, P = z["t"], z["P"]
else:
    x = dsp.wav_oku(str(T / "training/akislar_acil6/ayar_120dk.wav")) if hasattr(dsp, "wav_oku") else None
    if isinstance(x, tuple): x = x[0]
    if x is None:
        import wave; w = wave.open(str(T / "training/akislar_acil6/ayar_120dk.wav")); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    t, P = pencere_skorlari(km, x); np.savez(c, t=t, P=P)
saat = (t[-1] + 1) / 3600
asil = degerlendir.karar
def kur(yontem):
    degerlendir.karar = asil if yontem == "max" else (lambda p, K, e, *_: (lambda k: k if p[:K].sum() >= e else K)(int(np.argmax(p[:K]))))
def fa(yontem, e): kur(yontem); return len(alarmlar(t, P, K, e, ard)) / saat
def esik_bul(yontem, hedef):
    lo, hi = 0.05, 1.0
    for _ in range(22):
        m = (lo + hi) / 2
        if fa(yontem, m) <= hedef: hi = m
        else: lo = m
    return hi
K6 = ["yardim","acil","dustu","tehlike","kurtar","yangin"]
R = list(csv.DictReader(open("deney/deg_" + sys.argv[1] + "/ornekler.csv", encoding="utf-8")))
Y = [(x["dosya"].split("/")[0], np.array([float(x["p_" + s]) for s in K6 + ["diger", "gurultu"]])) for x in R]
def test(yontem, e):
    tp = dict.fromkeys(K6, 0); fp = dict.fromkeys(K6, 0); fn = dict.fromkeys(K6, 0); det = idn = fa_n = 0
    for g, p in Y:
        k = int(np.argmax(p[:6])); s = p[k] if yontem == "max" else p[:6].sum(); pred = K6[k] if s >= e else None
        if g in K6:
            det += pred is not None; idn += pred == g
            if pred == g: tp[g] += 1
            else:
                fn[g] += 1
                if pred: fp[pred] += 1
        elif pred: fa_n += 1; fp[pred] += 1
    f1 = np.mean([2 * tp[s] / (2 * tp[s] + fp[s] + fn[s]) for s in K6])
    return det / 300, idn / 300, f1, fa_n
print(f"ayar akışı {saat*60:.0f} dk; eşik ayarlı model {M.name} (meta eşik {json.load(open(M/'meta.json'))['esik']})")
print("yöntem | hedef FA/s | eşik | ayarda FA/s | test detection recall | test identification recall | test makro F1 | test yanlış alarm (100 kelime-dışı)")
for y in ("toplam",):
    for h in (0.5, 1, 3, 5, 10, 20):
        e = esik_bul(y, h); d, i, f, n = test(y, e)
        print(f"{y} | {h} | {e:.3f} | {fa(y, e):.1f} | {d:.2f} | {i:.2f} | {f:.3f} | {n}")
json.dump({"5": esik_bul("toplam", 5), "10": esik_bul("toplam", 10)}, open(f"deney/esik_{sys.argv[1]}.json", "w"))
