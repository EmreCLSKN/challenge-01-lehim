"""Zor negatif toplama (hard negative mining).

Modeli (1) hedef dışı bütün MSWC kliplerinden (yalnız EĞİTİM grubundaki konuşmacılar; test ve ayar
grupları hiç kullanılmaz, bkz. akis_kur.py) rastgele kanal benzetimiyle ve (2) eğitim grubundan kurulmuş
kelimesiz uzun akıştan geçirir. Kelime eşiğini geçen (alarm veren) pencereleri 'diger' etiketiyle
npz'ye yazar; egit.py --ek-veri ile eğitime eklenir. Hedef kelimeyle başlayan kelimeler alınmaz.

  python3 training/zor_negatif.py --model model --mswc data/mswc/tr/tr \
      --splits data/mswc/tr/tr_splits.csv --kelimeler yardım,türkiye,hükümet,polis,seçim \
      --akis akislar/egitim_120dk.wav --cikti training/zor/tur1.npz --dinle dinle/tur1

--dinle: kulakla kontrol için birkaç yanlış alarm klibi (kanaldan geçmiş 1 s MSWC sesi) yazar.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsp  # noqa: E402
import veri_hazirla as vh  # noqa: E402
from akis_kur import grup, hedef_mi, mswc_listesi  # noqa: E402
from mswc_hazirla import ascii_ad, norm_ad  # noqa: E402

_S = {}


def _baslat(onnx_yol, K, esik, dusuk_cn):
    import onnxruntime as rt
    so = rt.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = 1, 1
    _S.update(sess=rt.InferenceSession(onnx_yol, so, providers=["CPUExecutionProvider"]),
              K=K, esik=esik, dusuk_cn=dusuk_cn)


def _skor(mel):
    s = _S["sess"]
    return dsp.softmax(s.run(None, {s.get_inputs()[0].name: dsp.model_girdisi(mel)})[0][0])


def _is(arg):
    yol, kelime, tohum, tekrar = arg
    rng = np.random.default_rng(tohum)
    try:
        ses = vh.oku16(Path(yol))
    except Exception:
        return []
    out = []
    for _ in range(tekrar):
        kanal = str(rng.choice(["nfm", "wfm", "temiz"], p=[0.55, 0.3, 0.15]))
        cn = rng.uniform(3, 6) if rng.random() < _S["dusuk_cn"] else rng.uniform(4, 35)
        a = vh.kanaldan_gecir(ses, rng, kanal, cn)
        a = a * 10 ** (rng.uniform(-20, 6) / 20)
        mel = dsp.log_mel(a)
        p = _skor(mel)
        k = int(np.argmax(p[:_S["K"]]))
        if p[k] >= _S["esik"]:
            out.append((mel.astype(np.float16), kelime, k, float(p[k]), kanal, float(cn), a.astype(np.float32)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mswc", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--kelimeler", required=True)
    ap.add_argument("--akis", default=None, help="eğitim grubundan kurulmuş kelimesiz akış (akis_kur.py --grup egitim)")
    ap.add_argument("--test-yuzde", type=int, default=15)
    ap.add_argument("--ayar-yuzde", type=int, default=10)
    ap.add_argument("--tekrar", type=int, default=1, help="klip başına kanal benzetimi")
    ap.add_argument("--dusuk-cn-orani", type=float, default=0.3)
    ap.add_argument("--esik", type=float, default=None, help="vars: modelin eşiği")
    ap.add_argument("--en-cok", type=int, default=6000)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--dinle", default=None)
    ap.add_argument("--dinle-sayi", type=int, default=12)
    ap.add_argument("--tohum", type=int, default=1)
    ap.add_argument("--is-sayisi", type=int, default=os.cpu_count())
    a = ap.parse_args()
    rng = np.random.default_rng(a.tohum)

    meta = json.loads((Path(a.model) / "meta.json").read_text(encoding="utf-8"))
    siniflar, K = meta["siniflar"], meta["kelime_sayisi"]
    esik = meta["esik"] if a.esik is None else a.esik
    hedefler = [norm_ad(k) for k in a.kelimeler.split(",") if k]
    klipler = [r for r in mswc_listesi(a.mswc, a.splits)
               if grup(r[2], a.test_yuzde, a.ayar_yuzde) == "egitim" and not hedef_mi(r[1], hedefler)]
    print(f"taranan: {len(klipler)} hedef dışı klip (eğitim grubu), eşik {esik:.3f}")
    isler = [(r[0], r[1], int(rng.integers(2**31)), a.tekrar) for r in klipler]
    onnx_yol = str(Path(a.model) / meta.get("onnx", "kws_cnn.onnx"))
    with Pool(a.is_sayisi, initializer=_baslat, initargs=(onnx_yol, K, esik, a.dusuk_cn_orani)) as havuz:
        bulunan = [x for parca in havuz.imap_unordered(_is, isler, chunksize=64) for x in parca]
    n_klip = len(isler) * a.tekrar
    print(f"kliplerde alarm: {len(bulunan)} / {n_klip} ({100 * len(bulunan) / max(1, n_klip):.2f}%)")

    akis_bulunan = []
    if a.akis:
        from akis_olc import alarmlar, pencere_skorlari
        from model import KelimeModeli
        km = KelimeModeli(a.model, esik)
        x, fs = dsp.wav_oku(a.akis)
        x = dsp.yeniden_ornekle(x, fs, dsp.FS_SES)
        t, P = pencere_skorlari(km, x)
        n1 = int(dsp.FS_SES * dsp.SURE_S)
        for ti, k in alarmlar(t, P, K, esik, 1):
            b = int(round(ti * dsp.FS_SES))
            w = x[b:b + n1]
            akis_bulunan.append((dsp.log_mel(w).astype(np.float16), "akis", k, float(P[int(round(ti / 0.25))][k]),
                                 "akis", -1.0, w.astype(np.float32)))
        sure_s = len(x) / dsp.FS_SES
        print(f"akışta alarm: {len(akis_bulunan)} ({sure_s / 60:.0f} dk, {len(akis_bulunan) / (sure_s / 3600):.0f}/saat)")

    hepsi = bulunan + akis_bulunan
    if len(hepsi) > a.en_cok:
        sec = rng.choice(len(hepsi), a.en_cok, replace=False)
        hepsi = [hepsi[i] for i in sorted(sec)]
    sayac = {}
    for h in hepsi:
        sayac[siniflar[h[2]]] = sayac.get(siniflar[h[2]], 0) + 1
    print(f"yazılan zor negatif: {len(hepsi)}, hangi kelime sanıldı: {sayac}")
    cikti = Path(a.cikti)
    cikti.parent.mkdir(parents=True, exist_ok=True)
    d = siniflar.index("diger")
    np.savez_compressed(cikti, X=np.stack([h[0] for h in hepsi]) if hepsi else np.zeros((0, dsp.N_MEL, dsp.N_CERCEVE), np.float16),
                        y=np.full(len(hepsi), d, np.int64), konusmaci=np.full(len(hepsi), -1, np.int64))

    if a.dinle and hepsi:
        dd = Path(a.dinle)
        dd.mkdir(parents=True, exist_ok=True)
        kl = [h for h in hepsi if h[1] != "akis"]
        ak = [h for h in hepsi if h[1] == "akis"]
        sec = [kl[i] for i in rng.choice(len(kl), min(a.dinle_sayi, len(kl)), replace=False)] if kl else []
        sec += [ak[i] for i in rng.choice(len(ak), min(4, len(ak)), replace=False)] if ak else []
        satir = ["dosya\tmswc_kelimesi\tsanilan\tolasilik\tkanal\tC/N_dB"]
        for i, h in enumerate(sec):
            ad = f"{i + 1:02d}_{ascii_ad(h[1]) if h[1] != 'akis' else 'akis'}_sanilan_{siniflar[h[2]]}_{h[3]:.2f}.wav"
            dsp.wav_yaz(dd / ad, 0.9 * h[6] / (np.abs(h[6]).max() + 1e-6))
            satir.append(f"{ad}\t{h[1]}\t{siniflar[h[2]]}\t{h[3]:.3f}\t{h[4]}\t{h[5]:.0f}")
        (dd / "liste.tsv").write_text("\n".join(satir) + "\n", encoding="utf-8")
        print(f"dinleme klipleri: {dd} ({len(sec)})")


if __name__ == "__main__":
    main()
