"""Common Voice Türkçe cümle kayıtlarından anahtar kelime klipleri keser (Common Voice CC0).

Akış: cümle metninde kelimeyi bul -> sesi kelime düzeyinde hizala (torchaudio MMS_FA, CTC zorlamalı
hizalama, CPU) -> kelimeyi ortalayan 1 s, 16 kHz klip -> düşük güvenli hizalamaları at.
Çıktı MSWC düzenindedir, mswc_hazirla.py doğrudan okur:
  <cikti>/clips/<kelime>/cv_<klip>_<n>.wav ,  <cikti>/cv_splits.csv (SET,LINK,WORD,VALID,SPEAKER,GENDER,...)
  <cikti>/kontrol/  : kelime başına birkaç rastgele klip (kulakla kontrol için)

  python3 training/cv_kes.py --cv ~/cv/cv-corpus-XX/tr --cikti ~/cv_kelime
  python3 training/cv_kes.py --cv ~/cv/.../tr --cikti ~/cv_kelime --kelimeler acil,yangın,haber --ekli
  # sonra:
  python3 training/mswc_hazirla.py --mswc ~/cv_kelime --splits ~/cv_kelime/cv_splits.csv --kelimeler ... --cikti kaynak

--ekli: çekim ekli biçimleri de al ("yangın" için "yangında", "yangını"); klip ekiyle birlikte kesilir
ve csv'de BICIM sütununda yazar. Varsayılan yalnız tam kelime.
İlk çalıştırmada MMS_FA modeli (~1.2 GB) torchaudio tarafından indirilir.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsp  # noqa: E402
from mswc_hazirla import norm_ad  # noqa: E402

VARSAYILAN = "acil,yardım,imdat,yangın,deprem,yaralı,ambulans,kaza"
ROMAN = str.maketrans("çğıöşüâîûéè", "cgiosuaiuee")
KELIME_RE = re.compile(r"[a-zçğıöşüâîû']+")


def tr_kucuk(s: str) -> str:
    return norm_ad(s)


def kelimelere_bol(cumle: str) -> list[str]:
    return [w.strip("'") for w in KELIME_RE.findall(tr_kucuk(cumle)) if w.strip("'")]


def eslesir(w: str, k: str, ekli: bool) -> bool:
    if w == k:
        return True
    return ekli and w.startswith(k) and len(w) - len(k) <= 5


def ctc_hizala(lp: np.ndarray, hedef: list[int], blank: int = 0):
    """CTC zorlamalı hizalama (Viterbi). lp: [T, C] log olasılık. Dönüş: her hedef simge için
    (ilk çerçeve, son çerçeve, ortalama olasılık) ya da sığmıyorsa None."""
    T, L = lp.shape[0], len(hedef)
    S = 2 * L + 1
    ext = np.full(S, blank)
    ext[1::2] = hedef
    gerekli = L + sum(1 for i in range(1, L) if hedef[i] == hedef[i - 1])
    if T < gerekli:
        return None
    NEG = -1e30
    izin2 = np.zeros(S, bool)
    izin2[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    dp = np.full(S, NEG)
    dp[0], dp[1] = lp[0, blank], lp[0, ext[1]]
    geri = np.zeros((T, S), np.int8)
    for t in range(1, T):
        b = np.concatenate([[NEG], dp[:-1]])
        c = np.concatenate([[NEG, NEG], dp[:-2]])
        c[~izin2] = NEG
        st = np.stack([dp, b, c])
        i = st.argmax(0)
        dp = st[i, np.arange(S)] + lp[t, ext]
        geri[t] = i
    s = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    durum = np.empty(T, int)
    for t in range(T - 1, -1, -1):
        durum[t] = s
        s -= int(geri[t, s])          # int(): numpy 2'de int - np.int8 sonucu int8 kalır, 127'yi aşınca taşar
    araliklar = [[None, None, []] for _ in range(L)]
    for t, s in enumerate(durum):
        if s % 2 == 1:
            j = (s - 1) // 2
            a = araliklar[j]
            a[0] = t if a[0] is None else a[0]
            a[1] = t
            a[2].append(float(np.exp(lp[t, ext[s]])))
    if any(a[0] is None for a in araliklar):
        return None
    return [(a[0], a[1], float(np.mean(a[2]))) for a in araliklar]


class Hizalayici:
    def __init__(self):
        import torch
        from torchaudio.pipelines import MMS_FA

        self.torch = torch
        self.model = MMS_FA.get_model(with_star=False).eval()
        self.sozluk = MMS_FA.get_dict(star=None)
        self.blank = self.sozluk.get("-", 0)
        torch.set_num_threads(max(1, torch.get_num_threads()))

    def simgeler(self, kelime: str) -> list[int] | None:
        r = kelime.translate(ROMAN)
        if any(ch not in self.sozluk for ch in r):
            return None
        return [self.sozluk[ch] for ch in r]

    def hizala(self, ses16: np.ndarray, kelimeler: list[str]):
        """Her kelime için (başlangıç örneği, bitiş örneği, güven) listesi."""
        simge = [self.simgeler(w) for w in kelimeler]
        if any(s is None or not s for s in simge):
            return None
        with self.torch.inference_mode():
            x = self.torch.from_numpy(ses16.astype(np.float32))[None]
            em, _ = self.model(x)
            lp = self.torch.log_softmax(em[0], -1).numpy()
        duz = [t for s in simge for t in s]
        h = ctc_hizala(lp, duz, self.blank)
        if h is None:
            return None
        oran = len(ses16) / lp.shape[0]
        sonuc, i = [], 0
        for s in simge:
            parca = h[i:i + len(s)]
            i += len(s)
            sonuc.append((int(parca[0][0] * oran), int((parca[-1][1] + 1) * oran), float(np.mean([p[2] for p in parca]))))
        return sonuc


def tsv_oku(cv: Path, dosyalar: list[str]):
    gorulen = set()
    for ad in dosyalar:
        p = cv / ad
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if r.get("path") and r["path"] not in gorulen:
                    gorulen.add(r["path"])
                    yield r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", required=True, help="Common Voice tr klasörü (validated.tsv ve clips/)")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--kelimeler", default=VARSAYILAN)
    ap.add_argument("--ekli", action="store_true", help="çekim ekli biçimleri de al")
    ap.add_argument("--tsv", default="validated.tsv,train.tsv,dev.tsv,test.tsv")
    ap.add_argument("--guven", type=float, default=0.35, help="kelime harflerinin ortalama hizalama olasılığı alt sınırı")
    ap.add_argument("--en-cok", type=int, default=2000, help="kelime başına en çok klip")
    ap.add_argument("--en-uzun-s", type=float, default=1.0)
    ap.add_argument("--kontrol", type=int, default=5)
    ap.add_argument("--sadece-say", action="store_true", help="hizalama yapma, yalnız cümle sayılarını yaz")
    a = ap.parse_args()

    cv, cikti = Path(a.cv), Path(a.cikti)
    hedefler = [norm_ad(k.strip()) for k in a.kelimeler.split(",") if k.strip()]
    adaylar = defaultdict(list)          # kelime -> [(satır, kelime sırası, biçim)]
    n_cumle = 0
    for r in tsv_oku(cv, a.tsv.split(",")):
        n_cumle += 1
        ws = kelimelere_bol(r.get("sentence", ""))
        for k in hedefler:
            for i, w in enumerate(ws):
                if eslesir(w, k, a.ekli):
                    adaylar[k].append((r, i, w))
    print(f"{n_cumle} cümle tarandı. Aday sayıları:")
    for k in hedefler:
        bic = Counter(w for _, _, w in adaylar[k])
        print(f"  {k:<10} {len(adaylar[k]):5d}   " + ", ".join(f"{b}:{n}" for b, n in bic.most_common(6)))
    if a.sadece_say:
        return

    hz = Hizalayici()
    rng = np.random.default_rng(0)
    cikti.mkdir(parents=True, exist_ok=True)
    csv_yol = cikti / "cv_splits.csv"
    yeni = not csv_yol.exists()
    with open(csv_yol, "a", encoding="utf-8", newline="") as fcsv:
        yaz = csv.writer(fcsv)
        if yeni:
            yaz.writerow(["SET", "LINK", "WORD", "VALID", "SPEAKER", "GENDER", "BICIM", "GUVEN", "KAYNAK"])
        for k in hedefler:
            liste = adaylar[k]
            rng.shuffle(liste)
            tamam, atilan, t0 = 0, Counter(), time.time()
            for r, i, w in liste:
                if tamam >= a.en_cok:
                    break
                ses_yol = cv / "clips" / r["path"]
                try:
                    x, fs = dsp.ses_oku(ses_yol)
                except Exception:
                    atilan["okunamadı"] += 1
                    continue
                x = dsp.yeniden_ornekle(x, fs, dsp.FS_SES)
                ws = kelimelere_bol(r["sentence"])
                h = hz.hizala(x, ws)
                if h is None:
                    atilan["hizalanamadı"] += 1
                    continue
                b, s, g = h[i]
                if g < a.guven:
                    atilan["düşük güven"] += 1
                    continue
                if (s - b) > a.en_uzun_s * dsp.FS_SES:
                    atilan["uzun"] += 1
                    continue
                orta = (b + s) // 2
                pay = 0.05 * dsp.FS_SES          # kelimenin iki yanında boşluk payı, komşu kelimeyi kırp
                parca = x[max(0, int(b - pay)):int(s + pay)]
                klip = dsp.sabit_uzunluk(parca)
                ad = f"cv_{Path(r['path']).stem}_{i}"
                dsp.wav_yaz(cikti / "clips" / k / f"{ad}.wav", klip)
                yaz.writerow([r.get("_set", "validated"), f"{k}/{ad}.wav", k, True, r.get("client_id", "")[:16],
                              r.get("gender", ""), w, round(g, 3), r["path"]])
                tamam += 1
                if tamam <= a.kontrol:
                    dsp.wav_yaz(cikti / "kontrol" / f"{k}_{tamam}_{w}.wav", klip)
            print(f"{k:<10} {tamam} klip ({time.time() - t0:.0f} s); atılan: {dict(atilan)}", flush=True)
    print(f"bitti -> {cikti}/clips, kontrol klipleri {cikti}/kontrol")


if __name__ == "__main__":
    main()
