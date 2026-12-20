"""Kamera titremesi telafisinin (src/kamera_hareketi.py) gercek video uzerinde olculmesi.

JAAD resmi test bolumundeki sabit kamera pencerelerine (ego arac duruyor) gercekci direk sallanmasi +
titreme eklenir: hem video karelerine (cv2.warpAffine) hem de gozlenen eklemlere ayni donusum uygulanir.
Kestirici yalniz bozulmus goruntuleri gorur.

Kosullar (hibrit ongoru, N-MPJPE, hedef = son gozlem karesinin kamera konumunda gelecek poz):
  A  titreme yok (referans)
  B  titreme var, telafi yok
  C  titreme var, KameraHareketi ile uyarlamali telafi (goruntuden kestirim; esik altinda kapali)
  D  titreme var, kusursuz telafi (gercek donusum; ust sinir)
  E  titreme yok, telafi acik (sabit kamerada telafinin bedeli)

Kullanim:
  python training/titreme_dogrula.py --ham jaad_test_ham.npz --klip-dir JAAD_clips --model-dir model
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "training"))

from kamera_hareketi import KameraHareketi, afin_birlestir, afin_uygula  # noqa: E402
from ongoru import PozOngorucu  # noqa: E402
from jaad_poz_cikar import _video_yolu  # noqa: E402

T, N = 20, 40
UFUK = {"0.5s": 9, "1.0s": 19, "2.0s": 39}
SENARYOLAR = {
    # genlik_px: direk sallanmasi genligi (1920 px genislikte), titreme_px: kare basi beyaz titreme,
    # donme_der: sallanma donme genligi, frekans_hz: sallanma frekansi
    "hafif": dict(genlik_px=4.0, titreme_px=1.0, donme_der=0.1, frekans_hz=1.2),
    "orta": dict(genlik_px=10.0, titreme_px=2.0, donme_der=0.3, frekans_hz=1.2),
    "siddetli": dict(genlik_px=20.0, titreme_px=4.0, donme_der=0.6, frekans_hz=1.5),
}


def titreme_dizisi(rng, n: int, W: int, H: int, genlik_px, titreme_px, donme_der, frekans_hz, fps=20.0):
    """n karelik 2x3 titreme donusumleri (temiz -> titreyen goruntu)."""
    t = np.arange(n) / fps
    fx, fy, fr = rng.uniform(0, 2 * np.pi, 3)
    f2 = frekans_hz * rng.uniform(0.8, 1.25)
    dx = genlik_px * np.sin(2 * np.pi * frekans_hz * t + fx) + rng.normal(0, titreme_px, n)
    dy = 0.6 * genlik_px * np.sin(2 * np.pi * f2 * t + fy) + rng.normal(0, titreme_px, n)
    th = np.deg2rad(donme_der) * np.sin(2 * np.pi * frekans_hz * t + fr)
    out = []
    for i in range(n):
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), float(np.rad2deg(th[i])), 1.0)
        M[0, 2] += dx[i]
        M[1, 2] += dy[i]
        out.append(M.astype(np.float64))
    return out


def kareleri_oku(cap, k0: int, adet: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, k0)
    out = []
    for _ in range(adet):
        ok, k = cap.read()
        if not ok:
            break
        out.append(k)
    return out


def hata(pred, hedef, olcek):
    return {u: float(np.linalg.norm(pred[i] - hedef[i], axis=-1).mean() / olcek) for u, i in UFUK.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ham", type=Path, required=True)
    ap.add_argument("--klip-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=KOK / "model")
    ap.add_argument("--cikti", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = np.load(args.ham)
    sec = np.nonzero(d["sabit_kamera"] == 1)[0]
    ong = PozOngorucu(args.model_dir / "simlpe_2d.onnx", None, args.model_dir / "kalibrasyon.json", cpu_only=True)

    sonuc = {s: {k: {u: [] for u in UFUK} for k in "ABCD"} for s in SENARYOLAR}
    kestirim_hata_px = {s: [] for s in SENARYOLAR}
    sonucE = {u: [] for u in UFUK}
    esik_acik = {s: [] for s in SENARYOLAR}
    esik_acik_E = []
    caplar = {}
    for n_i, wi in enumerate(sec):
        vid, k0 = str(d["video"][wi]), int(d["kare"][wi])
        poz = d["poz"][wi]  # (60, 17, 2) temiz (sabit kamera) piksel koordinatlari
        gecmis, gelecek = poz[:T], poz[T:]
        cap = caplar.get(vid)
        if cap is None:
            cap = caplar[vid] = cv2.VideoCapture(_video_yolu(args.klip_dir / f"{vid}.mp4"))
        ham_kareler = kareleri_oku(cap, k0, int(np.ceil(1.5 * (T - 1))) + 2)
        idx = [min(int(round(1.5 * t)), len(ham_kareler) - 1) for t in range(T)]
        kareler = [ham_kareler[i] for i in idx]
        if len(kareler) < T:
            continue
        H, W = kareler[0].shape[:2]
        kok = 0.5 * (gecmis[:, 11] + gecmis[:, 12]); omuz = 0.5 * (gecmis[:, 5] + gecmis[:, 6])
        olcek = float(max(np.median(np.linalg.norm(omuz - kok, axis=-1)), 1e-6))

        pA, _ = ong.ongor(gecmis, fps=20.0)
        # E: titreme yok ama telafi acik (sabit kamerada telafinin bedeli)
        kh0 = KameraHareketi()
        adim0 = [kh0.guncelle(kareler[t], [(gecmis[t, :, 0].min(), gecmis[t, :, 1].min(),
                                             gecmis[t, :, 0].max(), gecmis[t, :, 1].max())]) for t in range(T)]
        telafi0 = np.empty_like(gecmis)
        b0 = np.eye(3)[:2]
        for t in range(T - 1, -1, -1):
            telafi0[t] = afin_uygula(b0, gecmis[t])
            b0 = afin_birlestir(b0, adim0[t]) if t > 0 else b0
        if not kh0.titreme_var:
            telafi0 = gecmis
        esik_acik_E.append(int(kh0.titreme_var))
        pE, _ = ong.ongor(telafi0.astype(np.float32), fps=20.0)
        for u, v in hata(pE, gelecek, olcek).items():
            sonucE[u].append(v)
        for s_ad, par in SENARYOLAR.items():
            rng = np.random.default_rng(args.seed * 100003 + int(wi) * 7 + list(SENARYOLAR).index(s_ad))
            S = titreme_dizisi(rng, T, W, H, **par)
            gozlem = np.stack([afin_uygula(S[t], gecmis[t]) for t in range(T)]).astype(np.float32)
            hedef = afin_uygula(S[-1], gelecek).astype(np.float32)
            hedefA = gelecek
            # A
            for u, v in hata(pA, hedefA, olcek).items():
                sonuc[s_ad]["A"][u].append(v)
            # B
            pB, _ = ong.ongor(gozlem, fps=20.0)
            for u, v in hata(pB, hedef, olcek).items():
                sonuc[s_ad]["B"][u].append(v)
            # C: goruntuden kestirim
            kh = KameraHareketi()
            adimlar = []
            for t in range(T):
                bozuk = cv2.warpAffine(kareler[t], S[t][:2].astype(np.float32), (W, H), borderMode=cv2.BORDER_REFLECT)
                xs, ys = gozlem[t, :, 0], gozlem[t, :, 1]
                adimlar.append(kh.guncelle(bozuk, [(xs.min(), ys.min(), xs.max(), ys.max())]))
            telafi = np.empty_like(gozlem)
            birikim = np.eye(3)[:2]
            for t in range(T - 1, -1, -1):  # t karesinden son kareye birlesik donusum
                telafi[t] = afin_uygula(birikim, gozlem[t])
                birikim = afin_birlestir(birikim, adimlar[t]) if t > 0 else birikim
            if not kh.titreme_var:  # uyarlamali: titreme algilanmadiysa telafi yok
                telafi = gozlem
            esik_acik[s_ad].append(int(kh.titreme_var))
            pC, _ = ong.ongor(telafi, fps=20.0)
            for u, v in hata(pC, hedef, olcek).items():
                sonuc[s_ad]["C"][u].append(v)
            # D: kusursuz telafi = S_son o S_t^-1
            Sson = np.vstack([S[-1], [0, 0, 1]])
            kus = np.stack([afin_uygula((Sson @ np.linalg.inv(np.vstack([S[t], [0, 0, 1]])))[:2], gozlem[t]) for t in range(T)])
            pD, _ = ong.ongor(kus.astype(np.float32), fps=20.0)
            for u, v in hata(pD, hedef, olcek).items():
                sonuc[s_ad]["D"][u].append(v)
            kestirim_hata_px[s_ad].append(float(np.linalg.norm(telafi - kus, axis=-1).mean()))
        if (n_i + 1) % 20 == 0:
            print(f"{n_i + 1}/{len(sec)}", flush=True)

    rapor = {"pencere": len(sonuc["orta"]["A"]["1.0s"]), "senaryolar": SENARYOLAR,
             "E_titreme_yok_telafi_acik": {u: round(float(np.mean(v)), 5) for u, v in sonucE.items()},
             "E_telafi_devrede_orani": round(float(np.mean(esik_acik_E)), 4)}
    for s_ad in SENARYOLAR:
        rapor[s_ad] = {k: {u: round(float(np.mean(v)), 5) for u, v in sonuc[s_ad][k].items()} for k in "ABCD"}
        rapor[s_ad]["telafi_devrede_orani"] = round(float(np.mean(esik_acik[s_ad])), 4)
        rapor[s_ad]["kestirim_hatasi_px_ort"] = round(float(np.mean(kestirim_hata_px[s_ad])), 3)
    print(json.dumps(rapor, indent=1, ensure_ascii=False))
    if args.cikti:
        args.cikti.write_text(json.dumps(rapor, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
