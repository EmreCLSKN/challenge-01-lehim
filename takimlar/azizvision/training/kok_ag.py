"""Kok (yaya konumu) ongorusu icin Singer Kalman uzerine artik (residual) MLP.

Veri (yalniz ego arac durgunken, gercek sokak yayalari):
  - PIE kutu izleri (training/pie_kok_izleri.py): set01-03 + set06 egitim, set04 dogrulama, set05 test.
  - JAAD kutu izleri (data-v1 jaad_*.csv, resmi video-ayrik bolum) + JAAD araci "stopped" anotasyonu.
Girdi: son 20 kare kok (son kareye gore, govde olcegiyle normalize) + Singer Kalman 40 karelik ongoru.
Cikti: Kalman ongorusune eklenecek duzeltme (40, 2). Son katman sifirla baslar: egitim Kalman'dan baslar.
Model secimi: PIE set04 + JAAD val (YOLOX-pose kalca koku, 297 pencere) ortalama kok hatasi @1.0s. Resmi test-seti burada KULLANILMAZ.

    python3 training/kok_ag.py --pie ~/azv_veri/pie_kok.npz --jaad-csv-dir ~/azv_veri/azizvision_veri/jaad \
        --jaad-arac-dir ~/azv_veri/jaad_ann/JAAD-JAAD_2.0/annotations_vehicle --cikti model/kok_ag.npz
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ongoru import KokAg, olcum_gurultusu_tahmini, singer_kok_ongor_toplu  # noqa: E402

T, N, FPS = 20, 40, 20.0
UFUK = {"0.5s": 9, "1.0s": 19, "2.0s": 39}
GOVDE_ORAN, KALCA_YUKSEKLIK = 0.30, 0.55


def jaad_pencereler(csv_yol: Path, arac_dir: Path, adim: int = 5):
    """JAAD 30 FPS kutu izleri -> 20 FPS kok pencereleri (yalniz ego 'stopped')."""
    satirlar = defaultdict(list)
    with open(csv_yol, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            satirlar[(r["video_id"], r["kisi_id"])].append(r)
    arac = {}
    kok_l, olc_l, iz_l = [], [], []
    L = T + N
    for (vid, kid), rs in satirlar.items():
        if vid not in arac:
            yol = arac_dir / f"{vid}_vehicle.xml"
            arac[vid] = [f.get("action") for f in ET.parse(yol).getroot().iter("frame")] if yol.is_file() else []
        durum = arac[vid]
        kare = np.array([int(r["kare"]) for r in rs])
        o = np.argsort(kare); kare = kare[o]
        x = np.array([float(rs[i]["x_ayak"]) for i in o]) * 1920
        y = np.array([float(rs[i]["y_ayak"]) for i in o]) * 1080
        h = np.array([float(rs[i]["h"]) for i in o]) * 1080
        dur = np.array([durum[k] == "stopped" if k < len(durum) else False for k in kare])
        bas = 0
        for i in range(1, len(kare) + 1):
            if i == len(kare) or kare[i] != kare[i - 1] + 1:
                seg = slice(bas, i); bas = i
                n = seg.stop - seg.start
                if n < int(L * 1.5) + 2:
                    continue
                t30 = np.arange(n, dtype=np.float64); t20 = np.arange(0, n - 1, 1.5)
                xi, yi, hi = (np.interp(t20, t30, a[seg]) for a in (x, y, h))
                di = np.interp(t20, t30, dur[seg].astype(float)) > 0.999
                cy = yi - (1.0 - KALCA_YUKSEKLIK) * hi
                for s in range(0, len(t20) - L + 1, adim):
                    e = slice(s, s + L)
                    if not di[e].all() or np.median(hi[e][:T]) < 60:
                        continue
                    kok_l.append(np.stack([xi[e], cy[e]], 1).astype(np.float32))
                    olc_l.append(float(np.median(hi[e][:T])) * GOVDE_ORAN)
                    iz_l.append(f"jaad/{kid}")
    if not kok_l:
        return np.zeros((0, L, 2), np.float32), np.zeros(0, np.float32), np.array([])
    return np.stack(kok_l), np.array(olc_l, np.float32), np.array(iz_l)


def sentetik_kokler(n=4000, tohum=1):
    """Sentetik test dizilerinin hareketini taklit eden duz kok pencereleri (kok_ag sentetikte bozmasin).

    Sabit hiz + yavas donus + dur/kalk + kucuk gurultu, piksel uzayinda, govde olcegi ~30-60 px, 20 FPS.
    Test seti DEGILDIR; ayni dagilimdan bagimsiz ornek (sentetik_iz.py ile ayni fizik)."""
    rng = np.random.default_rng(tohum)
    L = T + N
    kok_l, olc_l = [], []
    for _ in range(n):
        olcek = rng.uniform(28, 70)
        hiz = rng.uniform(0.3, 3.0) * olcek / FPS  # govde/sn -> px/kare
        yon = rng.uniform(0, 2 * np.pi); dyon = rng.uniform(-0.12, 0.12) / FPS
        x, y = rng.uniform(100, 540), rng.uniform(80, 280)
        dur = rng.random() < 0.25  # bazi izler duruyor/kalkiyor
        baslama = rng.integers(0, L) if dur else 0
        pts = []
        for i in range(L):
            pts.append((x, y))
            v = hiz if (not dur or i >= baslama) else 0.0
            x += v * np.cos(yon) + rng.normal(0, 0.15)
            y += v * np.sin(yon) + rng.normal(0, 0.15)
            yon += dyon
        kok_l.append(np.array(pts, dtype=np.float32)); olc_l.append(olcek)
    return np.stack(kok_l), np.array(olc_l, np.float32), np.array([f"sent/{i}" for i in range(n)])


def kalman_toplu(kok: np.ndarray, olcek: np.ndarray, kal: dict) -> np.ndarray:
    """ongoru.PozOngorucu 'hibrit' ile ayni Singer Kalman kok ongorusu: (P, T, 2) -> (P, N, 2)."""
    alpha = float(kal.get("singer_alpha_s_inv", 2.0))
    sig = np.maximum(olcek * float(kal.get("singer_sigma_olcek", 0.4)), 2.0)
    r = np.array([olcum_gurultusu_tahmini(k, carpan=float(kal.get("singer_r_carpan", 2.0)),
                                          taban=float(kal.get("singer_r_taban_px2", 0.25))) for k in kok])
    return singer_kok_ongor_toplu(kok, 1.0 / FPS, N, alpha, sig, r).astype(np.float32)


def ozellik(gecmis: np.ndarray, kal_gel: np.ndarray, olcek: np.ndarray):
    son = gecmis[:, -1:, :]
    g = (gecmis - son) / olcek[:, None, None]
    k = (kal_gel - son) / olcek[:, None, None]
    return np.concatenate([g.reshape(len(g), -1), k.reshape(len(k), -1)], 1).astype(np.float32), son


def hata(tahmin, gercek, olcek):
    e = np.linalg.norm(tahmin - gercek, axis=-1) / olcek[:, None]
    return {u: float(e[:, i].mean()) for u, i in UFUK.items()}


def main() -> None:
    import torch
    import torch.nn as nn

    ap = argparse.ArgumentParser()
    ap.add_argument("--pie", type=Path, required=True)
    ap.add_argument("--jaad-csv-dir", type=Path, required=True)
    ap.add_argument("--jaad-arac-dir", type=Path, required=True)
    ap.add_argument("--kalibrasyon", type=Path, default=Path(__file__).resolve().parents[1] / "model/kalibrasyon.json")
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--jaad-poz-dir", type=Path, default=None,
                    help="jaad_poz_pencere.py ciktisi (jaad_val_ham.npz, jaad_test_ham.npz): YOLOX-pose kalca koku")
    ap.add_argument("--sentetik", type=int, default=0, help="Sentetik duz-hareket egitim penceresi sayisi (0 = yok)")
    ap.add_argument("--jpoz-tekrar", type=int, default=1, help="JAAD poz-koku egitim pencerelerinin tekrar sayisi (0 = kullanma)")
    ap.add_argument("--gizli", type=int, default=128)
    ap.add_argument("--epoch", type=int, default=60)
    ap.add_argument("--gurultu", type=float, default=0.04, help="govde/kare, egitimde girdiye eklenen olcum gurultusu ust siniri")
    ap.add_argument("--tohum", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.tohum); rng = np.random.default_rng(args.tohum)
    kal = json.loads(args.kalibrasyon.read_text(encoding="utf-8"))

    pie = np.load(args.pie)
    bol = {"train": np.isin(pie["set"], ["set01", "set02", "set03", "set06"]),
           "val": pie["set"] == "set04", "test": pie["set"] == "set05"}
    veri = {}
    for b, m in bol.items():
        veri[f"pie_{b}"] = (pie["kok"][m], pie["olcek"][m], pie["iz"][m])
    for b in ("train", "val", "test"):
        veri[f"jaad_{b}"] = jaad_pencereler(args.jaad_csv_dir / f"jaad_{b}.csv", args.jaad_arac_dir)
    secim = ["pie_val", "jaad_val"]
    if args.jaad_poz_dir is not None:
        for b in ("train", "val", "test"):
            if not (args.jaad_poz_dir / f"jaad_{b}_ham.npz").is_file():
                continue
            d = np.load(args.jaad_poz_dir / f"jaad_{b}_ham.npz")
            poz = d["poz"].astype(np.float32)
            kok = 0.5 * (poz[:, :, 11] + poz[:, :, 12])
            omuz = 0.5 * (poz[:, :, 5] + poz[:, :, 6])
            olc = np.maximum(np.median(np.linalg.norm(omuz - kok, axis=-1)[:, :T], axis=1), 1e-6).astype(np.float32)
            veri[f"jpoz_{b}"] = (kok, olc, np.array([f"{v}/{i}" for v, i in zip(d["video"], d["iz"])]))
        secim = ["pie_val", "jpoz_val"]
    print({k: (len(v[0]), len(set(v[2].tolist()))) for k, v in veri.items()}, "secim:", secim, flush=True)

    def hazirla(kok, olc, gurultu=0.0):
        g = kok[:, :T].copy()
        if gurultu > 0:
            s = rng.uniform(0, gurultu, size=(len(g), 1, 1)) * olc[:, None, None]
            g = g + rng.normal(size=g.shape).astype(np.float32) * s
        kg = kalman_toplu(g, olc, kal)
        x, son = ozellik(g, kg, olc)
        y = ((kok[:, T:] - kg) / olc[:, None, None]).reshape(len(kok), -1)
        return x, y.astype(np.float32), kg

    # egitim: PIE + JAAD, yatay cevirme ile iki kat; gurultu her kopyada farkli
    parca = [veri["pie_train"], veri["jaad_train"]]
    if "jpoz_train" in veri and args.jpoz_tekrar > 0:
        parca += [veri["jpoz_train"]] * args.jpoz_tekrar
    if args.sentetik > 0:
        sk = sentetik_kokler(args.sentetik, tohum=args.tohum + 7)
        veri["sentetik"] = sk; parca.append((sk[0], sk[1]))
    tr_kok = np.concatenate([p[0] for p in parca])
    tr_olc = np.concatenate([p[1] for p in parca])
    ayna = tr_kok.copy(); ayna[..., 0] = -ayna[..., 0]
    tr_kok = np.concatenate([tr_kok, ayna]); tr_olc = np.concatenate([tr_olc, tr_olc])
    Xs, Ys = [], []
    for _ in range(3):
        x, y, _ = hazirla(tr_kok, tr_olc, args.gurultu); Xs.append(x); Ys.append(y)
    X, Y = np.concatenate(Xs), np.concatenate(Ys)
    mu, sd = X.mean(0), X.std(0) + 1e-3
    val = {k: hazirla(veri[k][0], veri[k][1]) for k in secim}

    net = nn.Sequential(nn.Linear(X.shape[1], args.gizli), nn.ReLU(), nn.Linear(args.gizli, args.gizli), nn.ReLU(),
                        nn.Linear(args.gizli, N * 2))
    nn.init.zeros_(net[4].weight); nn.init.zeros_(net[4].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epoch)
    Xt = torch.from_numpy((X - mu) / sd); Yt = torch.from_numpy(Y)
    agirlik_t = torch.linspace(1.0, 2.0, N).repeat_interleave(2)  # uzak ufka biraz daha agirlik

    def val_skor():
        net.eval(); out = {}
        with torch.no_grad():
            for k, (x, y, kg) in val.items():
                d = net(torch.from_numpy((x - mu) / sd)).numpy().reshape(-1, N, 2)
                kok, olc = veri[k][0], veri[k][1]
                out[k] = hata(kg + d * olc[:, None, None], kok[:, T:], olc)
        net.train()
        return out, float(np.mean([out[k]["1.0s"] for k in secim]))

    taban = {k: hata(kg, veri[k][0][:, T:], veri[k][1]) for k, (_, _, kg) in val.items()}
    print("Kalman val:", taban, flush=True)
    en_iyi, en_iyi_durum, gecmis = 1e9, None, []
    for ep in range(args.epoch):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 512):
            j = perm[i:i + 512]
            kayip = (torch.nn.functional.smooth_l1_loss(net(Xt[j]), Yt[j], reduction="none", beta=0.1) * agirlik_t).mean()
            opt.zero_grad(); kayip.backward(); opt.step()
        sch.step()
        skor, s = val_skor(); gecmis.append({"epoch": ep + 1, **{k: v["1.0s"] for k, v in skor.items()}})
        if s < en_iyi:
            en_iyi, en_iyi_durum, en_iyi_skor = s, {k: v.clone() for k, v in net.state_dict().items()}, skor
        if ep % 10 == 9:
            print(ep + 1, {k: round(v["1.0s"], 4) for k, v in skor.items()}, flush=True)
    net.load_state_dict(en_iyi_durum)
    W = {f"W{i}": net[2 * i].weight.detach().numpy().T.copy() for i in range(3)}
    W.update({f"b{i}": net[2 * i].bias.detach().numpy().copy() for i in range(3)})
    W.update(mu=mu.astype(np.float32), sd=sd.astype(np.float32))
    args.cikti.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.cikti, **{k: v.astype(np.float32) for k, v in W.items()})

    ag = KokAg(args.cikti)
    rapor = {"veri": {k: {"pencere": int(len(v[0])), "iz": int(len(set(v[2].tolist())))} for k, v in veri.items()},
             "gizli": args.gizli, "epoch": args.epoch, "gurultu": args.gurultu, "secim": " + ".join(secim) + " @1.0s",
             "sonuc": {}}
    for k in [x for x in ("pie_val", "jaad_val", "jpoz_val", "pie_test", "jaad_test", "jpoz_test") if x in veri]:
        kok, olc, _ = veri[k]
        if len(kok) == 0:
            continue
        kg = kalman_toplu(kok[:, :T], olc, kal)
        cv = kok[:, T - 1:T] + (np.arange(1, N + 1)[None, :, None] / 5.0) * (kok[:, T - 1:T] - kok[:, T - 6:T - 5])
        rapor["sonuc"][k] = {"son_kare": hata(np.repeat(kok[:, T - 1:T], N, 1), kok[:, T:], olc),
                             "sabit_hiz": hata(cv, kok[:, T:], olc),
                             "kalman": hata(kg, kok[:, T:], olc),
                             "kok_ag": hata(ag.duzelt(kok[:, :T], kg, olc), kok[:, T:], olc)}
    rapor["epoch_gecmisi"] = gecmis
    args.cikti.with_suffix(".json").write_text(json.dumps(rapor, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, v in rapor["sonuc"].items():
        print(k, {m: round(x["1.0s"], 4) for m, x in v.items()})


if __name__ == "__main__":
    main()
