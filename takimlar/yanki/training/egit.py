"""Küçük 2D CNN anahtar kelime modelini eğitir, ONNX'e aktarır (TIDL'in desteklediği
katmanlar: Conv, BatchNorm, ReLU, MaxPool, GlobalAveragePool, Gemm).

Doğrulama ayrımı konuşmacıya göredir. Eşik: doğrulamadaki kelime-dışı örneklerde
yanlış kelime kararı oranını --far altında tutan en küçük kelime olasılığı (meta.json'a yazılır,
canlı hat ve değerlendirme bunu kullanır).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

N_MEL, N_CERCEVE = 40, 98


def blok(g, c):
    return [nn.Conv2d(g, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]


class KelimeCNN(nn.Module):
    def __init__(self, n_sinif: int, gen: int = 32, zaman: int = 0):
        super().__init__()
        katman = [*blok(1, gen), nn.MaxPool2d(2),
                  *blok(gen, gen), nn.MaxPool2d(2),
                  *blok(gen, 2 * gen), nn.MaxPool2d(2),
                  *blok(2 * gen, 2 * gen)]
        if zaman:   # zamanda 1xN conv: algı alanını büyütür (önceki katman indeksleri değişmez)
            katman += [nn.Conv2d(2 * gen, 2 * gen, (1, zaman), padding=(0, zaman // 2), bias=False),
                       nn.BatchNorm2d(2 * gen), nn.ReLU()]
        self.govde = nn.Sequential(*katman, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.bas = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * gen, n_sinif))

    def forward(self, x):
        return self.bas(self.govde(x))


def spec_augment(x, rng):
    """Frekans ve zaman maskesi (SpecAugment), eğitimde."""
    x = x.clone()
    for i in range(x.shape[0]):
        f = rng.integers(0, 6); f0 = rng.integers(0, N_MEL - f)
        t = rng.integers(0, 12); t0 = rng.integers(0, N_CERCEVE - t)
        x[i, :, f0:f0 + f, :] = 0
        x[i, :, :, t0:t0 + t] = 0
    return x


def govde_yukle(model, yol, gen):
    """Gömme eğiticisinin gen + state_dict kaydından yalnız gövdeyi yükler."""
    kayit = torch.load(yol, map_location="cpu", weights_only=True)
    if not isinstance(kayit, dict) or "gen" not in kayit or "state_dict" not in kayit:
        raise ValueError("Gövde dosyası gen ve state_dict içermeli; egit_gomme.py --agirlik-kaydet kullanın.")
    if kayit["gen"] != gen:
        raise ValueError(f"Gövde genişliği uyuşmuyor: dosyada gen={kayit['gen']}, --gen={gen}.")
    if not isinstance(kayit["state_dict"], dict):
        raise ValueError("Gövde dosyasındaki state_dict bir sözlük olmalı.")
    durum = {k[len("govde."):]: v for k, v in kayit["state_dict"].items()
             if k.startswith("govde.")}
    try:
        eksik, fazla = model.govde.load_state_dict(durum, strict=False)
        if fazla or any(not k.startswith(str(len(model.govde) - 5)) and not k.startswith(str(len(model.govde) - 4)) for k in eksik):
            raise RuntimeError(f"eksik={eksik} fazla={fazla}")
        if eksik:
            print(f"yeni (rastgele başlayan) gövde katmanları: {sorted(set(k.split('.')[0] for k in eksik))}")
    except RuntimeError as e:
        raise ValueError(f"Gövde katmanları/boyutları uyuşmuyor (gen={gen}): {e}") from e
    print(f"gövde yüklendi: {yol} (gen={gen})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default="training/veri")
    ap.add_argument("--model", default="model")
    ap.add_argument("--donem", type=int, default=30)
    ap.add_argument("--far", type=float, default=0.01, help="doğrulamada hedef yanlış kelime oranı")
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--zaman-conv", type=int, default=0, help="son bloktan sonra zamanda 1xN conv (vars 0: yok)")
    ap.add_argument("--govde-agirlik", default=None,
                    help="egit_gomme.py --agirlik-kaydet ile üretilen PyTorch dosyası")
    ap.add_argument("--dondur-donem", type=int, default=0,
                    help="ilk N dönem gövde ve BatchNorm istatistiklerini dondur")
    ap.add_argument("--ek-veri", default="",
                    help="virgülle ek npz (X, y, konusmaci), ör. zor_negatif.py çıktıları ('diger' örnekleri)")
    ap.add_argument("--agirlik-taban", action="store_true",
                    help="sınıf ağırlıklarını yalnız temel veriden (--veri) hesapla: ek veri 'diger' ağırlığını sulandırmaz")
    a = ap.parse_args()
    if a.dondur_donem < 0:
        ap.error("--dondur-donem sıfır veya pozitif olmalı")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    d = np.load(Path(a.veri) / "egitim.npz")
    siniflar = json.loads((Path(a.veri) / "siniflar.json").read_text())
    X, y, k = d["X"].astype(np.float32), d["y"], d["konusmaci"]
    n_taban = len(y)
    for yol in [p for p in a.ek_veri.split(",") if p]:
        e = np.load(yol)
        X = np.concatenate([X, e["X"].astype(np.float32)])
        y = np.concatenate([y, e["y"].astype(y.dtype)])
        k = np.concatenate([k, e["konusmaci"].astype(k.dtype)])
        print(f"ek veri {yol}: {len(e['y'])} örnek")
    kon = np.unique(k[k >= 0])
    val_kon = set(rng.choice(kon, max(1, len(kon) // 10), replace=False).tolist())
    val = np.array([(kk in val_kon) if kk >= 0 else (rng.random() < 0.1) for kk in k])
    Xt, yt = torch.tensor(X[~val])[:, None], torch.tensor(y[~val])
    Xv, yv = torch.tensor(X[val])[:, None], torch.tensor(y[val])
    print(f"eğitim {len(yt)}, doğrulama {len(yv)}, sınıflar {siniflar}")

    ya = yt.numpy()
    if a.agirlik_taban:
        ya = y[(~val) & (np.arange(len(y)) < n_taban)]
    agirlik = torch.tensor(len(ya) / (len(siniflar) * np.bincount(ya, minlength=len(siniflar)).clip(1)), dtype=torch.float32)
    m = KelimeCNN(len(siniflar), a.gen, a.zaman_conv)
    if a.govde_agirlik:
        govde_yukle(m, a.govde_agirlik, a.gen)
    # Tüm parametreler baştan optimizörde: çözülünce gövde de güncellenir.
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.donem * ((len(yt) + 63) // 64))
    kayip = nn.CrossEntropyLoss(weight=agirlik, label_smoothing=0.05)
    en_iyi, durum = -1, None
    for ep in range(a.donem):
        m.train()
        if a.dondur_donem:
            donuk = ep < a.dondur_donem
            m.govde.requires_grad_(not donuk)
            if donuk:
                m.govde.eval()  # Ağırlıklarla birlikte BatchNorm sayaçlarını da sabit tut.
                if a.zaman_conv:   # yeni zaman katmanı (yüklenmedi) donmaz, öğrenir
                    for k in m.govde[-5:-2]:
                        k.requires_grad_(True); k.train()
            if ep == 0 or ep == a.dondur_donem:
                print("gövde donduruldu" if donuk else "gövde çözüldü")
        sira = torch.randperm(len(yt))
        for i in range(0, len(yt), 64):
            b = sira[i:i + 64]
            opt.zero_grad()
            l = kayip(m(spec_augment(Xt[b], rng)), yt[b])
            l.backward()
            opt.step(); sch.step()
        m.eval()
        with torch.no_grad():
            pv = m(Xv).argmax(1)
        dog = (pv == yv).float().mean().item()
        print(f"dönem {ep + 1:2d}  kayıp {l.item():.3f}  doğrulama {dog:.3f}")
        if dog >= en_iyi:
            en_iyi, durum = dog, {kk: v.clone() for kk, v in m.state_dict().items()}
    m.load_state_dict(durum)
    m.eval()

    # eşik seçimi
    K = len(siniflar) - 2
    with torch.no_grad():
        P = torch.softmax(m(Xv), 1).numpy()
    neg = yv.numpy() >= K
    skor_neg = P[neg, :K].max(1)
    esik = float(np.quantile(skor_neg, 1 - a.far, method="higher")) if neg.any() else 0.5
    esik = max(esik, 0.5)
    print(f"en iyi doğrulama {en_iyi:.3f}, kelime eşiği {esik:.3f} (FAR {a.far})")

    out = Path(a.model)
    out.mkdir(parents=True, exist_ok=True)
    ornek = torch.zeros(1, 1, N_MEL, N_CERCEVE)
    torch.onnx.export(m, ornek, out / "kws_cnn.onnx", input_names=["girdi"], output_names=["logit"],
                      opset_version=11, dynamo=False)
    import onnx
    from onnx import shape_inference
    # TIDL statik ve tanımlı ara boyut ister: şekil çıkarımını modele yaz
    m_onnx = shape_inference.infer_shapes(onnx.load(out / "kws_cnn.onnx"))
    onnx.checker.check_model(m_onnx)
    onnx.save(m_onnx, out / "kws_cnn.onnx")
    np.save(out / "kalibrasyon.npy", X[~val][rng.choice((~val).sum(), min(64, int((~val).sum())), replace=False)][:, None].astype(np.float32))
    (out / "meta.json").write_text(json.dumps({
        "siniflar": siniflar, "kelime_sayisi": K, "esik": esik, "far_hedef": a.far,
        "dogrulama_dogruluk": en_iyi, "girdi": [1, 1, N_MEL, N_CERCEVE],
        "on_isleme": "training/dsp.py log_mel: 16 kHz, pencere 400, adim 160, n_fft 512, 40 mel 100-4000 Hz"},
        ensure_ascii=False, indent=1))
    n_par = sum(p.numel() for p in m.parameters())
    print(f"kaydedildi: {out / 'kws_cnn.onnx'}  ({n_par} parametre)")


if __name__ == "__main__":
    main()
