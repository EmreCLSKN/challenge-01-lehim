"""Gömme (embedding) modeli: çok sayıda kelimeyle (MSWC Türkçe) eğitilir, kartta yeni kelime
birkaç örnekle kaydedilir (kelime_kaydet.py), yeniden eğitim gerekmez.

Gövde, sınıflandırıcıyla aynıdır (Conv-BN-ReLU, MaxPool, GAP: TIDL uyumlu); sonuna 64 boyutlu
doğrusal gömme katmanı eklenir. Eğitimde kosinüs sınıflandırıcı + toplamsal pay (AM-softmax)
kullanılır, böylece gömmeler kosinüs benzerliğiyle karşılaştırılmaya uygun olur.
ONNX çıktısı 'gomme' [1, 64]; normalleştirme ve benzerlik CPU'da (training/model.py).

  python3 training/veri_hazirla.py --kaynak kaynak --tum-kelimeler --tekrar 1 --egitim training/veri_gomme
  python3 training/egit_gomme.py --veri training/veri_gomme --model model
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from egit import N_CERCEVE, N_MEL, KelimeCNN, spec_augment

BOYUT = 64


class Gomme(nn.Module):
    def __init__(self, gen: int = 32):
        super().__init__()
        self.govde = KelimeCNN(2, gen).govde
        self.proj = nn.Linear(2 * gen, BOYUT)

    def forward(self, x):
        return self.proj(self.govde(x))


class AMSoftmax(nn.Module):
    def __init__(self, n_sinif, s=20.0, m=0.25):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_sinif, BOYUT) * 0.05)
        self.s, self.m = s, m

    def forward(self, e, y):
        cos = F.normalize(e) @ F.normalize(self.W).t()
        hedef = F.one_hot(y, cos.shape[1]).float()
        return F.cross_entropy(self.s * (cos - self.m * hedef), y), cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default="training/veri_gomme")
    ap.add_argument("--model", default="model")
    ap.add_argument("--donem", type=int, default=30)
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--agirlik-kaydet", default=None,
                    help="ince ayar için isteğe bağlı PyTorch ağırlık dosyası (gen + state_dict)")
    a = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d = np.load(Path(a.veri) / "egitim.npz")
    siniflar = json.loads((Path(a.veri) / "siniflar.json").read_text())
    X, y, k = d["X"].astype(np.float32), d["y"], d["konusmaci"]
    val = rng.random(len(y)) < 0.08
    Xt, yt = torch.tensor(X[~val])[:, None], torch.tensor(y[~val])
    Xv, yv = torch.tensor(X[val])[:, None], torch.tensor(y[val])
    print(f"{len(siniflar)} sınıf, eğitim {len(yt)}, doğrulama {len(yv)}")

    m, bas = Gomme(a.gen), AMSoftmax(len(siniflar))
    params = list(m.parameters()) + list(bas.parameters())
    opt = torch.optim.AdamW(params, 2e-3, weight_decay=1e-3)
    adim = a.donem * ((len(yt) + 127) // 128)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=adim)
    en_iyi, durum = -1, None
    for ep in range(a.donem):
        m.train(); bas.train()
        sira = torch.randperm(len(yt))
        for i in range(0, len(yt), 128):
            b = sira[i:i + 128]
            opt.zero_grad()
            l, _ = bas(m(spec_augment(Xt[b], rng)), yt[b])
            l.backward(); opt.step(); sch.step()
        m.eval(); bas.eval()
        with torch.no_grad():
            _, cos = bas(m(Xv), yv)
        dog = (cos.argmax(1) == yv).float().mean().item()
        print(f"dönem {ep + 1:2d}  kayıp {l.item():.3f}  doğrulama {dog:.3f}")
        if dog >= en_iyi:
            en_iyi, durum = dog, {kk: v.clone() for kk, v in m.state_dict().items()}
    m.load_state_dict(durum); m.eval()
    if a.agirlik_kaydet:
        agirlik_yolu = Path(a.agirlik_kaydet)
        agirlik_yolu.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"gen": a.gen, "state_dict": m.state_dict()}, agirlik_yolu)
        print(f"ince ayar ağırlıkları: {agirlik_yolu}")

    out = Path(a.model)
    out.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(m, torch.zeros(1, 1, N_MEL, N_CERCEVE), out / "kws_gomme.onnx",
                      input_names=["girdi"], output_names=["gomme"], opset_version=11, dynamo=False)
    import onnx
    from onnx import shape_inference
    mo = shape_inference.infer_shapes(onnx.load(out / "kws_gomme.onnx"))
    onnx.checker.check_model(mo)
    onnx.save(mo, out / "kws_gomme.onnx")
    np.save(out / "kalibrasyon.npy", X[rng.choice(len(X), min(64, len(X)), replace=False)][:, None])
    meta = {"tur": "gomme", "onnx": "kws_gomme.onnx", "boyut": BOYUT, "egitim_kelime_sayisi": len(siniflar),
            "dogrulama_dogruluk": en_iyi, "girdi": [1, 1, N_MEL, N_CERCEVE],
            "on_isleme": "training/dsp.py log_mel: 16 kHz, pencere 400, adim 160, n_fft 512, 40 mel 100-4000 Hz"}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"kaydedildi: {out / 'kws_gomme.onnx'} (doğrulama {en_iyi:.3f}). Sıradaki: kelime_kaydet.py")


if __name__ == "__main__":
    main()
