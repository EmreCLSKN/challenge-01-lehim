#!/usr/bin/env python3
"""Wasteye segmentasyon modelini eğitir.

Veri:
  --sentetik  sentetik_tepsi.py çıktısı (tam etiket: 0 arka_plan, 1 tepsi, 2 yemek, 255 yok say)
  --foodseg   foodseg_hazirla.py çıktısındaki foodseg/ (kısmi etiket: 1 yemek, 0 "yemek değil")
              "yemek değil" pikseller için kayıp -log(p_arka_plan + p_tepsi): model bu pikselin arka plan mı
              tepsi mi olduğuna kendisi karar verir, yalnız yemek olmadığını öğrenir.
  --gercek    (isteğe bağlı) elle etiketli gerçek eğitim kareleri; test-seti burada KULLANILMAZ.

    python egit.py --sentetik S --foodseg F --cikti C --adim 8000
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model_tanimi import GIRIS_G, GIRIS_Y, WasteyeSeg

YEMEK_DEGIL = 3


def listele(kok: Path) -> list[tuple[Path, Path]]:
    ciftler = []
    for g in sorted((kok / "goruntuler").glob("*.jpg")):
        m = kok / "maskeler" / (g.stem + ".png")
        if m.exists():
            ciftler.append((g, m))
    return ciftler


class SegVeri(Dataset):
    def __init__(self, ciftler, tur, artir: bool):
        # tur: tek bir metin ("tam" / "foodseg") ya da her örnek için bir liste
        self.ciftler, self.artir = ciftler, artir
        self.turler = tur if isinstance(tur, list) else [tur] * len(ciftler)

    def __len__(self):
        return len(self.ciftler)

    def _kirp(self, img, m):
        h, w = m.shape
        hedef_oran = GIRIS_G / GIRIS_Y
        if self.artir:
            alan = random.uniform(0.45, 1.0)
            oran = hedef_oran * math.exp(random.uniform(-0.25, 0.25))
        else:
            alan, oran = 1.0, hedef_oran
        cw = min(w, int(round(math.sqrt(alan * w * h * oran))))
        ch = min(h, int(round(cw / oran)))
        cw = min(w, int(round(ch * oran)))
        x0 = random.randint(0, w - cw) if self.artir else (w - cw) // 2
        y0 = random.randint(0, h - ch) if self.artir else (h - ch) // 2
        img = img[y0:y0 + ch, x0:x0 + cw]
        m = m[y0:y0 + ch, x0:x0 + cw]
        if self.artir and random.random() < 0.3:  # letterbox: dikey/4:3 görüntüler gibi gri dolgu
            k = random.uniform(0.55, 1.0)
            nw, nh = max(8, int(GIRIS_G * k)), GIRIS_Y
            if random.random() < 0.5:
                nw, nh = GIRIS_G, max(8, int(GIRIS_Y * k))
            x0, y0 = (GIRIS_G - nw) // 2, (GIRIS_Y - nh) // 2
            ti = np.full((GIRIS_Y, GIRIS_G, 3), 114, np.uint8)
            tm = np.full((GIRIS_Y, GIRIS_G), 0, np.uint8)
            ti[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            tm[y0:y0 + nh, x0:x0 + nw] = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)
            return ti, tm  # dolgu = arka_plan (0)
        img = cv2.resize(img, (GIRIS_G, GIRIS_Y), interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, (GIRIS_G, GIRIS_Y), interpolation=cv2.INTER_NEAREST)
        return img, m

    def __getitem__(self, i):
        g, mp_ = self.ciftler[i]
        img = cv2.imread(str(g), cv2.IMREAD_COLOR)[..., ::-1]  # RGB
        m = cv2.imread(str(mp_), cv2.IMREAD_GRAYSCALE)
        if self.turler[i] == "foodseg":
            m = np.where(m > 0, 2, YEMEK_DEGIL).astype(np.uint8)
        img, m = self._kirp(img, m)
        if self.artir:
            if random.random() < 0.5:
                img, m = img[:, ::-1], m[:, ::-1]
            if random.random() < 0.5:
                img, m = img[::-1], m[::-1]
            img = img.astype(np.float32)
            img = img * random.uniform(0.7, 1.3) + random.uniform(-25, 25)
            img *= np.array([random.uniform(0.88, 1.12) for _ in range(3)], np.float32)
            gri = img.mean(axis=2, keepdims=True)
            img = gri + (img - gri) * random.uniform(0.6, 1.4)
            if random.random() < 0.2:
                img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.5, 1.5))
            img += np.random.normal(0, random.uniform(0, 5), img.shape).astype(np.float32)
            img = np.clip(img, 0, 255)
        x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32).transpose(2, 0, 1))
        y = torch.from_numpy(np.ascontiguousarray(m).astype(np.int64))
        return x, y


def kayip(logit: torch.Tensor, hedef: torch.Tensor) -> torch.Tensor:
    logit = F.interpolate(logit, size=hedef.shape[-2:], mode="bilinear", align_corners=False)
    logp = F.log_softmax(logit, dim=1)
    tam = hedef < 3
    kismi = hedef == YEMEK_DEGIL
    t = torch.where(tam, hedef, torch.full_like(hedef, 255))
    k_tam = F.nll_loss(logp, t, ignore_index=255, reduction="sum")
    k_kismi = -torch.logsumexp(logp[:, :2], dim=1)[kismi].sum()
    n = (tam.sum() + kismi.sum()).clamp(min=1)
    return (k_tam + k_kismi) / n


@torch.no_grad()
def degerlendir(model, yukleyici, cihaz, sinif=3):
    """Tam etiketli veri: sınıf başına IoU. Kısmi (FoodSeg) veri: yemek-ikili IoU."""
    model.eval()
    kes = torch.zeros(sinif, dtype=torch.float64)
    bir = torch.zeros(sinif, dtype=torch.float64)
    yk = yb = 0.0
    for x, y in yukleyici:
        x = x.to(cihaz)
        lg = model(x)
        lg = F.interpolate(lg, size=y.shape[-2:], mode="bilinear", align_corners=False)
        p = lg.argmax(1).cpu()
        tam = y < 3
        for c in range(sinif):
            pc, yc = (p == c) & tam, (y == c) & tam
            kes[c] += (pc & yc).sum()
            bir[c] += (pc | yc).sum()
        gecerli = y != 255
        py, yy = (p == 2) & gecerli, (y == 2) & gecerli
        yk += float((py & yy).sum())
        yb += float((py | yy).sum())
    model.train()
    iou = (kes / bir.clamp(min=1)).tolist()
    return {"iou": iou, "miou": float(np.mean(iou)), "yemek_iou_ikili": yk / max(yb, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sentetik", type=Path, nargs="+", required=True)
    ap.add_argument("--foodseg", type=Path, required=True)
    ap.add_argument("--gercek", type=Path, default=None)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--adim", type=int, default=8000)
    ap.add_argument("--yigin", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--foodseg-orani", type=float, default=0.35)
    ap.add_argument("--isci", type=int, default=8)
    ap.add_argument("--cihaz", default="auto")
    ap.add_argument("--devam", type=Path, default=None)
    a = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    a.cikti.mkdir(parents=True, exist_ok=True)
    if a.cihaz == "auto":
        cihaz = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
    else:
        cihaz = a.cihaz
    print("cihaz:", cihaz, flush=True)

    sy = [c for d in a.sentetik for c in listele(d)]
    random.Random(1).shuffle(sy)
    sy_val, sy_tr = sy[:300], sy[300:]
    fs_tr = listele(a.foodseg / "train")
    fs_val = listele(a.foodseg / "val")[:400]
    gr_tr = listele(a.gercek) if a.gercek else []
    print(f"sentetik {len(sy_tr)}/{len(sy_val)}, foodseg {len(fs_tr)}/{len(fs_val)}, gercek {len(gr_tr)}",
          flush=True)

    # Karışık örnekleyici: her yığında oranlı kaynak
    turler = ["tam"] * (len(sy_tr) + len(gr_tr) * 5) + ["foodseg"] * len(fs_tr)
    tr = SegVeri(sy_tr + gr_tr * 5 + fs_tr, turler, True)
    agirlik = np.array([a.foodseg_orani / max(1, len(fs_tr)) if t == "foodseg"
                        else (1 - a.foodseg_orani) / max(1, len(turler) - len(fs_tr)) for t in turler])
    ornekleyici = torch.utils.data.WeightedRandomSampler(agirlik, num_samples=a.adim * a.yigin, replacement=True)
    tr_y = DataLoader(tr, batch_size=a.yigin, sampler=ornekleyici, num_workers=a.isci, drop_last=True,
                      persistent_workers=True)
    v_sy = DataLoader(SegVeri(sy_val, "tam", False), batch_size=16, num_workers=4)
    v_fs = DataLoader(SegVeri(fs_val, "foodseg", False), batch_size=16, num_workers=4)

    model = WasteyeSeg().to(cihaz)
    if a.devam:
        model.load_state_dict(torch.load(a.devam, map_location="cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    zamanlayici = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.adim, pct_start=0.05)
    gunluk = []
    en_iyi = -1.0
    t0 = time.time()
    ort_kayip = 0.0
    for adim, (x, y) in enumerate(tr_y, 1):
        x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
        k = kayip(model(x), y)
        opt.zero_grad(set_to_none=True)
        k.backward()
        opt.step()
        zamanlayici.step()
        ort_kayip = 0.98 * ort_kayip + 0.02 * float(k) if adim > 1 else float(k)
        if adim % 50 == 0:
            print(f"adım {adim}/{a.adim} kayıp {ort_kayip:.4f} {(time.time() - t0) / adim:.2f} sn/adım", flush=True)
        if adim % 1000 == 0 or adim == a.adim:
            s = degerlendir(model, v_sy, cihaz)
            f = degerlendir(model, v_fs, cihaz)
            kayit = {"adim": adim, "sentetik_miou": s["miou"], "sentetik_iou": s["iou"],
                     "foodseg_yemek_iou": f["yemek_iou_ikili"], "kayip": ort_kayip}
            gunluk.append(kayit)
            print("DEĞERLENDİRME", json.dumps(kayit), flush=True)
            puan = 0.5 * s["miou"] + 0.5 * f["yemek_iou_ikili"]
            torch.save(model.state_dict(), a.cikti / "son.pt")
            if puan > en_iyi:
                en_iyi = puan
                torch.save(model.state_dict(), a.cikti / "en_iyi.pt")
            (a.cikti / "gunluk.json").write_text(json.dumps(gunluk, indent=1), encoding="utf-8")
        if adim >= a.adim:
            break


if __name__ == "__main__":
    main()
