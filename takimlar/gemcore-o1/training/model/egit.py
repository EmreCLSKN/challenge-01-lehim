#!/usr/bin/env python3
"""Serit segmentasyon modeli egitimi + ONNX aktarimi.

  python egit.py --model mini --veri ../etiketleme/veri/kaba --dogrulama video_20260916 \
      --epoch 40 --cikti calisma/mini

Cikti: en_iyi.pt, model.onnx (1x3x180x320 -> 1x7x45x80), rapor.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from modeller import GIRIS_HW, SINIF_SAYISI, model_yap
from veri import YOK_SAY, SeritVeri, adlari_bol

SINIF_ADLARI = ["arka plan", "yol", "duz cizgi", "kesikli", "yaya", "hemzemin", "tumsek"]


def iou_hesapla(tahmin, hedef):
    gecerli = hedef != YOK_SAY
    sonuc = {}
    for s in range(SINIF_SAYISI):
        t, h = (tahmin == s) & gecerli, (hedef == s) & gecerli
        birlesim = (t | h).sum()
        if h.sum() > 0:  # yalniz dogrulamada gercekten bulunan siniflar
            sonuc[SINIF_ADLARI[s]] = float((t & h).sum() / birlesim)
    return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mini", "lraspp"], required=True)
    ap.add_argument("--veri", required=True)
    ap.add_argument("--dogrulama", required=True, help="dogrulamaya ayrilacak video adi oneki")
    ap.add_argument("--epoch", type=int, default=40)
    ap.add_argument("--yigin", type=int, default=16)
    ap.add_argument("--oran", type=float, default=2e-3)
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()

    torch.manual_seed(0)
    os.makedirs(a.cikti, exist_ok=True)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    egit_ad, dog_ad = adlari_bol(a.veri, a.dogrulama)
    print(f"egitim {len(egit_ad)} kare, dogrulama {len(dog_ad)} kare, cihaz {cihaz}")
    egit = DataLoader(SeritVeri(a.veri, egit_ad, artir=True), a.yigin, shuffle=True,
                      num_workers=4, drop_last=True)
    dog = DataLoader(SeritVeri(a.veri, dog_ad), a.yigin, num_workers=4)

    model = model_yap(a.model).to(cihaz)
    parametre = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.oran, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, a.oran, total_steps=a.epoch * len(egit))
    kayip_f = nn.CrossEntropyLoss(ignore_index=YOK_SAY)

    en_iyi, rapor, t0 = -1.0, {}, time.time()
    canli = open(os.path.join(a.cikti, "epochlar.jsonl"), "w")  # 2026-12-09 takım: "epochlari goster" (her epoch bir satir)
    for ep in range(1, a.epoch + 1):
        t_ep = time.time()
        model.train()
        toplam = 0.0
        for x, y in egit:
            x, y = x.to(cihaz), y.to(cihaz)
            kayip = kayip_f(model(x), y)
            opt.zero_grad()
            kayip.backward()
            opt.step()
            plan.step()
            toplam += kayip.item()
        model.eval()
        tahminler, hedefler, dog_kayip = [], [], 0.0
        with torch.no_grad():
            for x, y in dog:
                cik = model(x.to(cihaz))
                dog_kayip += kayip_f(cik, y.to(cihaz)).item()
                tahminler.append(cik.argmax(1).cpu().numpy())
                hedefler.append(y.numpy())
        iou = iou_hesapla(np.concatenate(tahminler), np.concatenate(hedefler))
        miou = float(np.mean(list(iou.values())))
        print(f"epoch {ep:3d} kayip {toplam / len(egit):.3f} mIoU {miou:.3f} "
              + " ".join(f"{k}={v:.2f}" for k, v in iou.items()), flush=True)
        canli.write(json.dumps({"epoch": ep, "toplam_epoch": a.epoch, "egitim_kayip": round(toplam / len(egit), 4),
                                "dog_kayip": round(dog_kayip / max(1, len(dog)), 4), "mIoU": round(miou, 4),
                                "IoU": {k: round(v, 4) for k, v in iou.items()}, "oran": plan.get_last_lr()[0],
                                "sure_sn": round(time.time() - t_ep, 2), "t": round(time.time(), 1)}) + "\n")
        canli.flush()
        if miou > en_iyi:
            en_iyi = miou
            torch.save(model.state_dict(), os.path.join(a.cikti, "en_iyi.pt"))
            rapor = {"model": a.model, "epoch": ep, "mIoU": miou, "IoU": iou}

    model.load_state_dict(torch.load(os.path.join(a.cikti, "en_iyi.pt")))
    model.eval().cpu()
    ornek = torch.zeros(1, 3, *GIRIS_HW)
    torch.onnx.export(model, ornek, os.path.join(a.cikti, "model.onnx"), opset_version=17,
                      input_names=["goruntu"], output_names=["logit"], dynamo=False)
    rapor.update(parametre=parametre, egitim_suresi_sn=round(time.time() - t0, 1),
                 egitim_kare=len(egit_ad), dogrulama_kare=len(dog_ad))
    json.dump(rapor, open(os.path.join(a.cikti, "rapor.json"), "w"), indent=2, ensure_ascii=False)
    print("EN IYI:", json.dumps(rapor, ensure_ascii=False))


if __name__ == "__main__":
    main()
