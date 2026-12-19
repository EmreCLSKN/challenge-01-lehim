# dosya: 40_noron_buda.py — v2 (kare kare toplar, 8 GB'a sığar): görüntü katmanlarının ileri beslemesinden az katkılı nöronları çıkarır (eğitim yok, GPU)
#
# Her katmanda 4736 ara nöron var. Nöron çıkarılınca oluşan hata, kalan nöronların çıkış ağırlıkları EN KÜÇÜK KARELERLE (kapalı formül)
# yeniden hesaplanarak en aza indirilir: kalanlar, çıkanların işini üstlenir. Geri yayılım yok. Hangi nöronun çıkacağı da aynı matristen
# gelir (Optimal Brain Surgeon ölçüsü: çıkarılınca telafi edilemeyen hata). Katmanlar sırayla işlenir: sonraki, öncekinin gerçek çıktısını görür.
# SONUÇ (2026-12-19): DEĞMEZ, kullanılmadı. Kartta k01: 4736 nöron 48 ms, 3552 48 ms, 2368 45 ms. Doğruluk ise %25 çıkarınca bile düşüyor
# (yakın insan 94,8 -> 92,3, araç 59,0 -> 57,4; katman başına çıkış uyumu 17 dB, %50'de 12 dB).
# Çalıştırma: python 40_noron_buda.py <kalan nöron sayıları...>      örn. 3552 2368
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

import olc
from sam3_hafif import DROP_DETR_ENCODER, DROP_VISION, LightSam3, preprocess

study = __import__("21_canli_izgara")
GRID, FRAMES, DAMP = (24, 24), 60, 0.01
OUT = os.path.join(olc.DATA_DIR, "canli", "budama")


@torch.no_grad()
def main():
    os.makedirs(OUT, exist_ok=True)
    lists = olc.split_lists()
    load = lambda name: torch.from_numpy(preprocess(cv2.imread(os.path.join(olc.DATA_DIR, "kareler", name + ".jpg")), *GRID)).to("cuda")
    calibration = [load(name) for name in lists["secim"][:: max(1, len(lists["secim"]) // FRAMES)]]
    tests, reference = {name: load(name) for name in lists["test"]}, {name: olc.load_reference(name) for name in lists["test"]}
    margin = np.array(json.load(open(os.path.join(olc.DATA_DIR, "canli_paylar.json")))["336x336"], np.float32)
    queries = torch.tensor(json.load(open(os.path.join(olc.DATA_DIR, "canli", "sorgular_24x24.json")))["120"], device="cuda")

    def fresh():
        model = LightSam3(*GRID, DROP_VISION, DROP_DETR_ENCODER, dtype=torch.float32).eval()
        decoder = model.detr_decoder
        decoder.layers = nn.ModuleList(list(decoder.layers)[:4])
        decoder.query_embed.weight.data, decoder.reference_points.weight.data = decoder.query_embed.weight.data[queries], decoder.reference_points.weight.data[queries]
        return model

    def show(title, model):
        rows = {}
        for name, pixels in tests.items():
            scores, boxes = model(pixels)[:2]
            rows[name] = olc.to_rows(scores.cpu().numpy(), np.clip(boxes.cpu().numpy() - margin, 0, 1))
        text = []
        for limit in (0.0, 0.10):
            pairs = [(study.keep_big(rows[name], limit * 0.8), study.mark_small(reference[name], limit)) for name in rows]
            text.append(f"{'yakın' if limit else 'hepsi'}: insan {100 * olc.average_precision(pairs, 0)[0]:.1f} araç {100 * olc.average_precision(pairs, 1)[0]:.1f}")
        print(f"{title:26s} " + "   ".join(text), flush=True)

    model = fresh()
    show("4736 nöron (özgün)", model)
    for keep in [int(value) for value in sys.argv[1:]]:
        model, saved, quality = fresh(), {}, []
        layers, began = list(model.vision_encoder.backbone.layers), time.time()
        for number, layer in enumerate(layers):
            mlp, size = layer.mlp, layer.mlp.fc2.in_features
            total = {"matris": torch.zeros(size, size, device="cuda"), "toplam": torch.zeros(size, device="cuda"), "adet": 0}

            def gather(_, inputs):
                flat = inputs[0].reshape(-1, size).float()
                total["matris"] += flat.T @ flat
                total["toplam"] += flat.sum(0)
                total["adet"] += len(flat)

            hook = mlp.fc2.register_forward_pre_hook(gather)
            for pixels in calibration:
                model.vision_encoder.backbone(pixels)
            hook.remove()
            mean = total["toplam"].double() / total["adet"]
            exact = total.pop("matris").double() / total["adet"] - torch.outer(mean, mean)      # sapma (bias) ayrı düzeltilir
            hessian = exact.clone()
            hessian.diagonal().add_(DAMP * hessian.diagonal().mean())
            weight = mlp.fc2.weight.data.double()                # [1024, 4736]
            # Nöronlar dörder adımda çıkarılır: her adımda kalanlara göre yeniden puanlanır
            left = torch.arange(weight.shape[1], device="cuda")
            for goal in np.linspace(weight.shape[1], keep, 5).astype(int)[1:]:
                part = hessian[left][:, left]
                inverse = torch.linalg.inv(part)
                current = weight @ hessian[:, left] @ inverse    # kalanlarla en iyi çıkış ağırlıkları
                worth = (current ** 2).sum(0) / inverse.diagonal()
                left = left[torch.sort(torch.argsort(-worth)[:goal]).values]
            current = weight @ hessian[:, left] @ torch.linalg.inv(hessian[left][:, left])
            full = weight.clone()                                # hata = (W - W_yeni) etkinlik; gücü doğrudan matristen hesaplanır
            full[:, left] -= current
            quality.append(10 * np.log10(float(((weight @ exact) * weight).sum() / ((full @ exact) * full).sum())))
            bias = mlp.fc2.bias.data.double() + weight @ mean - current @ mean[left]
            for old, rows, columns in ((mlp.fc1, left, None), (mlp.fc2, None, left)):
                new = nn.Linear(old.in_features if columns is None else keep, keep if columns is None else old.out_features, device="cuda")
                new.weight.data, new.bias.data = (old.weight.data[rows], old.bias.data[rows]) if columns is None else (current.float(), bias.float())
                setattr(mlp, "fc1" if columns is None else "fc2", new)
            saved[number] = {"kalan": left.cpu().numpy(), "agirlik": current.float().cpu().numpy(), "sapma": bias.float().cpu().numpy()}
            del exact, hessian, part, inverse, full
            torch.cuda.empty_cache()
            print(f"   katman {number}: {quality[-1]:.1f} dB, {time.time() - began:.0f} sn", flush=True)
        np.savez(os.path.join(OUT, f"nor_{keep}.npz"), **{f"{number}_{key}": value for number, item in saved.items() for key, value in item.items()})
        show(f"{keep} nöron (%{100 * keep // 4736})", model)
        print("   katman başına çıkış uyumu (dB):", [round(value, 1) for value in quality], flush=True)


if __name__ == "__main__":
    main()
