"""v8 (g=16/24/32) -> TIDL'e uygun ham+ArgMax ONNX (2026-12-09). ../v7/hazirla.py ile ayni duzeltme:
ilk Resize tam x2 + kirpma (TIDL esit olcek), normalizasyon 1x1 Conv, cikis ArgMax (surus_o1 arayuzu).

Kullanim: MINI_640=1 python hazirla.py   (meb-egitim-venv)
Cikti: model_v8_g{G}_esit_hamarg.onnx + hazirla_rapor.json (CM3W dogrulama setinde orijinal/esit mIoU ve uyum)
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.expanduser("~/tidl/v7"))
sys.path.insert(0, os.path.expanduser("~/Masaüstü/mebSerit/model"))
assert os.environ.get("MINI_640") == "1", "MINI_640=1 ile calistir"
from modeller import GIRIS_HW, MiniUNet  # noqa: E402
from veri import SeritVeri, adlari_bol  # noqa: E402
from egit import iou_hesapla  # noqa: E402
import hazirla as V7  # noqa: E402  EsitUNet, HamArg

MODEL_DIZIN = os.path.expanduser("~/Masaüstü/mebSerit/model")
VERI = os.environ.get("V8_VERI", os.path.expanduser("~/Masaüstü/mebSerit/etiketleme/veri/egitim_20261209_v8"))
CIKTI = os.path.dirname(os.path.abspath(__file__))
GLER = [int(g) for g in os.environ.get("GLER", "16,24,32").split(",")]


class EsitG(V7.EsitUNet):
    pass


def yukle(sinif, g, yol):
    m = sinif(g=g)
    m.load_state_dict(torch.load(yol, map_location="cpu"))
    return m.eval()


def main():
    import cv2
    import onnxruntime as ort
    _, dog_ad = adlari_bol(VERI, "dog")
    ds = SeritVeri(VERI, dog_ad)
    X = torch.stack([ds[i][0] for i in range(len(ds))])
    Y = np.stack([ds[i][1].numpy() if torch.is_tensor(ds[i][1]) else ds[i][1] for i in range(len(ds))])
    HAM = np.stack([cv2.imread(os.path.join(VERI, "goruntu", a + ".png")).transpose(2, 0, 1) for a in dog_ad]).astype(np.float32)
    print(f"dogrulama {len(dog_ad)} kare")
    rapor = {}
    for g in GLER:
        yol = f"{MODEL_DIZIN}/calisma/mini_v8_g{g}/en_iyi.pt"
        if not os.path.exists(yol):
            print("yok:", yol); continue
        tahmin = {}
        with torch.no_grad():
            for tur, sinif in (("orijinal", MiniUNet), ("esit", EsitG)):
                m = yukle(sinif, g, yol)
                p = torch.cat([m(X[i:i + 16]).argmax(1) for i in range(0, len(X), 16)]).numpy()
                iou = iou_hesapla(p, Y); tahmin[tur] = p
                rapor[f"g{g}_{tur}"] = {"mIoU": round(float(np.mean(list(iou.values()))), 4), "IoU": {s: round(v, 4) for s, v in iou.items()}}
                print(f"g{g} {tur:8s} mIoU {rapor[f'g{g}_{tur}']['mIoU']:.4f}")
        rapor[f"g{g}_uyum"] = round(float((tahmin["orijinal"] == tahmin["esit"]).mean()), 5)
        sar = V7.HamArg(yukle(EsitG, g, yol)).eval()
        oy = os.path.join(CIKTI, f"model_v8_g{g}_esit_hamarg.onnx")
        torch.onnx.export(sar, torch.zeros(1, 3, *GIRIS_HW), oy, opset_version=17, input_names=["goruntu"],
                          output_names=["sinif"], dynamo=False)
        s = ort.InferenceSession(oy, providers=["CPUExecutionProvider"])
        o = np.concatenate([s.run(None, {"goruntu": HAM[i:i + 1]})[0] for i in range(len(HAM))])[:, 0]
        rapor[f"onnx_g{g}"] = {"torch_esit_uyum": round(float((o == tahmin["esit"]).mean()), 5),
                               "mIoU": round(float(np.mean(list(iou_hesapla(o, Y).values()))), 4)}
        print(f"ONNX g{g}: {rapor[f'onnx_g{g}']}  orijinal<->esit uyum {rapor[f'g{g}_uyum']}")
    json.dump(rapor, open(os.path.join(CIKTI, "hazirla_rapor.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
