"""v7 -> TIDL'e uygun ONNX (2026-12-06).

Sorun: 360 satir girişte kodlayici 45 -> 23 satira iniyor; ilk Resize 23x40 -> 45x80
(yukseklik x1,957, genislik x2) -> TIDL "Width and Height scale should be same" -> CPU'ya dusuyor,
model iki alt grafa bolunuyor.
Cozum (yeniden egitim yok): Resize'i tam x2 (23 -> 46) yap, ilk 45 satiri al (Slice).
Ornekleme noktalari en cok ~yarim kaba hucre (girişte ~8 px, alt kenarda) kayar -> etkisi olculur.

Ham+ArgMax sarmalayici (surus_o1.py arayuzu, model_v6c_hamarg.onnx ile ayni):
  giris 'goruntu' 1x3x360x640 ham BGR 0-255 float32 -> cikis 'sinif' 1x1x90x160 int64.
  Normalizasyon 1x1 Conv olarak ayri katman (ilk konvolusyona gomulmez -> kenar dolgusu birebir ayni).

Kullanim: MINI_640=1 python hazirla.py   (meb-egitim-venv)
"""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_DIZIN = os.path.expanduser("~/Masaüstü/mebSerit/model")
sys.path.insert(0, MODEL_DIZIN)
assert os.environ.get("MINI_640") == "1", "MINI_640=1 ile calistir"
from modeller import GIRIS_HW, ORTALAMA, SAPMA, MiniUNet  # noqa: E402
from veri import SeritVeri, adlari_bol  # noqa: E402
from egit import iou_hesapla  # noqa: E402

VERI = os.path.expanduser("~/Masaüstü/mebSerit/etiketleme/veri/egitim_20261206_v7")
CIKTI = os.path.dirname(os.path.abspath(__file__))
AGIRLIK = {"v6c": f"{MODEL_DIZIN}/calisma/mini_v6c_640/en_iyi.pt",
           "v7": f"{MODEL_DIZIN}/calisma/mini_v7_640/en_iyi.pt"}


class EsitUNet(MiniUNet):
    """Ayni agirliklar; ilk buyutme tam x2 + kirpma (TIDL: esit olcek)."""

    def forward(self, x):
        x1 = self.giris(x)
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        x4 = self.e4(x3)
        y = F.interpolate(x4, scale_factor=2.0, mode="bilinear", align_corners=False)
        y = y[:, :, : x3.shape[2]]  # yalniz yukseklik: TIDL tek eksenli Slice ister (genislik zaten 80)
        y = self.d3(torch.cat([y, x3], 1))
        y = F.interpolate(y, scale_factor=2.0, mode="bilinear", align_corners=False)
        y = self.d2(torch.cat([y, x2], 1))
        return self.bas(y)


class HamArg(nn.Module):
    """Ham BGR 0-255 -> (1x1 conv: BGR->RGB, /255, ImageNet normalizasyonu) -> ag -> ArgMax."""

    def __init__(self, ag):
        super().__init__()
        self.norm = nn.Conv2d(3, 3, 1, bias=True)
        w = torch.zeros(3, 3, 1, 1)
        for c in range(3):  # cikis kanali c = RGB c = giris BGR (2-c)
            w[c, 2 - c, 0, 0] = 1.0 / (255.0 * SAPMA[c])
        self.norm.weight.data.copy_(w)
        self.norm.bias.data.copy_(torch.tensor([-ORTALAMA[c] / SAPMA[c] for c in range(3)]))
        self.ag = ag

    def forward(self, x):
        return torch.argmax(self.ag(self.norm(x)), dim=1, keepdim=True)


def yukle(sinif, yol):
    m = sinif()
    m.load_state_dict(torch.load(yol, map_location="cpu"))
    return m.eval()


def main():
    _, dog_ad = adlari_bol(VERI, "dog_o1")
    ds = SeritVeri(VERI, dog_ad)
    X = torch.stack([ds[i][0] for i in range(len(ds))])
    Y = np.stack([ds[i][1].numpy() if torch.is_tensor(ds[i][1]) else ds[i][1] for i in range(len(ds))])
    import cv2
    HAM = np.stack([cv2.imread(os.path.join(VERI, "goruntu", a + ".png")).transpose(2, 0, 1)
                    for a in dog_ad]).astype(np.float32)
    assert HAM.shape[2:] == GIRIS_HW, HAM.shape
    print(f"dogrulama {len(dog_ad)} kare, giris {tuple(X.shape)}, hedef {Y.shape}")

    rapor, tahmin = {}, {}
    with torch.no_grad():
        for ad, yol in AGIRLIK.items():
            for tur, sinif in (("orijinal", MiniUNet), ("esit", EsitUNet)):
                m = yukle(sinif, yol)
                p = torch.cat([m(X[i:i + 16]).argmax(1) for i in range(0, len(X), 16)]).numpy()
                iou = iou_hesapla(p, Y)
                k = f"{ad}_{tur}"
                tahmin[k] = p
                rapor[k] = {"mIoU": round(float(np.mean(list(iou.values()))), 4),
                            "IoU": {s: round(v, 4) for s, v in iou.items()}}
                print(f"{k:14s} mIoU {rapor[k]['mIoU']:.4f}  " + "  ".join(f"{s}={v:.3f}" for s, v in iou.items()))
    for ad in AGIRLIK:
        a, b = tahmin[f"{ad}_orijinal"], tahmin[f"{ad}_esit"]
        cz_a, cz_b = a == 2, b == 2
        rapor[f"{ad}_uyum"] = {"piksel_uyumu": round(float((a == b).mean()), 5),
                               "kare_min_uyum": round(float((a == b).reshape(len(a), -1).mean(1).min()), 5),
                               "duz_cizgi_iou_orijinale_gore": round(float((cz_a & cz_b).sum() / max(1, (cz_a | cz_b).sum())), 5)}
        print(f"{ad} orijinal<->esit: {rapor[f'{ad}_uyum']}")

    # ONNX: v7 ham+argmax, hem orijinal (kiyas/geri donus) hem esit
    import onnxruntime as ort
    ornek = torch.zeros(1, 3, *GIRIS_HW)
    for tur, sinif in (("orijinal", MiniUNet), ("esit", EsitUNet)):
        sar = HamArg(yukle(sinif, AGIRLIK["v7"])).eval()
        yol = os.path.join(CIKTI, f"model_v7_{tur}_hamarg.onnx")
        torch.onnx.export(sar, ornek, yol, opset_version=17, input_names=["goruntu"],
                          output_names=["sinif"], dynamo=False)
        s = ort.InferenceSession(yol, providers=["CPUExecutionProvider"])
        o = np.concatenate([s.run(None, {"goruntu": HAM[i:i + 1]})[0] for i in range(len(HAM))])[:, 0]
        uy = float((o == tahmin[f"v7_{tur}"]).mean())
        iou = iou_hesapla(o, Y)
        rapor[f"onnx_v7_{tur}"] = {"torch_ile_piksel_uyumu": round(uy, 5),
                                   "mIoU": round(float(np.mean(list(iou.values()))), 4)}
        print(f"ONNX {os.path.basename(yol)}: torch ile uyum {uy*100:.3f}%  mIoU {rapor[f'onnx_v7_{tur}']['mIoU']:.4f}")
    json.dump(rapor, open(os.path.join(CIKTI, "hazirla_rapor.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
