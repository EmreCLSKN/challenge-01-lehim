"""JAAD videolarindan YOLOX-s-pose ile gercek 2B iskelet izleri cikarir (sozde etiket).

Kimlik bilgisi (hangi iskeletin hangi yayaya ait oldugu) JAAD'in elle etiketlenmis
yaya kutularindan gelir; eklemler kartta calisan ayni YOLOX-s-pose modeliyle bulunur.
Her yaya kutusu baglamiyla birlikte kirpilir (kutu boyunun 1,6 kati kare), 640x640'a
letterbox edilir ve modelden gecirilir. Kutuyla en yuksek IoU'lu tespit secilir.

Boylece egitim verisi, karttaki dedektorun gercek hata karakteristigini (titresim,
eksik eklem, sol/sag karismasi) tasir. Cikti video basina bir .npz dosyasidir; ham
kareler ya da goruntuler kaydedilmez (yalniz sayisal eklem koordinatlari).

Kullanim (GPU onerilir, onnxruntime-gpu):
    python training/jaad_poz_cikar.py --jaad-dir JAAD --klip-dir JAAD/JAAD_clips \
        --model model/yolox_s_pose_640.onnx --cikti-dir /veri/jaad_poz
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from poz_motoru import letterbox_uint8  # noqa: E402

ARAC_EYLEM = {"stopped": 0, "moving_slow": 1, "moving_fast": 2, "decelerating": 3, "accelerating": 4}
OKLUZYON = {"none": 0, "part": 1, "full": 2}


def yaya_kutulari_oku(xml_yolu: Path, min_boy: float) -> Dict[str, Dict[int, Tuple[np.ndarray, int]]]:
    """{iz_id: {kare: (kutu xyxy, okluzyon)}} (tam kapali ve kucuk kutular atlanir)."""
    kok = ET.parse(xml_yolu).getroot()
    izler: Dict[str, Dict[int, Tuple[np.ndarray, int]]] = {}
    for track in kok.findall("track"):
        if track.attrib.get("label") not in ("pedestrian", "ped"):
            continue
        for box in track.findall("box"):
            if box.attrib.get("outside") == "1":
                continue
            oz = {a.attrib.get("name", ""): (a.text or "").strip() for a in box.findall("attribute")}
            okl = OKLUZYON.get(oz.get("occlusion", "none"), 0)
            if okl == 2:
                continue
            k = np.array([float(box.attrib[a]) for a in ("xtl", "ytl", "xbr", "ybr")], dtype=np.float32)
            if k[3] - k[1] < min_boy:
                continue
            iz_id = oz.get("id") or oz.get("old_id") or "bilinmeyen"
            izler.setdefault(iz_id, {})[int(box.attrib["frame"])] = (k, okl)
    return izler


def arac_eylemleri_oku(xml_yolu: Path) -> Dict[int, int]:
    if not xml_yolu.is_file():
        return {}
    kok = ET.parse(xml_yolu).getroot()
    return {int(f.attrib["id"]): ARAC_EYLEM.get(f.attrib.get("action", ""), -1) for f in kok.findall("frame")}


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    kes = iw * ih
    if kes <= 0:
        return 0.0
    return kes / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - kes, 1e-6)


class KirpikPozCikarici:
    def __init__(self, onnx_yolu: Path, cpu: bool = False, tidl_dizin: Optional[Path] = None) -> None:
        import onnxruntime as ort

        if tidl_dizin is not None:
            # T3 Gemstone kartinda C7x (TIDL) ile cikarim: canli demodaki ayni derlenmis model
            self.sess = ort.InferenceSession(
                str(onnx_yolu), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{"tidl_tools_path": "", "artifacts_folder": str(tidl_dizin)}, {}])
            inp = self.sess.get_inputs()[0]
            self.girdi_adi = inp.name
            self.float_girdi = "float" in inp.type
            self.saglayici = self.sess.get_providers()[0]
            return
        if not cpu and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        sag = ["CPUExecutionProvider"] if cpu else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(onnx_yolu), providers=sag)
        inp = self.sess.get_inputs()[0]
        self.girdi_adi = inp.name
        self.float_girdi = "float" in inp.type
        self.saglayici = self.sess.get_providers()[0]

    def cikar(self, kare: np.ndarray, kutu: np.ndarray, baglam: float = 1.6):
        """Tek yaya kutusu icin (17,2) eklem, (17,) guven, skor, IoU dondurur (yoksa None)."""
        H, W = kare.shape[:2]
        cx, cy = 0.5 * (kutu[0] + kutu[2]), 0.5 * (kutu[1] + kutu[3])
        kenar = baglam * max(kutu[3] - kutu[1], kutu[2] - kutu[0])
        x0, y0 = int(round(cx - kenar / 2)), int(round(cy - kenar / 2))
        x1, y1 = int(round(cx + kenar / 2)), int(round(cy + kenar / 2))
        kirp = np.full((y1 - y0, x1 - x0, 3), 114, dtype=np.uint8)
        sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if sx1 <= sx0 or sy1 <= sy0:
            return None
        kirp[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = kare[sy0:sy1, sx0:sx1]

        tuval, olcek, (px, py) = letterbox_uint8(kirp, 640)
        x = np.transpose(tuval, (2, 0, 1))[None]
        x = x.astype(np.float32) if self.float_girdi else x.astype(np.uint8)
        ham = np.asarray(self.sess.run(None, {self.girdi_adi: x})[0], dtype=np.float32)
        if ham.ndim == 3:
            ham = ham[0]
        if ham.ndim != 2 or ham.shape[1] < 56 or len(ham) == 0:
            return None
        kp_bas = ham.shape[1] - 51
        hedef = kutu - np.array([x0, y0, x0, y0], dtype=np.float32)
        en_iyi, en_iou = None, 0.0
        for satir in ham:
            if satir[4] < 0.2:
                continue
            b = np.array([(satir[0] - px) / olcek, (satir[1] - py) / olcek,
                          (satir[2] - px) / olcek, (satir[3] - py) / olcek], dtype=np.float32)
            iou = _iou(b, hedef)
            if iou > en_iou:
                en_iyi, en_iou = satir, iou
        if en_iyi is None or en_iou < 0.4:
            return None
        kp = en_iyi[kp_bas:].reshape(17, 3).copy()
        guven = kp[:, 2]
        if guven.min() < 0.0 or guven.max() > 1.0:
            guven = 1.0 / (1.0 + np.exp(-guven))
        xy = np.stack([(kp[:, 0] - px) / olcek + x0, (kp[:, 1] - py) / olcek + y0], axis=-1)
        return xy.astype(np.float32), guven.astype(np.float32), float(en_iyi[4]), float(en_iou)


def _video_yolu(yol: Path) -> str:
    """OpenCV, Windows'ta ASCII disi yollari acamaz; kisa (8.3) yol kullanilir."""
    s = str(yol)
    if sys.platform == "win32" and not s.isascii():
        import ctypes

        tampon = ctypes.create_unicode_buffer(1024)
        if ctypes.windll.kernel32.GetShortPathNameW(s, tampon, 1024):
            return tampon.value
    return s


def video_isle(cik: KirpikPozCikarici, video: Path, xml_yolu: Path, arac_xml: Path, cikti: Path, min_boy: float) -> Dict[str, int]:
    izler = yaya_kutulari_oku(xml_yolu, min_boy)
    istek: Dict[int, List[Tuple[str, np.ndarray, int]]] = {}
    for iz_id, harita in izler.items():
        for kare_no, (k, okl) in harita.items():
            istek.setdefault(kare_no, []).append((iz_id, k, okl))
    sonuc: Dict[str, Dict[str, list]] = {iz: {"kare": [], "xy": [], "guven": [], "skor": [], "kutu": [], "okl": []} for iz in izler}

    cap = cv2.VideoCapture(_video_yolu(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    son_istek = max(istek) if istek else -1
    kare_no, bulunan, kayip = 0, 0, 0
    while kare_no <= son_istek:
        ok, kare = cap.read()
        if not ok:
            break
        for iz_id, k, okl in istek.get(kare_no, []):
            r = cik.cikar(kare, k)
            if r is None:
                kayip += 1
                continue
            xy, g, s, _ = r
            d = sonuc[iz_id]
            d["kare"].append(kare_no); d["xy"].append(xy); d["guven"].append(g)
            d["skor"].append(s); d["kutu"].append(k); d["okl"].append(okl)
            bulunan += 1
        kare_no += 1
    cap.release()

    arac = arac_eylemleri_oku(arac_xml)
    kayit = {"fps": np.float32(fps), "boyut": np.array([W, H], dtype=np.int32),
             "arac_eylem": np.array([arac.get(i, -1) for i in range(kare_no)], dtype=np.int8)}
    iz_adlari = []
    for iz_id, d in sonuc.items():
        if len(d["kare"]) < 30:
            continue
        on = f"iz{len(iz_adlari)}_"
        iz_adlari.append(iz_id)
        kayit[on + "kare"] = np.asarray(d["kare"], dtype=np.int32)
        kayit[on + "xy"] = np.stack(d["xy"]).astype(np.float32)
        kayit[on + "guven"] = np.stack(d["guven"]).astype(np.float16)
        kayit[on + "skor"] = np.asarray(d["skor"], dtype=np.float16)
        kayit[on + "kutu"] = np.stack(d["kutu"]).astype(np.float32)
        kayit[on + "okl"] = np.asarray(d["okl"], dtype=np.int8)
    kayit["iz_adlari"] = np.array(iz_adlari)
    np.savez_compressed(cikti, **kayit)
    return {"iz": len(iz_adlari), "bulunan": bulunan, "kayip": kayip}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jaad-dir", type=Path, required=True)
    ap.add_argument("--klip-dir", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--cikti-dir", type=Path, required=True)
    ap.add_argument("--min-boy", type=float, default=80.0, help="Piksel cinsinden en kucuk yaya kutusu boyu")
    ap.add_argument("--max-video", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--tidl-dizin", type=Path, default=None, help="Kartta C7x: derlenmis YOLOX-pose artefakt klasoru")
    ap.add_argument("--parca", type=int, default=0, help="Paralel calisma icin parca no (0..parca_sayisi-1)")
    ap.add_argument("--parca-sayisi", type=int, default=1)
    args = ap.parse_args()

    args.cikti_dir.mkdir(parents=True, exist_ok=True)
    cik = KirpikPozCikarici(args.model, cpu=args.cpu, tidl_dizin=args.tidl_dizin)
    print(f"saglayici: {cik.saglayici}", flush=True)
    videolar = sorted(args.klip_dir.glob("video_*.mp4"))
    if args.max_video:
        videolar = videolar[: args.max_video]
    videolar = videolar[args.parca :: args.parca_sayisi]
    ozet = {}
    t0 = time.time()
    for i, v in enumerate(videolar, 1):
        hedef = args.cikti_dir / f"{v.stem}.npz"
        if hedef.is_file():
            continue
        ist = video_isle(cik, v, args.jaad_dir / "annotations" / f"{v.stem}.xml",
                         args.jaad_dir / "annotations_vehicle" / f"{v.stem}_vehicle.xml", hedef, args.min_boy)
        ozet[v.stem] = ist
        print(f"[{i}/{len(videolar)}] {v.stem} iz={ist['iz']} bulunan={ist['bulunan']} kayip={ist['kayip']} "
              f"({time.time() - t0:.0f} sn)", flush=True)
    (args.cikti_dir / f"ozet_{args.parca}.json").write_text(json.dumps(ozet, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
