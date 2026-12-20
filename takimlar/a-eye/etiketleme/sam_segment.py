"""SAM otomatik maske üretimi: her görüntü için segmentleri npz olarak kaydeder (etiketleme yardımcısı)."""
import glob, os, sys, numpy as np, torch
from PIL import Image
from transformers import pipeline
kaynak, hedef = sys.argv[1], sys.argv[2]
os.makedirs(hedef, exist_ok=True)
torch.set_num_threads(8)
gen = pipeline("mask-generation", model="facebook/sam-vit-base", device="cpu")
for f in sorted(glob.glob(kaynak + "/*.jpg")):
    ad = os.path.splitext(os.path.basename(f))[0]
    if os.path.exists(f"{hedef}/{ad}.npz"):
        continue
    im = Image.open(f).convert("RGB")
    out = gen(im, points_per_batch=64, pred_iou_thresh=0.8, stability_score_thresh=0.85)
    ms = np.stack([np.asarray(m, bool) for m in out["masks"]]) if out["masks"] else np.zeros((0,)+im.size[::-1], bool)
    np.savez_compressed(f"{hedef}/{ad}.npz", masks=ms, scores=np.asarray(out["scores"], np.float32))
    print(ad, ms.shape, flush=True)
