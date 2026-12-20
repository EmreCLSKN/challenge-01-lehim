"""yolo_to_coco.py çıktısını edgeai-yolox'un beklediği düzene getirir:
data_dir/annotations/instances_{train,val}.json ve data_dir/{train2017,val2017} -> images.
Eğitim/doğrulama ayrımı /content/veri/images/val klasöründen okunur."""
import argparse
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="/content/dataset/sifir_atik")
    p.add_argument("--veri", default="/content/veri")
    a = p.parse_args()
    kok = Path(a.dataset)
    coco = json.loads((kok / "annotations" / "instances.json").read_text())
    val_adlari = {f.name for f in (Path(a.veri) / "images" / "val").glob("*.jpg")}
    for ad, secim in (("train", lambda n: n not in val_adlari), ("val", lambda n: n in val_adlari)):
        resimler = [r for r in coco["images"] if secim(r["file_name"])]
        idler = {r["id"] for r in resimler}
        cikti = {**coco, "images": resimler, "annotations": [k for k in coco["annotations"] if k["image_id"] in idler]}
        (kok / "annotations" / f"instances_{ad}.json").write_text(json.dumps(cikti))
        print(ad, len(resimler), "görüntü", len(cikti["annotations"]), "kutu")
    for ad in ("train2017", "val2017"):
        hedef = kok / ad
        if not hedef.exists():
            os.symlink(kok / "images", hedef)


if __name__ == "__main__":
    main()
