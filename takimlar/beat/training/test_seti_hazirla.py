# dosya: test_seti_hazirla.py — v3 (takımın kendi videosu): test-seti/'ni takımın çektiği videodan hazırlar
#
#   1. Videodan eşit aralıklı 100 kare alınır. Kareler modele ya da sonuca bakılarak seçilmez.
#   2. Kişi kutularını SAM3'ten bağımsız iki model ÖNERİR: YOLO11l (Ultralytics) kişiyi bulur, SAM2.1 sınırını çizer. SAM3 kullanılmaz; yoksa
#      ölçülen model kendi etiketini hazırlamış olurdu.
#   3. 100 karenin hepsine gözle bakıldı; yanlış kutular FIX'teki elle okunan değerlerle değiştirildi, modellerin atladığı kişiler ADD ile eklendi
#      (kadraj kenarında yalnız ayağı ya da saçı ve eli görünen kişi dahil).
#   4. Yüzler bulanıklaştırılır. Bulanık olmayan video paylaşılmıyor.
#
# Çalıştırma (bilgisayarda, GPU): python test_seti_hazirla.py <video.mp4> <yolo11l.pt> <çıktı klasörü>
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import Sam2Model, Sam2Processor
from ultralytics import YOLO

# ==== AYARLAR ====
COUNT, SAM2 = 100, "facebook/sam2.1-hiera-large"
TOP, BOTTOM, ZOOM = 340, 800, 2.5          # kişilerin bulunduğu yatay şerit (piksel); modellere büyütülerek verilir
# Elle düzeltmeler: {kare: {soldan kaçıncı öneri: (x1, y1, x2, y2)}} piksel
FIX = {21: {0: (18, 457.6, 93.2, 692)}, 25: {2: (267, 425, 387, 699)}, 32: {2: (394, 416, 464, 634)}, 52: {2: (327, 408, 427, 705)},
       53: {2: (313.5, 407, 419.5, 706)}, 54: {2: (295, 402, 417.5, 716)}, 55: {1: (257, 397.5, 404, 721.5)}, 56: {1: (263.6, 396.4, 369, 721.5)},
       57: {1: (261, 396.5, 368, 722)}, 58: {1: (271, 406, 376.5, 722)}, 59: {1: (292.6, 406, 377, 708)}, 60: {1: (295, 419, 378, 707)},
       75: {0: (0, 433.6, 54, 705)}, 77: {0: (0, 434, 76.5, 698)}, 84: {0: (0, 444, 62.4, 700)}, 91: {2: (232.8, 460.4, 339.6, 701.6)}}
ADD = {72: (0, 655, 43, 692.5), 73: (0, 423, 11.5, 546)}
# Baş bölgesi kutudan doğru çıkmayan kişiler: (merkez x, merkez y, yarı en, yarı boy); None: baş görünmüyor
HEAD = {(32, 2): (462, 428, 14, 18), (33, 2): (455, 420, 22, 28), (53, 0): (22, 460, 22, 24), (54, 0): None, (72, 2): None, (73, 2): (4, 434, 10, 14),
        (74, 0): (19, 437, 21, 25)}


def read_frames(path):
    video, frames = cv2.VideoCapture(path), []
    while True:
        good, frame = video.read()
        if not good:
            return [frames[index] for index in np.linspace(0, len(frames) - 1, COUNT).round().astype(int)]
        frames.append(frame)


@torch.no_grad()
def propose(image, finder, processor, model):
    """Soldan sağa [(kutu, başın x'i)]"""
    part = cv2.resize(image[TOP:BOTTOM], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
    boxes = finder.predict(part, imgsz=1280, conf=0.2, iou=0.6, classes=[0], verbose=False)[0].boxes.xyxy.cpu().numpy()
    inputs = processor(images=cv2.cvtColor(part, cv2.COLOR_BGR2RGB), input_boxes=[boxes.tolist()], return_tensors="pt").to("cuda")
    output = model(**inputs, multimask_output=False)
    people = []
    for mask in processor.post_process_masks(output.pred_masks.cpu(), inputs["original_sizes"])[0][:, 0].numpy() > 0:
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        pieces = stats[1:][stats[1:, 4] > 0.03 * stats[1:, 4].max()]                    # küçük kopuk lekeler sayılmaz
        x1, y1 = pieces[:, 0].min(), pieces[:, 1].min()
        x2, y2 = (pieces[:, 0] + pieces[:, 2]).max(), (pieces[:, 1] + pieces[:, 3]).max()
        head = np.nonzero(mask[y1:y1 + max(4, int(0.13 * (y2 - y1)))])[1].mean()
        people.append(([round(x1 / ZOOM, 1), round(y1 / ZOOM + TOP, 1), round(x2 / ZOOM, 1), round(y2 / ZOOM + TOP, 1)], round(float(head) / ZOOM, 1)))
    return sorted(people, key=lambda person: person[0][0])


def main():
    video, weights, target = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    finder, processor, model = YOLO(weights), Sam2Processor.from_pretrained(SAM2), Sam2Model.from_pretrained(SAM2).cuda().eval()
    (target / "goruntuler").mkdir(parents=True), (target / "etiketler").mkdir()
    (target / "siniflar.txt").write_text("insan\narac\n", encoding="utf-8", newline="\n")
    total = 0
    for number, image in enumerate(read_frames(video), 1):
        (height, width), name = image.shape[:2], f"kare_{number:03d}"
        people = propose(image, finder, processor, model)
        for index, box in FIX.get(number, {}).items():
            people[index] = (list(box), people[index][1])
        if number in ADD:
            people.append((list(ADD[number]), 0))
        lines = []
        for index, (box, head) in enumerate(people):
            tall = box[3] - box[1]
            spot = HEAD.get((number, index), (head, box[1] + 0.075 * tall, 0.075 * tall, 0.09 * tall))
            if spot:
                mask, size = np.zeros((height, width), np.uint8), int(spot[2]) * 2 + 1
                cv2.ellipse(mask, (int(spot[0]), int(spot[1])), (int(spot[2]), int(spot[3])), 0, 0, 360, 255, -1)
                image[mask > 0] = cv2.GaussianBlur(image, (size, size), 0)[mask > 0]
            x1, y1, x2, y2 = np.clip(box, 0, (width, height, width, height))
            lines.append(f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}\n")
        cv2.imwrite(str(target / "goruntuler" / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (target / "etiketler" / f"{name}.txt").write_text("".join(lines), encoding="utf-8", newline="\n")
        total += len(lines)
    print(f"{COUNT} kare, {total} insan kutusu")


if __name__ == "__main__":
    main()
