# dosya: coco_olcumu_hazirla.py — v3 (ek ölçüm; görüntüler repoda değil): COCO 2017 doğrulama kümesinden insan + araç test setini kurallı ve tekrarlanabilir biçimde seçer
#
# Seçim, model çalıştırılmadan önce sabitlenen şu kurallarla yapılır (sonuca bakarak görüntü çıkarılmaz):
#   - Yalnız CC BY 2.0 ve CC BY-SA 2.0 lisanslı görüntüler (yeniden yayımlanabilir); kaynak ve lisans kaynaklar.csv'ye yazılır.
#   - Sınıflar: insan = person; arac = car, bus, truck. Araç sayılıp sayılmayacağı belirsiz türleri (bisiklet, motosiklet, tren, tekne, uçak)
#     ya da "kalabalık" (iscrowd) etiketini içeren görüntüler alınmaz.
#   - Görüntüdeki HER insan ve aracın yüksekliği görüntünün en az %10'udur: uygulamanın hedefi yakındaki nesnelerdir.
#   - Üzerinde telif filigranı görünen görüntüler (gözle bakıldı) ve yüz bulanıklığının %35'inden fazlasını kaplayacağı aşırı yakın çekimler alınmaz.
#   - 18 yaşından küçüklere ait veri kullanılmaz: beş COCO açıklamasından birinde bile çocuk, bebek, genç kız/erkek ya da aile geçen (MINOR_WORDS)
#     ve gözle bakınca yaşı belirsiz ya da küçük görünen (MINORS) kişilerin bulunduğu görüntüler alınmaz. Bu kural ilk ölçümden sonra, yalnız
#     yarışmanın etik kuralı için eklendi; hangi görüntünün çıkacağına model sonucuna bakılmadan karar verildi. Fotoğraf olmayan çizimler de alınmaz.
#   - Araç içeren ve kurallara uyan görüntülerin HEPSİ, 10 boş sahne ve 100'e tamamlayacak kadar yalnız insan içeren görüntü. Son ikisi, görüntü
#     numarasının özetine (SHA-256, sabit tohum) göre sıralanıp baştan alınır: rastgele ama tekrarlanabilir.
#   - Yüzler bulanıklaştırılır: COCO'nun yüz noktalarından (göz, burun, kulak); nokta etiketi yoksa kişi kutusunun üst kısmından. Okunur plakalar da
#     (PLATES, gözle bulundu) bulanıklaştırılır. Kutular COCO'nun elle çizilmiş kutularıdır.
#
# Çalıştırma: python coco_olcumu_hazirla.py <instances_val2017.json> <person_keypoints_val2017.json> <captions_val2017.json> <indirme klasörü> <çıktı klasörü>
import csv
import hashlib
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# ==== AYARLAR ====
PERSON, VEHICLES, UNCLEAR = 1, {3, 6, 8}, {2, 4, 5, 7, 9}      # COCO sınıf numaraları
LICENSES, MIN_HEIGHT, SEED = {4: "CC BY 2.0", 5: "CC BY-SA 2.0"}, 0.10, 2026
TOTAL, EMPTY, MAX_BLUR = 100, 10, 0.35
WATERMARKED = {97924, 441442, 177065, 562059, 54164, 191288, 554595}
MINOR_WORDS = re.compile(r"\b(child|children|boys?|girls?|bab(y|ies)|kids?|toddlers?|infants?|teen\w*|youths?|son|daughter|famil(y|ies))\b", re.I)
MINORS = {486438, 132796, 161879, 576566, 371529}
FACES = {23899: [(140, 125, 65, 100)], 263969: [(410, 130, 55, 80)]}      # nokta etiketi olmayan yüzler (gözle bulundu): merkez x, y, yarı en, boy
PLATES = {      # COCO numarası: [(x1, y1, x2, y2), ...] piksel
    78823: [(178, 365, 274, 420)],
    147745: [(116, 329, 207, 361), (526, 232, 572, 257)],
    293071: [(58, 190, 77, 205), (238, 193, 261, 211)],
    343218: [(189, 170, 213, 185), (61, 159, 87, 171), (441, 176, 467, 192)],
    452321: [(444, 388, 500, 417)],
    531036: [(210, 413, 264, 440), (0, 378, 32, 400)],
}


def face_regions(people):
    """Görünen yüzlerin elipsleri: [(merkez x, merkez y, yarı en, yarı boy)]. COCO noktaları: 0 burun, 1-2 göz, 3-4 kulak, 5-6 omuz."""
    regions = []
    for person in people:
        points = np.array(person["keypoints"], np.float32).reshape(-1, 3)
        x, y, w, h = person["bbox"]
        face = points[:5][points[:5, 2] > 0][:, :2]
        if len(face):
            span = np.ptp(face, axis=0).max() if len(face) > 1 else 0.0
            width = float(abs(points[5, 0] - points[6, 0])) if (points[5:7, 2] > 0).all() else 0.0
            radius = max(6.0, 1.1 * span, 0.35 * width, 0.05 * h)
            regions.append((*face.mean(0), radius, 1.3 * radius))
        elif not (points[:, 2] > 0).any() and h > 1.3 * w:      # nokta etiketi yok: ayakta duran kişinin baş bölgesi
            regions.append((x + w / 2, y + 0.09 * h, max(6.0, 0.30 * w), max(7.0, 0.10 * h)))
    return regions


def blur_mask(image, regions):
    mask = np.zeros((image["height"], image["width"]), np.uint8)
    for x, y, half_width, half_height in regions:
        cv2.ellipse(mask, (int(x), int(y)), (int(half_width), int(half_height)), 0, 0, 360, 255, -1)
    return mask


def choose(data, people, captions):
    """{tür: [görüntü]} ve görüntü başına etiketler"""
    labels, groups = {}, {"arac": [], "insan": [], "bos": []}
    for item in data["annotations"]:
        labels.setdefault(item["image_id"], []).append(item)
    for image in sorted(data["images"], key=lambda entry: entry["id"]):
        found = labels.get(image["id"], [])
        kinds = {item["category_id"] for item in found}
        if image["license"] not in LICENSES or image["id"] in WATERMARKED or kinds & UNCLEAR or any(item["iscrowd"] and item["category_id"] in VEHICLES | {PERSON} for item in found):
            continue
        if image["id"] in MINORS or any(MINOR_WORDS.search(caption) for caption in captions[image["id"]]):
            continue
        wanted = [item for item in found if item["category_id"] in VEHICLES | {PERSON}]
        if any(item["bbox"][3] < MIN_HEIGHT * image["height"] for item in wanted):
            continue
        if (blur_mask(image, face_regions(people.get(image["id"], []))) > 0).mean() > MAX_BLUR:
            continue
        groups["bos" if not wanted else "arac" if kinds & VEHICLES else "insan"].append(image)
    available = {key: len(value) for key, value in groups.items()}
    order = lambda image: hashlib.sha256(f"{SEED}-{image['id']}".encode()).hexdigest()
    groups["bos"] = sorted(groups["bos"], key=order)[:EMPTY]
    groups["insan"] = sorted(groups["insan"], key=order)[:TOTAL - EMPTY - len(groups["arac"])]
    return groups, labels, available


def hide(picture, image, regions):
    """Yüz elipslerini ve plaka dikdörtgenlerini bulanıklaştırır; her bölge kendi boyuyla orantılı."""
    for region in regions:
        mask = blur_mask(image, [region])
        size = max(9, int(region[2])) * 2 + 1
        picture[mask > 0] = cv2.GaussianBlur(picture, (size, size), 0)[mask > 0]
    for x1, y1, x2, y2 in PLATES.get(image["id"], []):
        size = max(9, (x2 - x1) // 2) * 2 + 1
        picture[y1:y2, x1:x2] = cv2.GaussianBlur(picture, (size, size), 0)[y1:y2, x1:x2]


def main():
    instances, keypoints, sentences, cache, target = (Path(value) for value in sys.argv[1:6])
    data = json.loads(instances.read_text(encoding="utf-8"))
    people = {}
    for item in json.loads(keypoints.read_text(encoding="utf-8"))["annotations"]:
        people.setdefault(item["image_id"], []).append(item)
    captions = {}
    for item in json.loads(sentences.read_text(encoding="utf-8"))["annotations"]:
        captions.setdefault(item["image_id"], []).append(item["caption"])
    chosen, labels, available = choose(data, people, captions)
    print("kurala uyan görüntü sayısı:", available, "| seçilen:", {key: len(value) for key, value in chosen.items()})
    images = [image for group in chosen.values() for image in group]

    def fetch(image):
        path = cache / image["file_name"]
        if not path.exists():
            request = urllib.request.Request(image["coco_url"], headers={"User-Agent": "coco-olcumu-hazirla"})
            for attempt in range(5):                          # sunucu arada bir bağlantıyı kesiyor
                try:
                    path.write_bytes(urllib.request.urlopen(request, timeout=60).read())
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(2 + attempt)
        return path

    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(fetch, images))
    (target / "goruntuler").mkdir(parents=True), (target / "etiketler").mkdir()
    (target / "siniflar.txt").write_text("insan\narac\n", encoding="utf-8", newline="\n")
    totals, faces, rows = [0, 0], 0, []
    for image, path in sorted(zip(images, paths), key=lambda pair: pair[0]["id"]):
        name, (width, height) = f"coco_{image['id']:012d}", (image["width"], image["height"])
        picture, lines = cv2.imread(str(path)), []
        assert picture.shape[:2] == (height, width)
        regions = face_regions(people.get(image["id"], [])) + FACES.get(image["id"], [])
        hide(picture, image, regions)
        faces += len(regions)
        for item in labels.get(image["id"], []):
            if item["category_id"] not in VEHICLES | {PERSON}:
                continue
            label, (x, y, w, h) = int(item["category_id"] != PERSON), item["bbox"]
            totals[label] += 1
            lines.append(f"{label} {(x + w / 2) / width:.6f} {(y + h / 2) / height:.6f} {w / width:.6f} {h / height:.6f}")
        cv2.imwrite(str(target / "goruntuler" / (name + ".jpg")), picture, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (target / "etiketler" / (name + ".txt")).write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")
        rows.append((name + ".jpg", image["id"], image["flickr_url"], LICENSES[image["license"]]))
    with open(target / "kaynaklar.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("dosya", "coco_no", "kaynak_adresi", "lisans"))
        writer.writerows(rows)
    print(f"{len(rows)} görüntü, {totals[0]} insan, {totals[1]} araç kutusu, bulanıklaştırılan yüz {faces}")


if __name__ == "__main__":
    main()
