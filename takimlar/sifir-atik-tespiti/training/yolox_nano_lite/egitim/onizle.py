"""Etiketli ornek sayfasi: onizle.py <veri> <bolme> <on ek> <cikti.jpg> [tohum]"""
import sys, json, random, collections; from PIL import Image, ImageDraw
V, B, O, C = sys.argv[1:5]; j = json.load(open(f'{V}/{B}.json')); a = collections.defaultdict(list); [a[x['image_id']].append(x) for x in j['annotations']]
im = [i for i in j['images'] if i['file_name'].startswith(O) and a[i['id']]]; random.Random(int(sys.argv[5]) if len(sys.argv) > 5 else 0).shuffle(im); W = Image.new('RGB', (1500, 1000)); N = [c['name'] for c in j['categories']]
for k, i in enumerate(im[:24]):
    g = Image.open(f"{V}/gorsel/{i['file_name']}").convert('RGB'); r = min(250 / i['width'], 250 / i['height']); g = g.resize((int(i['width'] * r), int(i['height'] * r))); d = ImageDraw.Draw(g)
    for x in a[i['id']]: q = [v * r for v in x['bbox']]; d.rectangle([q[0], q[1], q[0] + q[2], q[1] + q[3]], outline='red', width=2); d.text((q[0] + 2, q[1] + 1), N[x['category_id']], fill='yellow', stroke_width=1, stroke_fill='black')
    W.paste(g, (k % 6 * 250, k // 6 * 250))
W.save(C)
