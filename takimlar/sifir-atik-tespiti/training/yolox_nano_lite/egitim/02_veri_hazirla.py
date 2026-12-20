"""Ham verileri 5 sinifa esler, tekrarlari ayiklar, sizintisiz boler, COCO json ve yarisma test-seti uretir.
Kullanim: 02_veri_hazirla.py <taco_annotations.json> <greensnap_klonu> <ham> <cikti>"""
import sys, os, json, glob, re, hashlib, shutil, collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
ANN, GS, HAM, OUT = sys.argv[1:5]
S = ['teneke', 'pet_sise', 'kagit', 'karton_kutu', 'ambalaj']
TACO = {'Drink can': 0, 'Food Can': 0, 'Clear plastic bottle': 1, 'Other plastic bottle': 1, 'Normal paper': 2, 'Magazine paper': 2, 'Wrapping paper': 2, 'Tissues': 2, 'Paper bag': 2,
  'Corrugated carton': 3, 'Other carton': 3, 'Egg carton': 3, 'Drink carton': 3, 'Toilet tube': 3, 'Meal carton': 3, 'Pizza box': 3,
  'Other plastic wrapper': 4, 'Crisp packet': 4, 'Plastic film': 4, 'Single-use carrier bag': 4, 'Polypropylene bag': 4, 'Six pack rings': 4, 'Aluminium blister pack': 4, 'Carded blister pack': 4}
CLICK = {'Metal Can': 0, 'Plastic Bottle': 1, 'Crumbled Paper': 2, 'Paper Pack': 3, 'Cardboard': 3, 'Match Box': 3, 'Plastic Packet': 4, 'Plastic Bag': 4}
def dhash(f):
    a = np.asarray(Image.open(f).convert('L').resize((9, 8), Image.BILINEAR), int); return int(''.join('1' if b else '0' for b in (a[:, 1:] > a[:, :-1]).ravel()), 2)
def bol(anahtar):   # ardisik kareler ayni bolmede kalsin diye 10'luk bloklar halinde
    h = int(hashlib.md5(anahtar.encode()).hexdigest(), 16) % 100; return 'test' if h < 12 else 'val' if h < 20 else 'train'
K = []; say = collections.Counter()
d = json.load(open(ANN)); ad = {c['id']: c['name'] for c in d['categories']}; eksik = set(TACO) - set(ad.values()); assert not eksik, eksik
an = collections.defaultdict(list)
for a in d['annotations']: an[a['image_id']].append(a)
for i in d['images']:
    f = f"{HAM}/taco/{i['id']:05d}.jpg"
    if not os.path.exists(f): say['taco_inmedi'] += 1; continue
    w, h = Image.open(f).size; W, H = i['width'], i['height']
    if abs(w / h - W / H) / (W / H) > 0.03: say['taco_yon_uyusmuyor_atildi'] += 1; continue
    b = [(TACO[ad[a['category_id']]], a['bbox'][0] / W, a['bbox'][1] / H, a['bbox'][2] / W, a['bbox'][3] / H) for a in an[i['id']] if ad[a['category_id']] in TACO]
    K.append((f"taco_{i['id']:05d}", f, b, bol(f"taco{i['id'] // 10}")))
C = open(f'{HAM}/click/multi class/classes.txt').read().split('\n') if os.path.exists(f'{HAM}/click/multi class/classes.txt') else []; C = [re.sub(r'^\d+[:\s]+', '', c).strip() for c in C if c.strip()]
for l in sorted(glob.glob(f'{HAM}/click/multi class/labels/*/*.txt')):
    f = l.replace('/multi class/labels/', '/images/')[:-4] + '.jpg'
    if not os.path.exists(f): say['click_inmedi'] += 1; continue
    n = int(re.search(r'\((\d+)\)', l)[1]); b = []
    for x in open(l):
        v = x.split()
        if v and C[int(v[0])] in CLICK: cx, cy, w, h = map(float, v[1:5]); b.append((CLICK[C[int(v[0])]], cx - w / 2, cy - h / 2, w, h))
    K.append((f'click_{n:05d}', f, b, bol(f'click{n // 10}')))
gst = {os.path.basename(x)[:-4] for x in glob.glob(f'{GS}/test/labels/**/*.txt', recursive=True)}
gsv = {os.path.basename(x)[:-4] for x in glob.glob(f'{GS}/valid/labels/**/*.txt', recursive=True)}      # GreenSnap'in kendi valid bolmesi: egitimle benzer fotograf paylasmaz
for l in sorted(glob.glob(f'{HAM}/greensnap/labels/*.txt')):
    o = os.path.basename(l)[:-4]
    if o.startswith('lvis'): continue        # eksik/yanlis etiketli
    f = f'{HAM}/greensnap/images/{o}.jpg'; b = []
    for x in open(l):
        v = x.split()
        if not v: continue
        c = {2: 3, 3: 2, 6: 0}.get(int(v[0])); c = 1 if o.startswith('dw_PET') and int(v[0]) == 5 else c
        if c is not None: cx, cy, w, h = map(float, v[1:5]); b.append((c, cx - w / 2, cy - h / 2, w, h))
    if b: K.append(('gs_' + hashlib.md5(o.encode()).hexdigest()[:10], f, b, 'test_ic' if o in gst else 'val' if o in gsv else 'train'))
with ProcessPoolExecutor(8) as ex: hs = list(ex.map(dhash, [k[1] for k in K], chunksize=64))
# Tekrar ayiklama: test > val > test_ic > train onceligiyle; Hamming uzakligi <=3 olan egitim gorseli atilir
sira = sorted(range(len(K)), key=lambda i: ['test', 'val', 'test_ic', 'train'].index(K[i][3])); tut = []; th = np.zeros(0, np.uint64)
for i in sira:
    if len(th):
        x = np.bitwise_xor(th, np.uint64(hs[i])); u = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
        if (u <= 3).any(): say['tekrar_atildi_' + K[i][0].split('_')[0]] += 1; continue
    th = np.append(th, np.uint64(hs[i])); tut.append(K[i])
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT + '/gorsel')
J = {b: dict(images=[], annotations=[], categories=[dict(id=i, name=n) for i, n in enumerate(S)]) for b in ('train', 'val', 'test', 'test_ic')}; nes = collections.defaultdict(collections.Counter)
for n, (isim, f, b, bl) in enumerate(tut):
    os.link(f, f'{OUT}/gorsel/{isim}.jpg'); w, h = Image.open(f).size; j = J[bl]; j['images'].append(dict(id=n, file_name=isim + '.jpg', width=w, height=h)); sat = []
    for c, x, y, bw, bh in b:
        x2, y2 = min(1, x + bw), min(1, y + bh); x, y = max(0, x), max(0, y); bw, bh = x2 - x, y2 - y
        if bw * w < 3 or bh * h < 3: say['cok_kucuk_kutu'] += 1; continue
        j['annotations'].append(dict(id=sum(len(q['annotations']) for q in J.values()) + 1, image_id=n, category_id=c, bbox=[x * w, y * h, bw * w, bh * h], area=bw * w * bh * h, iscrowd=0)); nes[bl][S[c]] += 1
        sat.append(f'{c} {x + bw / 2:.6f} {y + bh / 2:.6f} {bw:.6f} {bh:.6f}')
    if bl == 'test':
        T = OUT + '/test-seti'; os.makedirs(T + '/goruntuler', exist_ok=True); os.makedirs(T + '/etiketler', exist_ok=True)
        os.link(f, f'{T}/goruntuler/{isim}.jpg'); open(f'{T}/etiketler/{isim}.txt', 'w').write('\n'.join(sat) + ('\n' if sat else ''))
for b, j in J.items(): json.dump(j, open(f'{OUT}/{b}.json', 'w')); print(b, 'gorsel', len(j['images']), dict(nes[b]))
if os.path.isdir(OUT + '/test-seti'): open(OUT + '/test-seti/siniflar.txt', 'w').write('\n'.join(S) + '\n')
print(dict(say))
