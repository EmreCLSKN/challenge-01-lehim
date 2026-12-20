"""Ham verileri indirir: TACO (640px), CLICK (arsivden tek tek, kucultulerek), GreenSnap (secili gorseller).
Kullanim: 01_indir.py <taco_annotations.json> <greensnap_git_klonu(LFS'siz)> <cikti>   (yeniden calistirilabilir)"""
import sys, os, io, json, glob, time, zipfile, subprocess, urllib.request as u, urllib.parse as up
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps
ANN, GS, OUT = sys.argv[1:4]; EN = 1024
def kaydet(b, yol, dondur=True):
    im = Image.open(io.BytesIO(b)); im = ImageOps.exif_transpose(im) if dondur else im; w, h = im.size
    im = im.convert('RGB'); im.thumbnail((EN, EN)); os.makedirs(os.path.dirname(yol), exist_ok=True)
    im.save(yol + '.tmp', 'JPEG', quality=92); os.replace(yol + '.tmp', yol); return w, h
def dene(f, n=4):
    for i in range(n):
        try: return f()
        except Exception as e:
            h = e; time.sleep(2 * (i + 1))
    raise h
def curl(url):
    r = subprocess.run(['curl', '-fsSL', '--connect-timeout', '20', '-m', '300', url], capture_output=True)
    if r.returncode or len(r.stdout) < 500: raise RuntimeError(f'curl {r.returncode} {url}')
    return r.stdout
def topla(ad, isler, f, n):
    t = time.time(); hata = []
    def g(x):
        try: f(x)
        except Exception as e: hata.append((str(x)[:80], str(e)[:120]))
    with ThreadPoolExecutor(n) as ex: list(ex.map(g, isler))
    print(ad, 'toplam', len(isler), 'hata', len(hata), hata[:4], f'{time.time()-t:.0f}s', flush=True)
def taco(kucuk=True):
    d = json.load(open(ANN))
    def f(i):
        y = f"{OUT}/taco/{i['id']:05d}.jpg"
        if not os.path.exists(y): kaydet(dene(lambda: curl(i.get('flickr_640_url') or i['flickr_url'])), y)
    topla('TACO ' + ('640' if kucuk else 'orijinal'), [i for i in d['images'] if bool(i.get('flickr_640_url')) == kucuk], f, 3)
URL = 'https://huggingface.co/datasets/manjt/click_trash_dataset/resolve/main/data.zip'
class R(io.RawIOBase):
    def __init__(s):
        s.url = URL; r = s.al(0, 0); s.n = int(r.headers['Content-Range'].split('/')[1]); s.p = 0
    def al(s, a, b): return u.urlopen(u.Request(URL, headers={'Range': f'bytes={a}-{b}', 'User-Agent': 'dataset-preview'}), timeout=90)
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = [0, s.p, s.n][w] + o; return s.p
    def readinto(s, b):
        if s.p >= s.n or not len(b): return 0
        e = min(s.p + len(b), s.n) - 1; d = dene(lambda: s.al(s.p, e).read()); b[:len(d)] = d; s.p += len(d); return len(d)
def click():
    import threading; L = threading.local(); z = zipfile.ZipFile(io.BufferedReader(R(), 1 << 20)); info = z.infolist()
    for i in info:
        if i.filename.startswith('multi class/') and not i.is_dir():
            y = f'{OUT}/click/{i.filename}'; os.makedirs(os.path.dirname(y), exist_ok=True); open(y, 'wb').write(z.read(i))
    # oncelik: az bulunan siniflari (teneke, karton, kagit, pet) iceren kucuk dosyalar once; yavas hatta CLICK_SAAT sonunda birakilir
    AGIR = {'Metal Can': 8, 'Cardboard': 6, 'Match Box': 6, 'Paper Pack': 3, 'Crumbled Paper': 3, 'Plastic Bottle': 3, 'Plastic Bag': 1, 'Plastic Packet': 1}; deger = {}
    for q in glob.glob(f'{OUT}/click/multi class/annotations/instances_*.json'):
        d = json.load(open(q)); ad = {c['id']: c['name'] for c in d['categories']}; b = os.path.basename(q)[10:-5]; im = {x['id']: x['file_name'] for x in d['images']}; t = {}
        for x in d['annotations']: t.setdefault(x['image_id'], set()).add(ad[x['category_id']])
        for k, v in t.items(): deger[f'images/{b}/{im[k]}'] = sum(AGIR.get(c, 0) for c in v)
    info.sort(key=lambda i: -deger.get(i.filename, 0) / max(1, i.compress_size)); son = time.time() + 3600 * float(os.environ.get('CLICK_SAAT', 3)); atla = []
    def f(i):
        y = f'{OUT}/click/{i.filename}'
        if os.path.exists(y): return
        if time.time() > son: atla.append(1); return
        if not hasattr(L, 'z'): L.z = zipfile.ZipFile(io.BufferedReader(R(), 1 << 21))
        kaydet(L.z.read(i), y)
    topla('CLICK', [i for i in info if i.filename.endswith('.jpg')], f, 2)
    if atla: print('CLICK sure siniri: atlanan', len(atla), flush=True)
def greensnap():
    sec = []
    for l in glob.glob(f'{GS}/*/labels/**/*.txt', recursive=True):
        ad = os.path.basename(l); k = {int(x.split()[0]) for x in open(l) if x.strip()}
        # sinif: 2 karton 3 kagit 4 pecete 5 plastik 6 teneke. Plastik yalnizca dw_PET'te 'pet sise' demektir.
        if ad.startswith(('taco', 'synth', 'zoom', 'lvis')): continue
        if (ad.startswith('dw_PET') and k == {5}) or (k & {2, 3, 6} and not k & {4, 5}):
            g = glob.glob(glob.escape(l.replace('/labels/', '/images/', 1)[:-4]) + '.*')
            if g: sec.append((g[0], l))
    def f(x):
        g, l = x; b = os.path.splitext(os.path.basename(g))[0]; y = f'{OUT}/greensnap/images/{b}.jpg'
        if not os.path.exists(y):
            kaydet(dene(lambda: curl('https://huggingface.co/datasets/AhmedKhaled391/GreenSnap-7class-waste/resolve/main/' + up.quote(os.path.relpath(g, GS))), 6), y)
        os.makedirs(f'{OUT}/greensnap/labels', exist_ok=True); open(f'{OUT}/greensnap/labels/{b}.txt', 'w').write(open(l).read())
    topla('GREENSNAP', sec, f, 3)
for k in (taco, greensnap, click, lambda: taco(False)):   # onem sirasi: bant genisligi bosa gitmesin
    try: k()
    except Exception as e: print('HATA', repr(e), flush=True)
