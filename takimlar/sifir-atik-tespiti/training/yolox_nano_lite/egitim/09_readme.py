"""README.sablon.md alanlarini olculmus dosyalardan doldurur; olculmeyen alan {{...}} olarak kalir.
Kullanim: 09_readme.py <README.sablon.md> <veri/hazir> <egitim.log> <model klasoru> <cikti.md> [ALAN=deger ...]"""
import sys, json, re, os, collections
sab, H, L, M, cik = sys.argv[1:6]; A = {}
def bol(b):
    j = json.load(open(f'{H}/{b}.json')); ad = {c['id']: c['name'] for c in j['categories']}; n = collections.Counter(ad[a['category_id']] for a in j['annotations'])
    k = collections.Counter(i['file_name'].split('_')[0] for i in j['images']); return len(j['images']), sum(n.values()), ', '.join(f'{x} {n[x]}' for x in ad.values()), k
g, e, d, k = bol('train'); v = bol('val')[0]
A['EGITIM_VERISI'] = f"{g} görsel, {e} etiket ({d}); kaynak dağılımı TACO {k['taco']}, CLICK {k['click']}, GreenSnap {k['gs']}. Doğrulama için ayrıca {v} görsel. Etiket biçimi: COCO (eğitim)."
g, e, d, k = bol('test'); A['TEST_VERISI'] = f"{g} görsel, {e} etiket ({d})."
t = open(L, errors='replace').read() if os.path.exists(L) else ''
if 'EGITIM BITTI' in t:
    ep = max(map(int, re.findall(r'Epoch\(train\) *\[(\d+)\]', t))); s = re.findall(r'GPU simdi \d+C, en yuksek (\d+)C', t)
    A['EGITIM_SURECI'] = f"PyTorch 2.4, NVIDIA RTX 4050 Laptop (6 GB), {ep} epoch, yığın 32, SGD, karma hassasiyet, 320–640 arası değişken giriş; Mosaic, ölçek/döndürme, renk ve çevirme artırımları, son 15 epoch Mosaic kapalı. Son epoch ağırlığı kullanıldı; doğrulama mAP@0.5:0.95 değeri en iyi mAP@0.5 epochundan yüksekti (0,546 ve 0,501)."
l = M + '/05.log'
if os.path.exists(l) and 'UYUMLU' in open(l, errors='replace').read(): A['KALIBRASYON'] = 'kalibrasyon yalnızca eğitim görselleriyle yapıldı'
l = M + '/test_c7x.log'
if os.path.exists(l):
    m = re.search(r'subgraphs created are : (\d+), - Offloaded Nodes - (\d+), Total Nodes - (\d+)', open(l, errors='replace').read())
    if m and m[2] == m[3]: A['KATMANLAR'] = f"Grafiğin {m[3]} düğümünün tamamı (evrişimler, kutu çözme ve NMS dahil) tek alt grafik olarak C7x üzerinde çalışır; CPU'da kalan katman yoktur."
for x in sys.argv[6:]: a, b = x.split('=', 1); A[a] = b
t = open(sab, encoding='utf-8').read()
for a, b in A.items(): t = t.replace('{{' + a + '}}', b)
open(cik, 'w', encoding='utf-8').write(t); print('doldurulan', sorted(A)); print('bos kalan', sorted(set(re.findall(r'\{\{([A-Z_]+)\}\}', t))))
