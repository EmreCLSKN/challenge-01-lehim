"""test-seti uzerinde mAP@0.5 olcer, sonuc.json yazar.  degerlendir.py --test-seti T --model M --sonuc S [--cihaz c7x|cpu]"""
import argparse, gc, glob, json, os, time
from tespit import Tespit, oku, CEKIRDEK
import numpy as np
def iou(a, B):
    w = np.clip(np.minimum(a[2], B[:, 2]) - np.maximum(a[0], B[:, 0]), 0, None); h = np.clip(np.minimum(a[3], B[:, 3]) - np.maximum(a[1], B[:, 1]), 0, None); i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - i + 1e-9)
def ap(G, D, th):
    """COCO 101 nokta AP. G: {goruntu: kutular}, D: [(goruntu, skor, kutu)]"""
    n = sum(map(len, G.values()))
    if not n: return None, None
    D = sorted(D, key=lambda d: -d[1]); al = {k: np.zeros(len(v), bool) for k, v in G.items()}; tp = np.zeros(len(D))
    for q, (k, _, b) in enumerate(D):
        if k in G and len(G[k]):
            v = np.where(al[k], -1, iou(b, G[k])); j = v.argmax()
            if v[j] >= th: al[k][j] = True; tp[q] = 1
    if not len(D): return 0., (0, 0, n)
    c = tp.cumsum(); r = c / n; p = np.maximum.accumulate((c / np.arange(1, len(c) + 1))[::-1])[::-1]; ix = np.searchsorted(r, np.linspace(0, 1, 101)); s = np.array([d[1] for d in D]) >= .3
    return float(np.mean([p[i] if i < len(p) else 0 for i in ix])), (int(tp[s].sum()), int(s.sum() - tp[s].sum()), int(n - tp[s].sum()))
def main():
    a = argparse.ArgumentParser(); a.add_argument('--test-seti', required=True); a.add_argument('--model', required=True); a.add_argument('--sonuc', required=True); a.add_argument('--cihaz', default='c7x', choices=['c7x', 'cpu']); a.add_argument('--adet', type=int); a = a.parse_args()
    t = Tespit(a.model, a.cihaz); fs = sorted(sum((glob.glob(f'{a.test_seti}/goruntuler/*.{e}') for e in ('jpg', 'png')), []))[:a.adet]; assert fs, 'goruntu yok'
    ns = len(t.siniflar); G = [dict() for _ in range(ns)]; D = [[] for _ in range(ns)]; sc, st = [], []; t.cikarim(t.hazirla(oku(fs[0]))[0])      # isinma
    for f in fs:
        g = oku(f); h, w = g.shape[:2]; t0 = time.perf_counter(); x, r = t.hazirla(g); t1 = time.perf_counter(); c = t.cikarim(x); t2 = time.perf_counter(); d = t.coz(c, r, (h, w), .05); t3 = time.perf_counter(); sc.append(t2 - t1); st.append(t3 - t0)
        for k in d: D[int(k[5])].append((f, k[4], k[:4]))
        e = os.path.join(a.test_seti, 'etiketler', os.path.splitext(os.path.basename(f))[0] + '.txt'); y = [list(map(float, l.split())) for l in open(e)] if os.path.exists(e) else []
        for q in range(ns): G[q][f] = np.array([[(v[1] - v[3] / 2) * w, (v[2] - v[4] / 2) * h, (v[1] + v[3] / 2) * w, (v[2] + v[4] / 2) * h] for v in y if int(v[0]) == q]).reshape(-1, 4)
    s50, hep, ek, T = [], [], {}, np.zeros(3)
    for q in range(ns):
        v = [ap(G[q], D[q], th) for th in np.arange(.5, .96, .05)]
        if v[0][0] is None: continue
        s50.append(v[0][0]); hep.append(np.mean([z[0] for z in v])); ek['AP50_' + t.siniflar[q]] = round(v[0][0], 4); T += v[0][1]
    ek.update({'mAP@0.5:0.95': round(float(np.mean(hep)), 4), 'precision@0.3': round(T[0] / max(1, T[0] + T[1]), 4), 'recall@0.3': round(T[0] / max(1, T[0] + T[2]), 4), 'cikarim_ort_ms': round(1e3 * float(np.mean(sc)), 2)})
    R = {'metrik_adi': 'mAP@0.5', 'metrik_degeri': round(float(np.mean(s50)), 4), 'fps': round(1 / float(np.mean(st)), 2), 'gecikme_ort_ms': round(1e3 * float(np.mean(st)), 2), 'gecikme_p95_ms': round(1e3 * float(np.percentile(st, 95)), 2), 'ornek_sayisi': len(fs), 'ek_metrikler': ek}
    json.dump(R, open(a.sonuc, 'w'), ensure_ascii=False, indent=2); print(json.dumps(R, ensure_ascii=False, indent=2)); print('cihaz:', a.cihaz, '| saglayici:', t.o.get_providers(), '| CPU cekirdekleri:', sorted(os.sched_getaffinity(0)))
    t.o = None; gc.collect()
if __name__ == '__main__': main()
