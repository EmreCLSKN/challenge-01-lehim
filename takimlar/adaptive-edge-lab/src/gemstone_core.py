"""Finite decoded boxes only; same-class, stable greedy duplicate filtering."""
from itertools import combinations
from math import isfinite

def box_iou(a,b):
    iw=max(0.,min(a[2],b[2])-max(a[0],b[0]))
    ih=max(0.,min(a[3],b[3])-max(a[1],b[1]))
    p=iw*ih
    ar=lambda z:max(0.,z[2]-z[0])*max(0.,z[3]-z[1])
    return p/max(ar(a)+ar(b)-p,1e-9)

def deduplicate(boxes,labels,*,enabled=False,threshold=.85,protected=()):
    if not len(boxes)==len(labels) or not 0<=threshold<=1:
        raise ValueError('box/label counts or threshold')
    if any(len(row)!=5 or not all(isfinite(float(v)) for v in row) for row in boxes):
        raise ValueError('expected finite xyxy+score rows')
    protected={frozenset(pair) for pair in protected}
    kept,dropped=[],[]
    order=sorted(range(len(boxes)),key=lambda j:(-float(boxes[j][4]),j))
    if not enabled:
        # V8 redundantly computed same-class overlaps even when no box could be removed.
        # Keep exact score order for cross-class reporting and exact native order on return.
        kept=order
    else:
        for j in order:
            overlap,k=max(((box_iou(boxes[j],boxes[k]),k) for k in kept if labels[j]==labels[k] and frozenset((j,k)) not in protected),default=(0.,-1))
            if k>=0 and overlap>=threshold:
                dropped.append((j,k,overlap))
            else:
                kept.append(j)
    cross=[]
    for j,k in combinations(kept,2):
        if labels[j]!=labels[k]:
            overlap=box_iou(boxes[j],boxes[k])
            if overlap>=threshold: cross.append((j,k,overlap))
    return sorted(kept),dropped,cross
