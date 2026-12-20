"""Opt-in E30 track candidate de-dup. Do not mutate detector evidence."""
import numpy as np
from pipeline import iou

def track_e30_input(d, cls):
    group=np.where(cls==1,0,cls)
    kept=[]
    for i in np.argsort(-d[:,4],kind='stable'):
        x=d[i,:4]; xs=x[2:]-x[:2]
        for j in kept:
            if group[i]!=group[j]:continue
            y=d[j,:4];ys=y[2:]-y[:2]
            if not np.all(np.minimum(x[2:],y[2:])>np.maximum(x[:2],y[:2])):continue

            if iou(x,y)<.36:continue
            if np.max(np.maximum(xs/ys,ys/xs))>2.0:continue
            if np.max(np.abs((x[:2]+x[2:]-y[:2]-y[2:])*.5)/np.maximum(xs,ys))>.42:continue
            break
        else:kept.append(i)
    return d[kept],group[kept]
