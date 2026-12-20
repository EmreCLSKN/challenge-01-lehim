# Ultralytics (AGPL-3.0) kullandığı için bu dosya AGPL-3.0 koşullarına tabidir.
"""Model incire mi zemine mi bakıyor? Test incirlerinde kutu dışını ve kutu içini ayrı ayrı siler,
zeminleri sınıflar arasında değiştirir. 
python3 training/zemin_sinamasi.py CALISMA   (egit.py'nin hazırladığı CALISMA/veri kullanılır)"""
import glob,sys,numpy as np,cv2
from ultralytics import YOLO
import os
K=sys.argv[1]; y=YOLO(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../model/afla_yolo26n.pt'))
def yo(im):
    r=y.predict(im,conf=.01,verbose=False)[0].boxes
    return None if not len(r) else int(r.cls[r.conf.argmax()])==0
L=[]
for p in sorted(glob.glob(K+'/veri/test/images/*.png')):
    im=cv2.imread(p); h,w=im.shape[:2]; _,cx,cy,bw,bh=map(float,open(p.replace('images','labels')[:-3]+'txt').read().split())
    k=np.zeros((h,w),np.float32); cv2.ellipse(k,(int(cx*w),int(cy*h)),(int(bw*w*.55),int(bh*h*.55)),0,0,360,1,-1)
    k=cv2.GaussianBlur(k,(31,31),0)[...,None]; L.append((os.path.basename(p)[:3],im.astype(np.float32),k))
def dene(ad,f):
    for m,g in(('YOLO26',yo),):
        d={'T':[0,0],'P':[0,0],'yok':0}
        for i,(n,im,k) in enumerate(L):
            r=g(f(i,n,im,k).clip(0,255).astype(np.uint8))
            d[n[0]][1]+=1; d['yok']+=r is None; d[n[0]][0]+=(r is not None and bool(r)==(n[0]=='P'))
        print(f"{ad:34}{m:12} temiz {d['T'][0]}/{d['T'][1]}  aflatoksinli {d['P'][0]}/{d['P'][1]}  bulunamadı {d['yok']}")
dene('normal',lambda i,n,im,k:im)
dene('zemin siyah',lambda i,n,im,k:im*k)
def degis(i,n,im,k):
    z=[q for q in L if q[0][0]!=n[0]][i%32]
    return im*k+z[1]*(1-z[2])*(1-k)
dene('zemin karşı sınıftan',degis)
dene('incir silinmiş, yalnız zemin',lambda i,n,im,k:im*(1-k))
