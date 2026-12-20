from collections import deque
import math
import numpy as np
from tpl_native import sampler

def iou(a,b):
    a,b=np.asarray(a),np.asarray(b)
    inter=np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    return float(inter/max(1e-7,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))
def group(c):return 0 if int(c) in (0,1) else int(c)
def confirm_rank(rows, min_score=.53, margin=.12):
    if not rows:return None
    ranked=sorted(rows,reverse=True)
    if ranked[0][2]<min_score:return None
    if len(ranked)>1 and ranked[0][0]-ranked[1][0]<margin:return None
    return ranked[0]

class Template:
    """One optional re-link per selected target; causal, observed boxes only."""
    def __init__(self):
        self.vec,self.cosine=sampler()
        self.stats=dict(templates=0,candidates=0,calls=0)
        self.reset()
    def reset(self,id=None):
        self.id=self.native=None if id is None else str(id)
        self.bank=deque(maxlen=9);self.history=deque(maxlen=9);self.votes=deque(maxlen=3)
        self.event=None;self.missing=None
    def run(self,t,im,tracks,classes):
        if self.id is None:return None
        k=self.native
        if k in tracks:
            b=np.asarray(tracks[k],float)
            self.history.append((t,b,group(classes[k])))
            if self.event is None:
                self.stats['templates']+=1
                f=self.vec(im,b)
                if f is not None:self.bank.append(f)
            self.missing=None;self.votes.clear()
            return k
        if self.missing is None:self.missing=t
        if self.event or len(self.bank)<3 or len(self.history)<3:return None
        last,b,cls=self.history[-1]
        gap=t-last
        if not 1<=gap<=22:return None
        self.stats['calls']+=1
        ts=np.asarray([x[0] for x in self.history]);bs=np.array([x[1] for x in self.history])
        mid=(bs[:,:2]+bs[:,2:])/2
        sz=np.median(bs[:,2:]-bs[:,:2],axis=0)
        vel=np.median(np.diff(mid,axis=0)/np.diff(ts)[:,None],axis=0)
        diag=max(1.,float(np.linalg.norm(sz)))
        mag=np.linalg.norm(vel)
        if mag>.33*diag:vel*=.33*diag/mag
        pred=mid[-1]+vel*min(gap,4)
        # Do not grab an unrelated vehicle if original is projected off the image.
        if (pred[0]<0 or pred[0]>=832 or pred[1]<0 or pred[1]>=468):return None
        radius=min(1.7, .67+.073*gap)
        ranked=[]
        for j,box in tracks.items():
            if group(classes[j])!=cls:continue
            x=np.asarray(box,float);dims=x[2:]-x[:2]
            if min(dims)<5 or np.max(np.abs(np.log(dims/sz)))>.64:continue
            dist=float(np.linalg.norm((x[:2]+x[2:])/2-pred)/diag)
            if dist>radius:continue
            self.stats['candidates']+=1
            feature=self.vec(im,x)
            if feature is None:continue
            sims=sorted((self.cosine(v,feature) for v in self.bank),reverse=True)
            sim=.80*sims[0]+.20*sims[1]
            ranked.append((sim-.085*dist,j,sim,dist))
        winner=confirm_rank(ranked)
        self.votes.append(winner[1] if winner else None)
        if winner is None:return None
        _,j,sim,dist=winner
        if self.votes.count(j)<2:return None
        self.native=j
        self.event=dict(sample=t,seconds=t/6,missing_sample=self.missing,stable_id=int(self.id),
            old_internal=int(k),new_internal=int(j),similarity=round(sim,3),distance=round(dist,3))
        return j
