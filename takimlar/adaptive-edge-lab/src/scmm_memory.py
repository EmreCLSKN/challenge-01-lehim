"""SCMM / Adaptive-B6 state and visual memory.
Separates ephemeral tracker IDs from persistent entity IDs, with explicit abstention.
Fixed 24 sampled-frame TTL; no hallucinated observations. B6-inspired gates and
unique mutual-margin assignment; no SciPy or PIL on the target.
"""
from dataclasses import dataclass
from collections import Counter,deque
import numpy as np

def unit(x):
    x=np.asarray(x,dtype=np.float32).ravel()
    return x/max(float(np.linalg.norm(x)),1e-8)

def center(b):return (b[:2]+b[2:])*.5
def shape(a,b):
    return float(np.max(np.abs(np.log(np.maximum(a[2:]-a[:2],1)/np.maximum(b[2:]-b[:2],1)))))
def iou(a,b):
    inter=float(np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))))
    return inter/max(float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2]))-inter,1e-8)

def roi64(rgb,b):
    """Deterministic lightweight 64D appearance proxy on canonical RGB; NOT a learned Re-ID encoder."""
    h,w=rgb.shape[:2];x1,y1,x2,y2=b
    x1,x2=np.clip([int(np.floor(x1)),int(np.ceil(x2))],0,w)
    y1,y2=np.clip([int(np.floor(y1)),int(np.ceil(y2))],0,h)
    if x2-x1<2 or y2-y1<2:return np.zeros(64,np.float32)
    xs=np.minimum(x2-1,x1+((np.arange(32)+.5)*(x2-x1)/32).astype(int))
    ys=np.minimum(y2-1,y1+((np.arange(32)+.5)*(y2-y1)/32).astype(int))
    crop=rgb[ys[:,None],xs[None,:]].astype(np.float32)/255
    gray=crop@np.array([.299,.587,.114],np.float32)
    gy,gx=np.gradient(gray);mag=np.hypot(gx,gy)
    hist=np.concatenate([np.sqrt(np.bincount(np.minimum((crop[:,:,c]*8).astype(int).ravel(),7),minlength=8)) for c in range(3)])
    spatial=gray.reshape(4,8,4,8).mean((1,3));spatial-=spatial.mean()
    edge=mag.reshape(4,8,4,8).mean((1,3))
    angle=np.arctan2(gy,gx)%np.pi
    hog=np.bincount(np.minimum((angle*8/np.pi).astype(int).ravel(),7),weights=mag.ravel(),minlength=8)
    return unit(np.r_[unit(hist),unit(spatial),unit(edge),unit(hog)])

@dataclass
class Entity:
    box: np.ndarray
    velocity: np.ndarray
    feature: np.ndarray
    feature_time: int
    first: int
    last: int
    cls: int
    hits: int
    raw_id: int
    history: deque

class SCMM:
    def __init__(self,ttl=24,min_hits=2,min_side=12):
        self.ttl=int(ttl);self.min_hits=int(min_hits);self.min_side=float(min_side)
        self.mem={};self.mapping={};self.next_id=0;self.frame=None
        self.proj=np.random.default_rng(42).normal(size=(64,32)).astype('f')/np.sqrt(32)
        self.counts=Counter();self.repairs=[]
    @staticmethod
    def left_view(s,gap,image_size):
        """Outward motion at a clipped edge is not evidence of occlusion.
        Conservative dashcam guard: do not revive after predicted center leaves view."""
        if image_size is None or gap < 2:return False
        w,h=image_size; x,y=center(s.box);vx,vy=center(s.velocity)
        dt=min(gap,12);edge=2.0
        return bool((s.box[0]<=edge and vx<-.5 and x+vx*dt<0) or
                    (s.box[2]>=w-edge and vx>.5 and x+vx*dt>w) or
                    (s.box[1]<=edge and vy<-.5 and y+vy*dt<0) or
                    (s.box[3]>=h-edge and vy>.5 and y+vy*dt>h))

    def step(self,t,observations,provider,image_size=None):
        if self.frame is not None and t<=self.frame:raise ValueError('frames must strictly increase')
        self.frame=t
        raw=[int(o['raw_id']) for o in observations]
        if len(raw)!=len(set(raw)):raise ValueError('duplicate raw IDs')
        box=[np.asarray(o['box'],float) for o in observations]
        for b in box:
            if b.shape!=(4,) or not np.isfinite(b).all() or min(b[2:]-b[:2])<=0:raise ValueError('bad box')
        cls=[int(o['class']) for o in observations]
        eligible=[i for i,o in enumerate(observations) if o.get('eligible',True)]
        expired=sorted(k for k,s in self.mem.items() if t-s.last>self.ttl)
        for k in expired:del self.mem[k]
        self.mapping={r:k for r,k in self.mapping.items() if k in self.mem}
        feats={};features_raw={}
        def feat(i):
            if i not in feats:
                z=np.asarray(provider(i),np.float32)
                if z.shape!=(64,) or not np.isfinite(z).all():raise ValueError('invalid 64D ROI feature')
                features_raw[raw[i]]=z.tolist();feats[i]=unit(z@self.proj);self.counts['feature_requests']+=1
            return feats[i]
        active=set();ids={};new=[];recovered=[]
        # Existing short tracker IDs are trusted only across a short, plausible geometrical continuation.
        for i in eligible:
            k=self.mapping.get(raw[i]);old=self.mem.get(k)
            if old is not None and k not in active and old.cls==cls[i] and t-old.last<=4:
                gap=t-old.last;pred=old.box+old.velocity*gap
                dist=min(float(np.linalg.norm(center(box[i])-center(old.box))),float(np.linalg.norm(center(box[i])-center(pred))))/max(min(np.linalg.norm(old.box[2:]-old.box[:2]),np.linalg.norm(box[i][2:]-box[i][:2])),1)
                if shape(old.box,box[i])<=.80 and (iou(old.box,box[i])>=.10 or dist<=.65):
                    ids[i]=k;active.add(k);continue
            new.append(i)
        # Lost state candidates: only actual past entities, never another currently visible/uncertain track.
        raw_present=set(raw)
        candidates=[]
        spatial=getattr(self,"spatial_gate",False)
        if spatial: centres=[center(b) for b in box]
        native=getattr(self,"native_geometry",None) if spatial else None
        if not new:native=None
        if native is not None:
            all_boxes=np.ascontiguousarray(box,dtype=np.float64)
            min_sides=[min(b[2:]-b[:2]) for b in box]
        use_buckets=getattr(self,"qw_class_bucket",False) and native is None
        buckets={}
        if use_buckets:
            for i in new:
                if min(box[i][2:]-box[i][:2])>=self.min_side:
                    buckets.setdefault(cls[i],[]).append(i)
        for k,s in self.mem.items():
            if use_buckets and not buckets.get(s.cls):continue
            if k in active or s.hits<self.min_hits or min(s.box[2:]-s.box[:2])<self.min_side or not np.any(s.feature):continue
            gap=t-s.last
            if not 1<=gap<=self.ttl:continue
            if spatial:
                spred=s.box+s.velocity*min(gap,12)
                if min(spred[2:]-spred[:2])<=0:spred=s.box
                sc=center(spred); denom=max(float(max(s.box[2:]-s.box[:2])),1)
                limit=min(1.2,.55+.045*gap)
            if native is None:
                selected=buckets[s.cls] if use_buckets else new
                gated=((i,0) for i in selected)
            else:
                positions=[i for i in new if s.cls==cls[i] and min_sides[i]>=self.min_side
                           and (s.raw_id not in raw_present or s.raw_id==raw[i])]
                gated=zip(positions,native.recovery(s.box,spred,denom,limit,sc,all_boxes,positions))
            for i,code in gated:
                if native is None:
                    if not use_buckets and (s.cls!=cls[i] or min(box[i][2:]-box[i][:2])<self.min_side):continue
                    if s.raw_id in raw_present and s.raw_id!=raw[i]:continue
                if code:
                    if code==2:self.spatial_skipped=getattr(self,"spatial_skipped",0)+1
                    continue
                if spatial:
                    delta=sc-centres[i]
                    if max(abs(delta[0]),abs(delta[1]))>limit*denom+1e-8:
                        self.spatial_skipped=getattr(self,"spatial_skipped",0)+1
                        continue
                    d=float(np.linalg.norm(delta)/denom)
                    if d>limit:continue
                else:
                    pred=s.box+s.velocity*min(gap,12)
                    if min(pred[2:]-pred[:2])<=0:pred=s.box
                    d=float(np.linalg.norm(center(pred)-center(box[i]))/max(float(max(s.box[2:]-s.box[:2])),1))
                size=shape(s.box,box[i])
                if d>min(1.2,.55+.045*gap) or size>.45:continue
                # Do not revive an alias against an already confirmed visible track.
                if any(iou(box[i],box[j])>=.50 for j in ids):continue
                f=feat(i);sim=float(s.feature@f)
                if not np.any(f) or sim<(.87 if len(eligible)>8 else .81)+.002*gap:continue
                cost=.45*d+.25*size+.7*(1-sim)+.01*gap
                if cost<.55:
                    if s.raw_id!=raw[i] and self.left_view(s,gap,image_size):
                        self.counts['exit_recovery_blocked']+=1
                        continue
                    candidates.append((cost,k,i,d,size,sim))
        for cost,k,i,d,size,sim in sorted(candidates):
            if k in active or i in ids:continue
            alt=min((v for v,a,b,*_ in candidates if (a==k or b==i) and (a,b)!=(k,i)),default=1e6)
            if alt-cost<=.07:
                self.counts['ambiguous_recovery']+=1;continue
            s=self.mem[k];gap=t-s.last
            ids[i]=k;active.add(k)
            if raw[i]!=s.raw_id:
                rep=dict(frame=t,id=k,previous_raw_id=s.raw_id,raw_id=raw[i],gap=gap,previous_frame=s.last,
                         old_box=s.box.tolist(),new_box=box[i].tolist(),similarity=sim,cost=cost,margin=None if alt==1e6 else alt-cost)
                self.repairs.append(rep);recovered.append(rep);self.counts['raw_id_repairs']+=1
            self.counts['reidentifications']+=1
        for i in eligible:
            if i not in ids:
                self.next_id+=1;ids[i]=self.next_id;active.add(ids[i])
            k=ids[i];old=self.mem.get(k);gap=0 if old is None else t-old.last
            # Feature budget: B6 first observation/8-frame refresh/reappearance/fast motion.
            refresh=old is None or gap>1 or t-old.feature_time>=8
            if old is not None:
                residual=np.linalg.norm(box[i][:2]-old.box[:2]-old.velocity[:2]*gap)/max(float(max(old.box[2:]-old.box[:2])),1)
                refresh=refresh or residual>.24
            if refresh or i in feats:
                f=feat(i);f=unit(.8*old.feature+.2*f) if old is not None and np.any(old.feature) else f
                age=t
            else:f=old.feature;age=old.feature_time
            vel=np.zeros(4) if old is None else .65*old.velocity+.35*(box[i]-old.box)/gap
            hist=deque(maxlen=16) if old is None else old.history
            hist.append((t,box[i].copy()))
            if old is not None:
                self.counts['matched']+=1;self.counts['reobserved_after_gap']+=int(gap>1)
            self.mem[k]=Entity(box[i].copy(),vel,f,age,t if old is None else old.first,t,cls[i],1 if old is None else old.hits+1,raw[i],hist)
            self.mapping[raw[i]]=k
        assert len(ids)==len(set(ids.values()))
        # Retain only the latest raw association for each entity. Old raw IDs are never reused as canonical IDs.
        self.mapping={s.raw_id:k for k,s in self.mem.items()}
        self.counts['confirmed_observations']+=len(ids);self.counts['raw_observations']+=len(raw)
        self.counts['missing_observations']+=len(self.mem)-len(active)
        self.counts['expired']+=len(expired)
        return dict(mapping={raw[i]:k for i,k in ids.items()},active=sorted(active),
            missing=[dict(id=k,last_seen=s.last,age=t-s.last,box=s.box.tolist(),velocity=s.velocity.tolist(),hits=s.hits) for k,s in sorted(self.mem.items()) if k not in active],
            expired=expired,repairs=recovered,features=features_raw,
            unresolved=[r for i,r in enumerate(raw) if i not in ids])
