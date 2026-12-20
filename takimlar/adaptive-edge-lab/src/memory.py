"""Experimental association and relation eligibility, on recorded model outputs.
No detection or class edits. 24-frame re-identification uses a handcrafted ROI descriptor.
All geometry is image-plane, not metric 3D distance.
"""
from itertools import combinations
from collections import Counter
import numpy as np
from pipeline import iou, center, diagonal

def shape_change(a,b):
    return float(np.max(np.abs(np.log(np.maximum(a[2:]-a[:2],1e-6)/np.maximum(b[2:]-b[:2],1e-6)))))

def norm_shift(a,b):
    return float(np.linalg.norm(center(a)-center(b))/max(min(diagonal(a),diagonal(b)),1.))

def hood_like(b, image_size, wide_scene=False):
    w,h=image_size
    bw,bh=b[2:]-b[:2]
    if wide_scene:
        # Opt-in dashcam rule: broad bottom-touching region, not a generic object classifier.
        return bw>=.80*w and bh>0 and bw/bh>=2.8 and b[1]>=.45*h and b[3]>=.90*h
    return bw>=.75*w and bh>0 and bw/bh>=4 and b[1]>=.60*h and b[3]>=.85*h

def conflict(a,b):
    inter=float(np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))))
    small=min(float(np.prod(a[2:]-a[:2])),float(np.prod(b[2:]-b[:2])))
    iom=inter/max(small,1e-9)
    ov=iou(a,b)
    return ov>=.50 or (iom>=.75 and norm_shift(a,b)<=.65) or (ov>=.30 and norm_shift(a,b)<=.45)


def admissible_short(boxes, centres, diags, b, pred):
    # For each rectangle a zero intersection implies IoU=0. The infinity
    # norm is a lower bound on the Euclidean displacement. Use the looser
    # max-diagonal bound at b to preserve legacy scale-rejection telemetry.
    def bound(q, use_max):
        diag=float(np.linalg.norm(q[2:]-q[:2]))
        d=np.maximum(diags,diag) if use_max else np.minimum(diags,diag)
        radius=.30*np.maximum(d,1.)+1e-8
        delta=np.max(np.abs(centres-(q[:2]+q[2:])*.5),axis=1)
        overlap=np.all((boxes[:,2:]>q[:2])&(boxes[:,:2]<q[2:]),axis=1)
        return overlap | (delta<=radius)
    return bound(b,True) | bound(pred,False)

class GuardedMemory:
    def __init__(self, *, recovery=False, wide_scene=False, conservative=False):
        self.recovery=recovery;self.wide_scene=wide_scene;self.conservative=conservative
        self.eligible_count=Counter();self.last_eligible={}
        self.tracks={}; self.velocity={}; self.features={}
        self.frame=-1; self.next_id=0; self.repeated=0; self.recovered=0
        self.long_recovered=0; self.repairs=[]; self.rejections=Counter(); self.feature_requests=0

    def mark_eligible(self, result):
        """Remember eligibility of the last actual observation, not hypothetical predictions."""
        for k in self.tracks:
            if self.tracks[k][2]==self.frame:
                self.last_eligible[k]=k in result["eligible"]
                self.eligible_count[k]+=int(self.last_eligible[k])
        self.last_eligible={k:v for k,v in self.last_eligible.items() if k in self.tracks}
        self.eligible_count=Counter({k:v for k,v in self.eligible_count.items() if k in self.tracks})

    def step(self, d, cls, rgb=None):
        self.frame+=1; t=self.frame
        d=np.asarray(d,dtype=float).reshape(-1,5); cls=np.asarray(cls).reshape(-1)
        if len(d)!=len(cls) or not np.isfinite(d).all():raise ValueError("invalid native detections")
        if self.recovery and rgb is None:raise ValueError("RGB required for long recovery")
        idx=np.flatnonzero((cls>=0)&(d[:,4]>=.20)&(d[:,2]>d[:,0])&(d[:,3]>d[:,1]))
        boxes=d[idx,:4]; classes=cls[idx]
        fcache={}
        def feature(j):
            if j not in fcache:
                from appearance import descriptor
                fcache[j]=descriptor(rgb,boxes[j],1.)
                self.feature_requests+=1
            return fcache[j]
        active=set(); used=set(); assoc={}
        def take(k,j,long=False):
            b,c,last,hits=self.tracks[k]; gap=t-last
            self.velocity[k]=.60*self.velocity[k]+.40*(boxes[j]-b)/gap
            self.tracks[k]=(boxes[j].copy(),c,t,hits+1)
            active.add(k); used.add(j); assoc[k]=int(idx[j])
            self.repeated+=1; self.recovered+=int(gap>1)
            if long:
                self.long_recovered+=1
                self.repairs.append(dict(frame=t,id=k,last=last,gap=gap,old_box=b.tolist(),new_box=boxes[j].tolist(),similarity=float(self.features[k][0]@feature(j))))
            if self.recovery and (gap>1 or t-self.features[k][1]>=8):
                f=feature(j); f=.8*self.features[k][0]+.2*f
                self.features[k]=(f/max(np.linalg.norm(f),1e-8),t)
        short=[]
        spatial=getattr(self,"spatial_gate",False)
        native=getattr(self,"native_geometry",None)
        fast=native.short(t,self.tracks,self.velocity,boxes,classes) if native is not None and spatial else None
        if fast is not None:
            short,skipped,scale=fast
            self.spatial_skipped=getattr(self,"spatial_skipped",0)+skipped
            if scale:self.rejections["scale"]+=scale
        else:
            if spatial:
                centres=(boxes[:,:2]+boxes[:,2:])*.5
                diags=np.linalg.norm(boxes[:,2:]-boxes[:,:2],axis=1)
            for k,(b,c,last,hits) in self.tracks.items():
                gap=t-last
                if gap>4:continue
                pred=b+self.velocity[k]*gap
                if min(pred[2:]-pred[:2])<=0:pred=b
                if spatial:
                    same=classes==c
                    candidates=np.flatnonzero(same & admissible_short(boxes,centres,diags,b,pred))
                    self.spatial_skipped=getattr(self,"spatial_skipped",0)+int(np.count_nonzero(same))-len(candidates)
                else:
                    candidates=range(len(boxes))
                for j in candidates:
                    q=boxes[j]
                    if classes[j]!=c:continue
                    # Symmetric scale gate plus min-size normalized displacement prevents giant-box ID capture.
                    delta=shape_change(b,q)
                    ov=max(iou(b,q),iou(pred,q))
                    shift=min(norm_shift(b,q),norm_shift(pred,q))
                    if delta>.80:
                        if iou(b,q)>=.20 or np.linalg.norm(center(b)-center(q))/max(diagonal(b),diagonal(q),1)<=.30:
                            self.rejections["scale"]+=1
                        continue
                    if ov>=.20 or shift<=.30:
                        short.append((-(ov+.30*(1-min(1.,shift))-.12*delta),k,j))
        for _,k,j in sorted(short):
            if k not in active and j not in used:take(k,j)
        if self.recovery:
            # Only mature lost tracks; only after normal local matching. Ambiguous candidates abstain.
            cand=[]
            for k,(b,c,last,hits) in self.tracks.items():
                gap=t-last
                if k in active or gap<5 or gap>24 or hits<3:continue
                if self.conservative and (not self.last_eligible.get(k,False) or self.eligible_count[k]<2 or min(b[2:]-b[:2])<12):
                    self.rejections["untrusted_recovery_source"]+=1;continue
                if self.wide_scene and hood_like(b,(rgb.shape[1],rgb.shape[0]),True):continue
                pred=b+self.velocity[k]*min(gap,12)
                if min(pred[2:]-pred[:2])<=0:pred=b
                for j,q in enumerate(boxes):
                    if j in used or classes[j]!=c:continue
                    if self.conservative and (min(q[2:]-q[:2])<12 or any(conflict(q,boxes[l]) for l in used)):
                        self.rejections["ambiguous_recovery_target"]+=1;continue
                    if self.wide_scene and hood_like(q,(rgb.shape[1],rgb.shape[0]),True):continue
                    size=shape_change(b,q); dist=norm_shift(pred,q)
                    if size>.45 or dist>min(1.0,.50+.035*gap):continue
                    f=feature(j); sim=float(self.features[k][0]@f)
                    if sim<.83+.002*gap or not np.any(f):continue
                    cost=.45*dist+.25*size+.7*(1-sim)+.01*gap
                    if cost<.55:cand.append((cost,k,j))
            for v,k,j in sorted(cand):
                if k in active or j in used:continue
                alt=min((x for x,a,b in cand if (a==k or b==j) and (a,b)!=(k,j)),default=1e6)
                if alt-v<=.07:
                    self.rejections["ambiguous_recovery"]+=1
                    continue
                take(k,j,True)
        for j,q in enumerate(boxes):
            if j in used:continue
            self.next_id+=1;k=self.next_id
            self.tracks[k]=(q.copy(),int(classes[j]),t,1)
            self.velocity[k]=np.zeros(4)
            if self.recovery:self.features[k]=(feature(j),t)
            active.add(k);assoc[k]=int(idx[j])
        ttl=24 if self.recovery else 4
        self.tracks={k:v for k,v in self.tracks.items() if t-v[2]<=ttl}
        self.velocity={k:v for k,v in self.velocity.items() if k in self.tracks}
        self.features={k:v for k,v in self.features.items() if k in self.tracks}
        return dict(active=sorted(active),associations=assoc)


class FrameGeometry:
    # Only actual boxes from the current frame. No state survives a frame.
    def __init__(self,tracks,keys):
        self.coords={k:tuple(map(float,tracks[k][0])) for k in keys}
        self.centres={k:center(tracks[k][0]) for k in keys}
        self.diags={k:diagonal(tracks[k][0]) for k in keys}
        self.areas={k:float(np.prod(tracks[k][0][2:]-tracks[k][0][:2])) for k in keys}
        self.overlaps={}
        self.distances={}
    def pair(self,a,b):
        return (a,b) if a<b else (b,a)
    def overlap(self,a,b):
        k=self.pair(a,b)
        if k not in self.overlaps:
            x,y,r,z=self.coords[a]; X,Y,R,Z=self.coords[b]
            i=max(0.,min(r,R)-max(x,X))*max(0.,min(z,Z)-max(y,Y))
            aa,ab=self.areas[a],self.areas[b]
            self.overlaps[k]=(i/max(aa+ab-i,1e-9),i/max(min(aa,ab),1e-9))
        return self.overlaps[k]
    def distance(self,a,b):
        k=self.pair(a,b)
        if k not in self.distances:
            self.distances[k]=float(np.linalg.norm(self.centres[k[0]]-self.centres[k[1]]))
        return self.distances[k]
    def norm_shift(self,a,b):
        return self.distance(a,b)/max(min(self.diags[a],self.diags[b]),1.)
    def conflict(self,a,b):
        ov,iom=self.overlap(a,b)
        return ov>=.50 or (iom>=.75 and self.norm_shift(a,b)<=.65) or (ov>=.30 and self.norm_shift(a,b)<=.45)
    def normalized_distance(self,a,b):
        return self.distance(a,b)/max((self.diags[a]+self.diags[b])*.5,1e-9)

class RelationEligibility:
    """Abstain on uncertain physical-object pairs. Keep observations even if ignored for relations."""
    def __init__(self, *, guard=False, traffic=False, wide_scene=False):
        self.guard=guard;self.traffic=traffic;self.wide_scene=wide_scene
        self.rels={};self.distinct={};self.last_visible={}
        self.counts=Counter()
    def step(self, t, tracks, result, d, image_size=(416,250)):
        stable=sorted(k for k in result['active'] if tracks[k][3]>=2)
        eligible=set(stable); reasons={}; blocked=set(); emitted=[]; evaluated=[]
        g=FrameGeometry(tracks,stable) if getattr(self,"geometry_cache",False) else None
        if self.guard:
            if self.traffic:
                for k in stable:
                    if hood_like(tracks[k][0],image_size,self.wide_scene):
                        eligible.discard(k);reasons[k]="ego_like_geometry"
            valid=sorted(eligible)
            # Two prior clearly separated observations provide evidence against alias grouping.
            for a,b in combinations(valid,2):
                ba,bb=tracks[a][0],tracks[b][0]
                if (g.overlap(a,b)[0]<.10 and g.norm_shift(a,b)>.70) if g is not None else (iou(ba,bb)<.10 and norm_shift(ba,bb)>.70):
                    n,last=self.distinct.get((a,b),(0,-2))
                    self.distinct[a,b]=(min(2,n+1) if last>=t-2 else 1,t)
            # Do not merge or delete tracks: choose a relation representative only for ambiguous aliases.
            order=sorted(valid,key=lambda k:(-tracks[k][3],-float(d[result['associations'][k]][4]),k))
            reps=[]
            for k in order:
                q=tracks[k][0]
                for r in reps:
                    a,b=sorted((k,r)); n,last=self.distinct.get((a,b),(0,-100))
                    if (g.conflict(k,r) if g is not None else conflict(q,tracks[r][0])) and not (n>=2 and t-last<=24):
                        eligible.discard(k);reasons[k]=f"uncertain_alias_of:{r}"; break
                else:reps.append(k)
            for a,b in combinations(sorted(eligible),2):
                if (g.conflict(a,b) if g is not None else conflict(tracks[a][0],tracks[b][0])):blocked.add((a,b))
        self.counts["ineligible_node_obs"]+=len(reasons)
        self.counts["ego_like_node_obs"]+=sum(v=="ego_like_geometry" for v in reasons.values())
        self.counts["alias_node_obs"]+=sum(v.startswith("uncertain_alias") for v in reasons.values())
        self.counts["candidate_pairs"]+=len(stable)*(len(stable)-1)//2
        self.rels={p:z for p,z in self.rels.items() if set(p)<=tracks.keys()}
        self.distinct={p:z for p,z in self.distinct.items() if set(p)<=tracks.keys() and t-z[1]<=24}
        for a,b in combinations(sorted(eligible),2):
            if (a,b) in blocked:continue
            ba,bb=tracks[a][0],tracks[b][0]
            distance=g.normalized_distance(a,b) if g is not None else float(np.linalg.norm(center(ba)-center(bb)))/max((diagonal(ba)+diagonal(bb))*.5,1e-9)
            state,streak,last=self.rels.get((a,b),(False,0,-2))
            # Stale pair history must not trigger SEPARATE after a long uncertain interval.
            if self.guard and t-last>5:state,streak=False,0
            crossing=distance>.90 if state else distance<.68
            streak=(streak+1 if last==t-1 else 1) if crossing else 0
            if streak>=2:
                state=not state;streak=0;emitted.append((a,b,"NEAR" if state else "SEPARATE"))
            self.rels[a,b]=(state,streak,t)
            evaluated.append((a,b,state,distance))
        self.counts["evaluated_pairs"]+=len(evaluated)
        self.counts["abstained_pairs"]+=len(stable)*(len(stable)-1)//2-len(evaluated)
        return dict(events=emitted,eligible=sorted(eligible),ineligible=reasons,blocked=sorted(blocked),edges=evaluated)
