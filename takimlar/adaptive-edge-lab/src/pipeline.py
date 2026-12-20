"""Shared postprocessing used by the physical O1 demo and offline replay."""
import itertools
import numpy as np
from gemstone_core import deduplicate

def center(b):
    return (b[:2] + b[2:]) * .5

def diagonal(b):
    return float(np.linalg.norm(b[2:] - b[:2]))

def iou(a,b):
    inter = float(np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))))
    return inter / max(float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2]))-inter,1e-9)

class Pipeline:
    def __init__(self, enabled=False, *, temporal=False):
        self.enabled=enabled
        self.temporal=temporal
        self.distinct={}
        self.protected_count=0
        self.tracks,self.rels={},{}
        self.frame=self.next_id=self.repeated=self.recovered=self.pair_count=self.events=0
        self.removed=self.ambiguous=0

    def step(self, d, cls):
        d=np.asarray(d).reshape(-1,5)
        cls=np.asarray(cls).reshape(-1)
        if len(d)!=len(cls) or not np.isfinite(d).all():
            raise ValueError('invalid native detection arrays')
        tracks,rels,frames=self.tracks,self.rels,self.frame
        next_id,repeated,recovered,pair_count,events=self.next_id,self.repeated,self.recovered,self.pair_count,self.events
        removed,ambiguous=self.removed,self.ambiguous
        emitted=[]
        keep=(cls>=0)&(d[:,4]>=.20)&(d[:,2]>d[:,0])&(d[:,3]>d[:,1])
        native_rows=np.flatnonzero(keep)
        d,cls=d[keep],cls[keep]
        protected=set()
        if self.temporal:
            # Provisional one-to-one association to recently observed tracks.
            candidates=sorted((-iou(t[0],row[:4]),key,j)
                for key,t in tracks.items() if t[3]>=2 and frames-t[2]<=2
                for j,row in enumerate(d) if t[1]==cls[j])
            linked={}
            claimed=set()
            for score,key,j in candidates:
                if score<=-.20 and key not in linked and j not in claimed:
                    linked[key]=j
                    claimed.add(j)
            self.distinct={pair:when for pair,when in self.distinct.items()
                           if frames-when<=16}
            for (a,b) in self.distinct:
                if a in linked and b in linked:
                    j,k=linked[a],linked[b]
                    if iou(d[j,:4],d[k,:4])>=.85:
                        protected.add((j,k))
            self.protected_count+=len(protected)
        chosen,dropped,cross=deduplicate(d,cls,enabled=self.enabled,threshold=.85,protected=protected)
        removed+=len(dropped); ambiguous+=len(cross)
        select=np.asarray(chosen,dtype=np.intp)
        native_rows=native_rows[select]
        d,cls=d[select],cls[select]
        candidates=[]
        for key,(b,c,last,hits) in tracks.items():
            if frames-last>4:
                continue
            for j,row in enumerate(d):
                if cls[j]!=c:
                    continue
                overlap=iou(b,row[:4])
                shift=float(np.linalg.norm(center(b)-center(row[:4])))/max(diagonal(b),diagonal(row[:4]),1e-9)
                if overlap>=.20 or shift<=.30:
                    candidates.append((-(overlap+.30*(1-min(1.,shift))),key,j))
        active, used = set(), set()
        associations={}
        for _,key,j in sorted(candidates):
            if key in active or j in used:
                continue
            _,c,last,hits=tracks[key]
            repeated += 1
            recovered += int(frames-last>1)
            tracks[key]=(d[j,:4].copy(),c,frames,hits+1)
            active.add(key); used.add(j)
            associations[key]=int(native_rows[j])
        for j,row in enumerate(d):
            if j not in used:
                next_id+=1
                tracks[next_id]=(row[:4].copy(),int(cls[j]),frames,1)
                active.add(next_id)
                associations[next_id]=int(native_rows[j])
        tracks={k:z for k,z in tracks.items() if frames-z[2]<=4}
        rels={k:z for k,z in rels.items() if k[0] in tracks and k[1] in tracks}
        stable=sorted(k for k in active if tracks[k][3]>=2)
        for a,b in itertools.combinations(stable,2):
            if (self.temporal and tracks[a][1]==tracks[b][1]
                    and iou(tracks[a][0],tracks[b][0])<=.35):
                self.distinct[a,b]=frames
            pair_count+=1
            ba,bb=tracks[a][0],tracks[b][0]
            distance=float(np.linalg.norm(center(ba)-center(bb)))/max((diagonal(ba)+diagonal(bb))*.5,1e-9)
            state,streak,last=rels.get((a,b),(False,0,-2))
            crossing=distance>.90 if state else distance<.68
            streak=(streak+1 if last==frames-1 else 1) if crossing else 0
            if streak>=2:
                state=not state; streak=0; events+=1
                emitted.append((a,b,'NEAR' if state else 'SEPARATE'))
            rels[a,b]=state,streak,frames
        self.tracks,self.rels=tracks,rels
        self.next_id,self.repeated,self.recovered,self.pair_count,self.events=next_id,repeated,recovered,pair_count,events
        self.removed,self.ambiguous=removed,ambiguous
        self.frame+=1
        return dict(active=sorted(active), events=emitted, associations=associations, dropped=dropped, cross=cross)
