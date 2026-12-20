"""Object-level multi-rate scheduling. All inputs are observed SCMM states.
Geometry/identity and cheap relation thresholds still run every observation.
No inference skipping at the detector, no fabricated boxes.
"""
from collections import Counter
import math
import json

def center(b): return ((b[0]+b[2])/2,(b[1]+b[3])/2)
def diag(b): return max(math.hypot(b[2]-b[0],b[3]-b[1]),1.)
def dist(a,b): return math.hypot(a[0]-b[0],a[1]-b[1])

class ObjectScheduler:
    def __init__(self,mode='adaptive',slow=10,fast=2,period=4):
        if mode not in ('full','fixed','adaptive'): raise ValueError(mode)
        self.mode=mode; self.slow=slow; self.fast=fast; self.period=period
        self.last={}; self.active=set(); self.counts=Counter()
    def step(self,t,boxes,urgent=()):
        """Boxes keyed by persistent ID; t is sampled-frame index.
        Urgency from command, interaction or re-ID always overrides cadence.
        """
        urgent=set(urgent); ids=set(boxes); self.last={k:v for k,v in self.last.items() if k in ids}
        out={}
        for k,b in sorted(boxes.items()):
            p=center(b); entry=self.last.get(k); reason=None
            if entry is None: reason='new_or_returned'
            elif self.mode=='full': reason='full'
            elif k in urgent: reason='event_or_query'
            else:
                age=t-entry['refresh']
                motion=dist(p,entry['pos'])/diag(b)
                drift=dist(p,entry['refresh_pos'])/diag(b)
                scale=abs(math.log(diag(b)/entry['refresh_scale']))
                interval=self.period if self.mode=='fixed' else self.fast if motion>=.06 else self.slow
                if self.mode=='adaptive' and (drift>=.25 or scale>=.20): reason='state_change'
                elif age>=interval: reason='periodic'
            if reason:
                self.last[k]=dict(refresh=t,refresh_pos=p,refresh_scale=diag(b),pos=p)
                out[k]=reason; self.counts[reason]+=1
            else: entry['pos']=p
            self.counts['opportunities']+=1
        self.active=ids
        self.counts['calls']+=len(out)
        return out

class RelationGate:
    """Cheap threshold gate on existing distances; costly verifier only scheduled
    for crossing candidates. Reproduces SCMM's consecutive 2-frame hysteresis.
    The verifier here is the baseline hysteresis only, not a learned model."""
    def __init__(self): self.memory={}; self.checks=0; self.verifications=0
    def step(self,t,edges):
        current={}; events=[]
        self.memory={p:z for p,z in self.memory.items() if t-z[2]<=24}
        for e in edges:
            p=tuple(sorted(e['pair'])); d=float(e['distance'])
            near,streak,last=self.memory.get(p,(False,0,-2))
            if t-last>5: near,streak=False,0
            cross=(d>.90 if near else d<.68); self.checks+=1
            if cross:
                self.verifications+=1
                streak=streak+1 if last==t-1 else 1
                if streak>=2:
                    near=not near; streak=0; events.append((*p,'NEAR' if near else 'SEPARATE'))
            else: streak=0
            self.memory[p]=(near,streak,t); current[p]=near
        return current,sorted(events)

class GraphDelta:
    """Lossless delta for discrete visibility/class/near graph, not raw geometry."""
    def __init__(self): self.nodes={}; self.edges=set()
    def step(self,t,nodes,edges):
        nodes={int(k):int(v) for k,v in nodes.items()}
        edges={tuple(p) for p,v in edges.items() if v}
        packet={'frame':t,'upsert':[[k,v] for k,v in sorted(nodes.items()) if self.nodes.get(k)!=v],
                'remove':sorted(self.nodes.keys()-nodes.keys()),
                'near_add':[list(p) for p in sorted(edges-self.edges)],
                'near_remove':[list(p) for p in sorted(self.edges-edges)]}
        self.nodes=nodes; self.edges=edges
        return {k:v for k,v in packet.items() if k=='frame' or v}
    @staticmethod
    def apply(nodes,edges,p):
        nodes=dict(nodes);edges=set(edges)
        for k in p.get('remove',[]): nodes.pop(k,None)
        for k,v in p.get('upsert',[]): nodes[k]=v
        for q in p.get('near_remove',[]): edges.discard(tuple(q))
        for q in p.get('near_add',[]): edges.add(tuple(q))
        return nodes,edges

def object_boxes(state):
    return {int(o['entity_id']):o['box'] for o in state['observations'] if o['entity_id'] is not None}

def urgent_entities(state):
    ids={int(k) for e in state['events'] for k in e[:2]}
    ids.update(int(r['id']) for r in state['repairs'])
    # Candidate geometrical crossing/close interaction, not future labels.
    ids.update(int(k) for e in state['edges'] if .55<=float(e['distance'])<=1.05 for k in e['pair'])
    return ids
