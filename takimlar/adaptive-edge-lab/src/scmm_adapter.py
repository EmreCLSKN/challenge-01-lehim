"""Card integration: M6 transient observations -> SCMM canonical entity memory -> relation state.
Original M6 physical detection evidence remains intact; no predicted box is emitted as visible.
"""
import numpy as np
from contextlib import nullcontext
from m6_adapter import M6Pipeline
from scmm_memory import SCMM,roi64

class SCMMPipeline:
    def __init__(self,exit_guard=True):
        self.exit_guard=exit_guard;self.base=M6Pipeline();self.state=SCMM(min_hits=2,min_side=12)
        self.rels={};self._relation_memory={};self.tracks={};self.events=0;self.pair_count=0;self.last_scmm=None
    @property
    def next_id(self):return self.state.next_id
    @property
    def repeated(self):return self.state.counts['matched']
    @property
    def recovered(self):return self.state.counts['reobserved_after_gap']
    @property
    def removed(self):return self.base.removed
    @property
    def ambiguous(self):return self.base.ambiguous
    @property
    def last_guard(self):return self.base.last_guard

    def step(self,d,cls,image_size,rgb=None,feature_override=None):
        raw=self.base.step(d,cls,image_size)
        t=self.base.memory.frame
        obs=[];eligible=set(raw['eligible']);d=np.asarray(d)
        for k in raw['active']:
            box,c,_,hits=self.base.tracks[k];j=raw['associations'][k]
            obs.append(dict(raw_id=k,box=box.tolist(),**{'class':int(c)},hits=hits,score=float(d[j,4]),eligible=k in eligible))
        if feature_override is None:
            if rgb is None:raise ValueError('SCMM requires canonical RGB')
            provider=lambda i:roi64(rgb,obs[i]['box'])
        else:
            provider=lambda i:feature_override[str(obs[i]['raw_id'])]
        with self.stage_prof.stage('geo_canonical_recovery') if hasattr(self,"stage_prof") else nullcontext():
            state=self.state.step(t,obs,provider,image_size if self.exit_guard else None);mapping=state['mapping']
        if feature_override is not None and set(map(str,state['features']))!=set(feature_override):
            raise ValueError('feature request parity mismatch')
        self.tracks={k:(s.box.copy(),s.cls,s.last,s.hits) for k,s in self.state.mem.items()}
        self._relation_memory={p:z for p,z in self._relation_memory.items() if set(p)<=self.tracks.keys() and t-z[2]<=24}
        self.rels={};events=[];edges=[]
        for a,b,_,distance in self.base.last_edges:
            if a not in mapping or b not in mapping:continue
            p=tuple(sorted((mapping[a],mapping[b])))
            if p[0]==p[1] or p in self.rels:continue
            near,streak,last=self._relation_memory.get(p,(False,0,-2))
            if t-last>5:near,streak=False,0
            cross=distance>.90 if near else distance<.68
            streak=(streak+1 if last==t-1 else 1) if cross else 0
            if streak>=2:
                near=not near;streak=0;events.append((*p,'NEAR' if near else 'SEPARATE'))
            self._relation_memory[p]=(near,streak,t);self.rels[p]=(near,streak,t)
            edges.append(dict(pair=list(p),distance=distance,near=near))
        events.sort();edges.sort(key=lambda z:z['pair'])
        self.events+=len(events);self.pair_count+=len(edges)
        for o in obs:o['entity_id']=mapping.get(o['raw_id'])
        self.last_scmm=dict(frame_index=t,observations=obs,
            active=[dict(id=k,raw_id=self.state.mem[k].raw_id,first_seen=self.state.mem[k].first,last_seen=t,
                hits=self.state.mem[k].hits,velocity=self.state.mem[k].velocity.tolist(),history_length=len(self.state.mem[k].history)) for k in state['active']],
            missing=state['missing'],expired=state['expired'],repairs=state['repairs'],unresolved=state['unresolved'],
            features=state['features'],edges=edges,events=events)
        return dict(active=state['active'],eligible=state['active'],events=events,
                    associations={k:raw['associations'][r] for r,k in mapping.items()})
