"""Opt-in M6 (four observation-frame memory, guarded image-plane relations).
No Pillow/SciPy/feature extraction, no detector or video modifications.
"""
import numpy as np
from contextlib import nullcontext
from memory import GuardedMemory,RelationEligibility
from gemstone_core import deduplicate

class M6Pipeline:
    def __init__(self):
        self.memory=GuardedMemory()
        self.relations=RelationEligibility(guard=True,traffic=True,wide_scene=True)
        self.rels={};self.events=0;self.pair_count=0;self.removed=0;self.ambiguous=0
        self.last_guard=None
    @property
    def tracks(self):return self.memory.tracks
    @property
    def next_id(self):return self.memory.next_id
    @property
    def repeated(self):return self.memory.repeated
    @property
    def recovered(self):return self.memory.recovered
    def step(self,d,cls,image_size):
        d=np.asarray(d).reshape(-1,5);cls=np.asarray(cls).reshape(-1)
        with self.stage_prof.stage('geo_short_association') if hasattr(self,"stage_prof") else nullcontext():
            r=self.memory.step(d,cls)
        with self.stage_prof.stage('geo_pair_eligibility') if hasattr(self,"stage_prof") else nullcontext():
            rr=self.relations.step(self.memory.frame,self.tracks,r,d,image_size)
        self.memory.mark_eligible(rr)
        self.events+=len(rr['events']);self.pair_count+=len(rr['edges'])
        self.rels={(a,b):(state,0,self.memory.frame) for a,b,state,_ in rr['edges']}
        kept=(cls>=0)&(d[:,4]>=.20)&(d[:,2]>d[:,0])&(d[:,3]>d[:,1])
        with self.stage_prof.stage('geo_crossclass_audit') if hasattr(self,"stage_prof") else nullcontext():
            _,_,cross=deduplicate(d[kept],cls[kept],enabled=False)
        self.ambiguous+=len(cross)
        self.last_edges=rr['edges']
        self.last_guard=dict(eligible=rr['eligible'],ineligible=rr['ineligible'],blocked=rr['blocked'],
                             evaluated_pairs=len(rr['edges']),events=rr['events'])
        return dict(r,events=rr['events'],eligible=rr['eligible'],ineligible=rr['ineligible'])
