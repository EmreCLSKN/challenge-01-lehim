"""Opt-in experimental RGB appearance + image-plane motion and deterministic commands.
No SLM, metric speed, or world-space geometry. No influence on tracking.
"""
import re
import numpy as np

def estimate_color(rgb, box):
    h,w=rgb.shape[:2]
    x1,y1,x2,y2=np.asarray(box,dtype=float)
    # Central crop avoids borders; clipped to real image, excluding letterbox.
    x0=max(0,int(np.ceil(x1+.25*(x2-x1)))); x3=min(w,int(np.floor(x2-.25*(x2-x1))))
    y0=max(0,int(np.ceil(y1+.25*(y2-y1)))); y3=min(h,int(np.floor(y2-.25*(y2-y1))))
    if x3-x0<4 or y3-y0<4: return 'unknown',0.0
    sample=rgb[y0:y3:max(1,(y3-y0)//12),x0:x3:max(1,(x3-x0)//12)].reshape(-1,3).astype(np.int16)
    if len(sample)<16: return 'unknown',0.0
    r,g,b=sample.T
    hi=sample.max(1); lo=sample.min(1); delta=hi-lo
    ach=delta<=30
    masks={'white':ach&(lo>=175),'black':hi<=55,
           'gray':ach&(lo>55)&(lo<175),
           'red':(r>=g+35)&(r>=b+35)&(r>=95),
           'blue':(b>=r+35)&(b>=g+35)&(b>=95),
           'green':(g>=r+30)&(g>=b+30)&(g>=95),
           'yellow':(r>=130)&(g>=130)&(np.abs(r-g)<=55)&(np.minimum(r,g)>=b+40)}
    scores={key:float(value.mean()) for key,value in masks.items()}
    key=max(scores,key=scores.get); fraction=scores[key]
    return (key if fraction>=.65 else 'unknown'),round(fraction,3)

def normalize(text):
    return ' '.join(text.lower().replace('ı','i').replace('i̇','i').replace('ş','s').replace('ç','c').replace('ğ','g').replace('ö','o').replace('ü','u').split())

def parse_command(command):
    if not command: return None
    txt=normalize(command)
    m=re.fullmatch(r"id\s*(\d+)(?:['’]?(?:yi|i|u|yu))?\s+takibe al",txt)
    if m: return {'id':int(m.group(1))}
    m=re.fullmatch(r'(beyaz|siyah|gri|kirmizi|mavi|yesil|sari) (?:araci|arabayi|otomobili) takibe al',txt)
    if m:
        return {'color':dict(beyaz='white',siyah='black',gri='gray',kirmizi='red',mavi='blue',yesil='green',sari='yellow')[m.group(1)]}
    return {'unsupported':True}

class SemanticMemory:
    def __init__(self, vehicle_ids=(), command=None, mf_mode=None):
        self.vehicle_ids=set(vehicle_ids)
        self.query=parse_command(command)
        self.previous={}
        self.locked=None
        self.mf=None
        self._sample_index=-1
        self._color_cache={}
        if mf_mode:
            from multifrequency import ObjectScheduler,GraphDelta
            self.mf=ObjectScheduler(mf_mode)
            self._graph=GraphDelta()
    def issue_command(self, command):
        self.query=parse_command(command)
        self.locked=None

    def step(self, rgb, raw_frame, pipeline, result):
        nodes=[]
        rgb=np.asarray(rgb)
        self._sample_index+=1
        decisions=None
        if self.mf:
            from multifrequency import urgent_entities
            state=pipeline.last_scmm
            urgent=urgent_entities(state)
            # Never resolve pending color commands from stale color; query all candidates fresh.
            if self.query and 'color' in self.query and self.locked is None:
                urgent.update(result['active'])
            # Confirm new/changed appearance on next actual sample, never on cache reuse.
            urgent.update(k for k,v in self._color_cache.items() if v['streak']<2)
            if self.locked is not None: urgent.add(self.locked)
            decisions=self.mf.step(self._sample_index,{k:pipeline.tracks[k][0] for k in result['active']},urgent)
            self._color_cache={k:v for k,v in self._color_cache.items() if k in result['active']}
        for key in result['active']:
            box,c,_,hits=pipeline.tracks[key]
            pos=(box[:2]+box[2:])*.5
            last=self.previous.get(key)
            if decisions is None or key in decisions:
                color,confidence=estimate_color(rgb,box)
                prior=self._color_cache.get(key) if self.mf else last
                streak=prior['streak']+1 if prior and prior['observed_color']==color else 1
                if self.mf:
                    self._color_cache[key]=dict(observed_color=color,confidence=confidence,streak=streak,sample=self._sample_index)
            else:
                cache=self._color_cache[key]
                color,confidence,streak=cache['observed_color'],cache['confidence'],cache['streak']
            confirmed=color if streak>=2 and hits>=2 else 'unknown'
            motion='unknown'; velocity=None
            if last and raw_frame>last['frame']:
                vx,vy=(pos-last['pos'])/(raw_frame-last['frame'])
                velocity=[round(float(vx),3),round(float(vy),3)]
                motion=('still' if max(abs(vx),abs(vy))<1 else
                        ('right' if vx>0 else 'left') if abs(vx)>=abs(vy) else
                        ('down' if vy>0 else 'up'))
            self.previous[key]=dict(frame=raw_frame,pos=pos.copy(),observed_color=color,streak=streak)
            nodes.append(dict(id=key,class_id=int(c),hits=hits,color=confirmed,color_fraction=confidence,
                              motion=motion,velocity_model_pixels_per_source_frame=velocity))
        self.previous={k:v for k,v in self.previous.items() if k in pipeline.tracks}
        ids={x['id'] for x in nodes}
        # In M6, retain raw node observations but do not select an unresolved alias/ego target.
        selectable=set(result.get('eligible',ids))
        if 'eligible' in result:
            for n in nodes: n['relation_eligible']=n['id'] in selectable
        relations=[dict(pair=[a,b],relation='NEAR') for (a,b),(state,_,__) in sorted(pipeline.rels.items()) if state and a in ids and b in ids]
        status='not_requested'; candidates=[]
        q=self.query
        if q is not None:
            if 'unsupported' in q: status='unsupported'
            elif self.locked is not None:
                status='tracking' if self.locked in selectable else 'target_unresolved' if self.locked in ids else 'target_not_visible'
            elif 'id' in q:
                candidates=[x['id'] for x in nodes if x['id']==q['id'] and x['hits']>=2 and x['id'] in selectable]
                status='pending'
            elif not self.vehicle_ids: status='vehicle_class_ids_required'
            else:
                candidates=[x['id'] for x in nodes if x['class_id'] in self.vehicle_ids and x['color']==q['color'] and x['hits']>=2 and x['id'] in selectable]
                status='ambiguous' if len(candidates)>1 else 'pending'
            if len(candidates)==1: self.locked=candidates[0]; status='tracking'
        record=dict(frame=raw_frame,nodes=nodes,near_relations=relations,
                    command=dict(status=status,target_id=self.locked,candidates=candidates))
        if self.mf:
            for n in nodes:
                n['appearance_age_samples']=self._sample_index-self._color_cache[n['id']]['sample']
                n['appearance_refreshed']=n['id'] in decisions
            packet=self._graph.step(self._sample_index,{n['id']:n['class_id'] for n in nodes},
                                    {tuple(e['pair']):True for e in relations})
            record['mf_event']=dict(refresh=decisions,delta=packet,counts=dict(self.mf.counts))
        return record
