"""Target-relative, image-plane neighbor pilot for this near-vertical road clip.
No metric distance, road segmentation, vehicle priority or overtaking assertions.
"""
import math,json,argparse
from pathlib import Path
def shape(b):
    return ((b[0]+b[2])/2,(b[1]+b[3])/2,b[2]-b[0],b[3]-b[1])
class Neighborhood:
    def __init__(self,angle=0):
        self.a=math.radians(angle);self.active={};self.target=None
    def step(self,n,tid,tracks,classes=None,allowed=None):
        if tid is None or tid not in tracks or (classes is not None and allowed is not None and classes.get(tid) not in allowed):
            self.active={};self.target=None;return []
        if tid!=self.target:self.active={}
        self.target=tid
        x,y,w,h=shape(tracks[tid]);ne=[];now={}
        c,s=math.cos(self.a),math.sin(self.a)
        for idx,b in tracks.items():
            if idx==tid or (classes is not None and allowed is not None and classes.get(idx) not in allowed):continue
            u,v,p,q=shape(b)
            if min(w,h,p,q)<6 or not .42<=p/w<=2.25 or not .45<=q/h<=2.0:continue
            # Axis is manual clip context, not claimed as a calibrated ground-plane model.
            lat=((u-x)*c-(v-y)*s)/((w+p)/2)
            along=((u-x)*s+(v-y)*c)/((h+q)/2)
            if .62<=abs(lat)<=4.0 and abs(along)<=.90 and .65<=p/w<=1.55 and .65<=q/h<=1.55:
                key='Yan hizasında'
            elif abs(lat)<=2.05 and .85<abs(along)<=3.75:
                key='Ön tarafta' if along<0 else 'Arka tarafta'
            else:continue
            prev=self.active.get(idx)
            start=prev[1] if prev and prev[0]==key and prev[2]==n-1 else n
            now[idx]=(key,start,n)
            if n-start>=(1 if key=='Yan hizasında' else 2):
                ne.append(dict(id=idx,relation=key,lateral=round(lat,3),along=round(along,3),target=tid))
        self.active=now
        return sorted(ne,key=lambda p:abs(p['along'])+.2*abs(p['lateral']))
def run(data):
    g=Neighborhood(); rows=[]
    for q in data['frames']:
        t=q['cmd']['target_id'];t=str(t) if t is not None and q['cmd']['status']=='tracking' else None
        rows.append(g.step(q['i'],t,q['tracks']))
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('trace',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    out=run(json.loads(a.trace.read_text()));a.out.write_text(json.dumps(out,ensure_ascii=False))
    segments=[];past={}
    for i,valid in enumerate(out):
        k={(v['target'],v['id'],v['relation']) for v in valid}
        for t in set(past)-k:
            begin=past.pop(t);segments.append((begin,i-1,t))
        for x in k:past.setdefault(x,i)
    for t,v in past.items():segments.append((v,len(out)-1,t))
    print(*sorted(segments),sep='\n')
