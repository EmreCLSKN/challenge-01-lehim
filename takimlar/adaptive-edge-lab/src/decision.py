"""Causal multi-rate, rule-scored Decision head. No retraining or detector changes."""
from collections import deque,Counter
from math import ceil
from statistics import median

class EventDecision:
    def __init__(self,fps=30):
        if fps<=0: raise ValueError('fps must be positive')
        self.fps=fps
        self.windows=tuple(max(2,round(fps*s)) for s in (.5,2,5))
        self.need=max(3,ceil(.10*fps))
        self.pairs={}
        self.counts=Counter()
        self.last=-1
    def step(self,t,edges,active):
        if t<=self.last: raise ValueError('frames not strictly increasing')
        self.last=t
        self.pairs={p:s for p,s in self.pairs.items() if t-s['last']<self.windows[-1]}
        events=[]; rows=[]; state={}
        for e in sorted(edges,key=lambda z:z['pair']):
            p=tuple(sorted(e['pair'])); d=float(e['distance'])
            if not set(p)<=active or p[0]==p[1]: continue
            a=self.pairs.setdefault(p,dict(last=-999,run=0,near=False,h=deque()))
            gap=t-a['last']
            if gap>1:
                a['run']=0
                if gap>5: a['near']=False; a['h'].clear()
            a['last']=t
            h=a['h']; h.append((t,d))
            while h and h[0][0]<=t-self.windows[-1]: h.popleft()
            windows={}
            for seconds,width in zip(('0.5','2','5'),self.windows):
                q=[v for j,v in h if j>t-width]
                n=len(q)
                directions=[(y>x+.025)-(y<x-.025) for x,y in zip(q,q[1:])]
                directions=[i for i in directions if i]
                windows[seconds]={'samples':n,'near_fraction':sum(v<.68 for v in q)/n,
                    'far_fraction':sum(v>.90 for v in q)/n,
                    'reversals':sum(u!=v for u,v in zip(directions,directions[1:])),
                    'covered':n/width,'full':n==width}
            crossed=(d>.90) if a['near'] else (d<.68)
            a['run']=a['run']+1 if crossed else 0
            short=windows['0.5']; mid=windows['2']; long=windows['5']
            key='far_fraction' if a['near'] else 'near_fraction'
            # Fixed before evaluation. Long-term volatility is usable only after a full window.
            mid_ok=mid['samples']<2*self.need or mid['reversals']<=.50*mid['samples']
            long_ok=not long['full'] or long['reversals']<=.40*long['samples']
            # Compare against short support to avoid stale/missing IDs producing a transition.
            ready=a['run']>=self.need and short[key]>=.60 and mid_ok and long_ok
            action='observe'; candidate=None
            if crossed:
                candidate='SEPARATE' if a['near'] else 'NEAR'
                action='wait_identity_or_continuity' if a['run']<self.need else 'wait_temporal_evidence'
                if ready:
                    action='emit'; events.append([*p,candidate]); a['near']=not a['near']; a['run']=0
            state[p]=a['near']
            self.counts[action]+=1
            rows.append(dict(pair=list(p),distance=d,identity='same_current_pair',candidate=candidate,
                action=action,streak=a['run'],windows=windows,near=a['near']))
        return state,events,rows
