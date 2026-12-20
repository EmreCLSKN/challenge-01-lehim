"""Optional native geometry; Python still owns greedy assignment and SCMM state."""
from pathlib import Path
import ctypes as C
import numpy as np
D=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
I=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
U=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
class Geometry:
 def __init__(self,path):
  self.so=C.CDLL(str(Path(path).resolve(strict=True)))
  self.so.g_short.argtypes=[C.c_int64,C.c_int64,D,I,I,D,D,D,I,I]
  self.so.g_short.restype=C.c_int64
  self.so.g_recover.argtypes=[D,D,C.c_double,C.c_double,C.c_double,C.c_double,D,I,C.c_int64,U]
  self.so.g_recover.restype=None
  self.short_calls=0;self.fallbacks=0;self.recover_calls=0;self.recover_examined=0;self.recover_skipped=0
 def short(self,t,tracks,velocity,boxes,cls):
  self.short_calls+=1
  ids=[];tc=[];pairs=[]
  for k,(a,c,last,hits) in tracks.items():
   gap=t-last
   if gap>4:continue
   pred=a+velocity[k]*gap
   if min(pred[2:]-pred[:2])<=0:pred=a
   ids.append(k);tc.append(c);pairs.append((*a,*pred))
  n,m=len(ids),len(boxes)
  if not n or not m:return [],0,0
  a=np.array(pairs,np.float64);b=np.ascontiguousarray(boxes,np.float64)
  if np.max(np.abs(a))>1e6 or np.max(np.abs(b))>1e6 or min(np.min(a[:,2:4]-a[:,:2]),np.min(a[:,6:8]-a[:,4:6]),np.min(b[:,2:]-b[:,:2]))<1e-5:
   self.fallbacks+=1;return None
  ij=np.empty((n*m,2),np.int64); scores=np.empty(n*m,np.float64); counts=np.empty(2,np.int64)
  got=self.so.g_short(n,m,a,np.asarray(tc,np.int64),np.ascontiguousarray(cls,np.int64),b,np.empty(0),scores,ij,counts)
  if got<0:
   self.fallbacks+=1;return None
  ret=[(float(x),ids[i],int(j)) for x,(i,j) in zip(scores[:got],ij[:got])]
  # Close scores can swap under a different libm/NumPy rounding path.
  if len(ret)>1:
   sr=sorted(ret)
   if any(abs(v[0]-w[0])<1e-11 for v,w in zip(sr,sr[1:])):
    self.fallbacks+=1;return None
  return ret,int(counts[0]),int(counts[1])
 def recovery(self,old,pred,denom,limit,sc,all_boxes,positions):
  self.recover_calls+=1
  if not positions: return ()
  ids=np.array(positions,np.int64);mode=np.empty(len(ids),np.uint8)
  if np.max(np.abs(old))>1e6 or np.max(np.abs(pred))>1e6 or np.max(np.abs(all_boxes))>1e6:
   return (0 for i in ids)
  self.so.g_recover(old,pred,denom,limit,float(sc[0]),float(sc[1]),all_boxes,ids,len(ids),mode)
  self.recover_examined+=len(ids);self.recover_skipped+=int(np.count_nonzero(mode))
  return mode.tolist()
