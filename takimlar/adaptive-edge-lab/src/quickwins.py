"""Independent, output-preserving CPU fast paths for VD02."""
import numpy as np

def score_mask(scores, threshold):
    if not len(scores):
        return np.empty(0,dtype=bool)
    dtype=np.result_type(scores[0],threshold)
    return np.logical_not(np.less(scores.astype(dtype,copy=False), np.asarray(threshold,dtype=dtype)))

def fuse_scalar(rows, stats=None):
    kept=[]
    skipped=called=0
    for q,s,c,v in sorted(rows,key=lambda z:(-z[1],z[3])):
        x,y,r,b=map(float,q)
        area=(r-x)*(b-y)
        for _,_,pc,pv,px,py,pr,pb,pa in kept:
            if v==pv:
                if c==pc:continue
                threshold=.85
            else:
                threshold=.45 if c==pc else .75
            if r<=px or pr<=x or b<=py or pb<=y:
                skipped+=1
                continue
            called+=1
            inter=(min(r,pr)-max(x,px))*(min(b,pb)-max(y,py))
            if inter/max((area+pa)-inter,1e-9)>=threshold:
                break
        else:
            kept.append((q,s,c,v,x,y,r,b,area))
    if stats is not None:
        stats['skipped_nonoverlap']+=skipped
        stats['exact_iou']+=called
    return (np.asarray([list(z[0])+[z[1]] for z in kept],np.float32).reshape(-1,5),
            np.asarray([z[2] for z in kept],np.int64), [z[3] for z in kept])

def prep_chw(cv2,crop,uw,uh,dtype):
    # TIDL E12 uint8: fill final tensor once; don't construct a padded HWC tensor.
    small=cv2.resize(crop,(uw,uh),interpolation=cv2.INTER_LINEAR)
    out=np.full((1,3,416,416),114,dtype)
    out[0,:,:uh,:uw]=small.transpose(2,0,1)
    return out
