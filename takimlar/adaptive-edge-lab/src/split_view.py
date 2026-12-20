"""1280x720 split view from actual track and neighbor records; never invents boxes."""
import math
import numpy as np
from collections import Counter

NAMES={0:'Otomobil',1:'Van',2:'Kamyon',3:'Otobus'}
REL={'Ön tarafta':'On tarafta','Arka tarafta':'Arka tarafta','Yan hizasında':'Yan hizasinda'}
STAT={'tracking':'TAKIP AKTIF','target_not_visible':'HEDEF GORUNMUYOR',
      'target_unresolved':'KIMLIK BELIRSIZ','selection_failed':'HEDEF SECILEMEDI',
      'not_requested':'KOMUT BEKLENIYOR','pending':'HEDEF ARANIYOR','ambiguous':'BELIRSIZ HEDEF',
      'unsupported':'KOMUT DESTEKLENMIYOR'}
BG=(23,22,21); LINE=(63,62,60); FG=(242,242,242); MUTED=(169,166,163)
GREEN=(202,239,217); OTHER=(185,220,251); DIM=(142,148,151)

def ascii_text(x):
    return str(x).translate(str.maketrans('çğıöşüÇĞİÖŞÜ','cgiosuCGIOSU')).replace('’',"'")

def label(cv2,im,text,x,y,scale=.56,color=FG,thickness=1,max_width=None):
    text=ascii_text(text)
    if max_width is not None:
        while text and cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,scale,thickness)[0][0]>max_width:
            text=text[:-1]
    cv2.putText(im,text,(int(x),int(y)),cv2.FONT_HERSHEY_SIMPLEX,scale,color,thickness,cv2.LINE_AA)

def fit(cv2, im, x,y,w,h, canvas):
    ih,iw=im.shape[:2]; r=min(w/iw,h/ih)
    nw,nh=max(1,round(iw*r)),max(1,round(ih*r))
    ox=x+(w-nw)//2;oy=y+(h-nh)//2
    canvas[oy:oy+nh,ox:ox+nw]=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_LINEAR)
    return ox,oy,nw,nh

def map_box(b, region):
    ox,oy,w,h=region
    q=np.asarray(b,dtype=float)*[w/832,h/468,w/832,h/468]+[ox,oy,ox,oy]
    q[[0,2]]=np.clip(q[[0,2]],ox,ox+w-1);q[[1,3]]=np.clip(q[[1,3]],oy,oy+h-1)
    return np.rint(q).astype(int)

def target_crop(im,b):
    h,w=im.shape[:2]
    q=np.asarray(b,dtype=float)*[w/832,h/468,w/832,h/468]
    cx,cy=(q[:2]+q[2:])*.5
    side=int(min(w,h,max(36,math.ceil(4.0*max(q[2]-q[0],q[3]-q[1])))))
    x=max(0,min(w-side,int(round(cx-side/2))))
    y=max(0,min(h-side,int(round(cy-side/2))))
    return im[y:y+side,x:x+side]

def render(cv2, im, rec, out_size=(1280,720), source_fps=24):
    if im.ndim!=3 or im.shape[2]!=3:raise ValueError('Expected BGR frame')
    screen=np.empty((720,1280,3),np.uint8);screen[:]=BG
    tracks=rec.get('tracks',{});classes=rec.get('classes',{})
    status=rec.get('cmd',{}).get('status','not_requested')
    target=rec.get('cmd',{}).get('target_id')
    key=str(target) if target is not None and status=='tracking' and str(target) in tracks else None
    neighbors=[r for r in rec.get('neighbors',[]) if r.get('id') in tracks and r.get('id')!=key] if key else []
    neighbor_ids={r['id'] for r in neighbors}
    name=lambda k:NAMES.get(classes.get(k),'Bilinmiyor')
    label(cv2,screen,'Yol goruntusu',24,53,.9,FG,2)
    label(cv2,screen,f"{rec.get('source_frame',rec.get('i',0)*4)/max(source_fps,1e-6):.2f} sn",686,47,.57,MUTED)
    label(cv2,screen,'Hedef yakin plan',835,53,.9,FG,2)
    cv2.line(screen,(812,15),(812,705),LINE,1)
    scene=fit(cv2,im,24,76,768,432,screen)
    mapped={k:map_box(b,scene) for k,b in tracks.items()}
    if key:
        a=mapped[key];src=tuple(((a[:2]+a[2:])//2).tolist())
        for row in neighbors[:4]:
            b=mapped[row['id']];dst=tuple(((b[:2]+b[2:])//2).tolist())
            cv2.line(screen,src,dst,(210,210,194),1,cv2.LINE_AA)
    # Draw boxes then place labels without overlap, target and neighbors first.
    occupied=[]
    for k in sorted(mapped,key=lambda k:(k==key,k in neighbor_ids)):
        x1,y1,x2,y2=mapped[k];col=GREEN if k==key else OTHER if k in neighbor_ids else DIM
        cv2.rectangle(screen,(x1,y1),(x2,y2),col,2 if k==key else 1)
    for k in sorted(mapped,key=lambda k:(k!=key,k not in neighbor_ids,k)):
        x1,y1,x2,y2=mapped[k]
        col=GREEN if k==key else OTHER if k in neighbor_ids else DIM
        txt=f'ID {k} | {name(k)}'
        scale=.44 if k==key or k in neighbor_ids else .32
        tw=cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,scale,1)[0][0]
        candidates=[(x1,y1-7),(x2+6,y1+10),(x1-tw-7,y1+10),(x1,y2+15)]
        for tx,ty in candidates:
            tx=max(27,min(787-tw,int(tx)));ty=max(91,min(502,int(ty)))
            r=(tx-2,ty-12,tx+tw+3,ty+3)
            if any(r[0]<o[2] and r[2]>o[0] and r[1]<o[3] and r[3]>o[1] for o in occupied):
                continue
            occupied.append(r)
            cv2.rectangle(screen,(r[0],r[1]),(r[2],r[3]),BG,-1)
            label(cv2,screen,txt,tx,ty,scale,col)
            break
    cv2.rectangle(screen,(835,76),(1254,495),LINE,1)
    if key:
        crop=target_crop(im,tracks[key])
        fit(cv2,crop,836,77,418,418,screen)
        cv2.rectangle(screen,(847,87),(920,110),BG,-1)
        label(cv2,screen,f'ID {key}',854,104,.52,GREEN)
        label(cv2,screen,name(key),835,560,1.04,FG,2)
        label(cv2,screen,f'ID {key}  |  Model sinifi',835,598,.64,MUTED)
    else:
        label(cv2,screen,'Gorunur hedef yok',858,296,.72,MUTED)
        label(cv2,screen,STAT.get(status,status),835,560,.72,OTHER,2)
    cv2.line(screen,(24,530),(791,530),LINE,1)
    for j,row in enumerate(neighbors[:3]):
        k=row['id'];yy=557+34*j
        label(cv2,screen,f'ID {k} | {name(k)}',25,yy,.56,OTHER,1)
        label(cv2,screen,REL.get(row.get('relation'),row.get('relation','')),290,yy,.56,FG)
    if not neighbors:
        label(cv2,screen,'Gozlenen hedef komsulugu yok',25,558,.55,MUTED)
    counts=Counter(classes[k] for k in tracks if k in classes)
    count_text='   '.join(f'{NAMES[c]} {counts[c]}' for c in NAMES)
    label(cv2,screen,count_text,25,664,.48,MUTED,max_width=752)
    label(cv2,screen,'Gemstone | YOLOX Nano Lite / AM67A TIDL',25,694,.45,MUTED)
    label(cv2,screen,STAT.get(status,status),835,641,.58,GREEN if key else OTHER,1,max_width=410)
    if rec.get('command_text'):
        label(cv2,screen,rec['command_text'],835,666,.45,MUTED,max_width=410)
    label(cv2,screen,'Iliskiler: goruntu duzlemi',835,694,.45,MUTED)
    if out_size!=(1280,720):screen=cv2.resize(screen,out_size)
    return screen
