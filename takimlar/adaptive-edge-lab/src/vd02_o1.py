"""Four-class VisDrone Nano Lite, real AM67A TIDL inference and SCMM/MF relations.
Embedded clip anchors are spatial cues only, not copied detections or target IDs.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from quickwins import score_mask, fuse_scalar, prep_chw
from pipeline import iou
from scmm_adapter import SCMMPipeline
from semantics import SemanticMemory
from decision import EventDecision
from multifrequency import GraphDelta
from profiling import Profiler
from stream_io import Prefetch, AsyncSink

HERE = Path(__file__).resolve().parent
MODEL_NAME = 'vd02_416_uint8.onnx'
CLASS_NAMES = {0:'Otomobil',1:'Van',2:'Kamyon',3:'Otobus'}
W,H = 832,468

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def views_for(w,h,mode):
    if mode=='single': return [(0,0,w,h)]
    if mode!='three': raise ValueError(mode)
    # full image + two overlapping horizontal tiles (same model each time).
    # Predetermined from source geometry, never from reference tracks.
    return [(0,0,w,h),(0,0,round(.62*w),h),(round(.38*w),0,w,h)]

def decoded(outputs):
    if len(outputs)!=2: raise ValueError('Expected native decoded boxes and labels (2 outputs)')
    a,c=map(np.asarray,outputs)
    if a.ndim<2 or a.shape[-1]!=5 or c.size!=a.size//5:
        raise ValueError(f'Unexpected native outputs: {a.shape}, {c.shape}')
    if not np.isfinite(a).all() or not np.isfinite(c).all() or not np.equal(c,np.rint(c)).all():
        raise ValueError('Invalid native outputs')
    return a.reshape(-1,5), c.reshape(-1).astype(np.int64)

def mapped(raw,cls,view,uw,uh,source_w,source_h,view_index,score_threshold=.15):
    l,t,r,b=view
    rows=[]
    for a,c in zip(raw,cls):
        if c<0 or a[4]<score_threshold: continue
        if int(c) not in CLASS_NAMES: raise ValueError(f'Invalid four-class label {c}')
        q=a[:4].astype(float).copy()
        q[[0,2]]=np.clip(q[[0,2]],0,uw)*(r-l)/uw+l
        q[[1,3]]=np.clip(q[[1,3]],0,uh)*(b-t)/uh+t
        if min(q[2:]-q[:2])<=0:continue
        q[[0,2]]*=W/source_w; q[[1,3]]*=H/source_h
        rows.append((q,float(a[4]),int(c),view_index))
    return rows


def mapped_batch(raw,cls,view,uw,uh,source_w,source_h,view_index,score_threshold=.15, *, fast_mask=False):
    l,t,r,b=view
    # Keep baseline scalar comparison (including NumPy 1.x/2.x boundary behavior).
    take=(score_mask(raw[:,4],score_threshold) if fast_mask else
          np.fromiter((not s<score_threshold for s in raw[:,4]),dtype=bool,count=len(raw)))
    idx=np.flatnonzero(take & (cls>=0))
    labels=cls[idx]
    if np.any((labels<0)|(labels>3)):
        bad=next(int(c) for c in labels if c not in CLASS_NAMES)
        raise ValueError(f'Invalid four-class label {bad}')
    q=raw[idx,:4].astype(float,copy=True)
    q[:,::2]=np.clip(q[:,::2],0,uw)*(r-l)/uw+l
    q[:,1::2]=np.clip(q[:,1::2],0,uh)*(b-t)/uh+t
    valid=(q[:,2]>q[:,0])&(q[:,3]>q[:,1])
    q[:,::2]*=W/source_w
    q[:,1::2]*=H/source_h
    return [(q[i],float(raw[idx[i],4]),int(labels[i]),view_index) for i in np.flatnonzero(valid)]

def fuse(rows):
    # Native class-wise NMS can leave overlapping class hypotheses. Suppress near-identical
    # cross-class boxes (IoU >= .85 in same view), preserve raw native results in log.
    kept=[]
    for q,score,cls,view in sorted(rows,key=lambda z:(-z[1],z[3])):
        if any((view!=v and iou(q,p)>=(.45 if cls==c else .75)) or
               (view==v and cls!=c and iou(q,p)>=.85) for p,_,c,v in kept):continue
        kept.append((q,score,cls,view))
    d=np.asarray([list(q)+[s] for q,s,_,_ in kept],np.float32).reshape(-1,5)
    cls=np.asarray([c for _,_,c,_ in kept],np.int64)
    return d,cls,[v for _,_,_,v in kept]


def fuse_with_gate(rows, stats=None):
    kept=[]
    skipped=called=0
    for q,score,cls,view in sorted(rows,key=lambda z:(-z[1],z[3])):
        qx1,qy1,qx2,qy2=map(float,q)
        for p,_,c,v,px1,py1,px2,py2 in kept:
            if view==v:
                if cls==c: continue
                threshold=.85
            else:
                threshold=.45 if cls==c else .75
            # Finite xyxy boxes with zero intersection have IoU exactly zero.
            if qx2<=px1 or px2<=qx1 or qy2<=py1 or py2<=qy1:
                skipped+=1
                continue
            called+=1
            if iou(q,p)>=threshold: break
        else:
            kept.append((q,score,cls,view,qx1,qy1,qx2,qy2))
    d=np.asarray([list(z[0])+[z[1]] for z in kept],np.float32).reshape(-1,5)
    cls=np.asarray([z[2] for z in kept],np.int64)
    if stats is not None:
        stats["skipped_nonoverlap"]+=skipped
        stats["exact_iou"]+=called
    return d,cls,[z[3] for z in kept]

def select_anchor(pipe,active,reference_box):
    ref=np.asarray(reference_box,dtype=float)
    scores=sorted(((iou(ref,pipe.tracks[k][0]),int(k)) for k in active),reverse=True)
    details=[{'id':k,'iou':round(float(s),5)} for s,k in scores]
    if not scores or scores[0][0]<.30:
        return None,details,'no_overlap'
    if len(scores)>1 and scores[0][0]-scores[1][0]<.10:
        return None,details,'ambiguous'
    return scores[0][1],details,'selected'

class HostPipeline:
    def __init__(self,plan):
        self.pipe=SCMMPipeline()  # R1 outward-exit guard, 24 sampled-frame TTL
        self.sem=SemanticMemory(vehicle_ids=(0,1,2,3),mf_mode='adaptive')
        self.decision=EventDecision(fps=plan['fps'])
        self.schedules={c['frame']:c for c in plan['commands']}
        self.target_relink=None; self.template_events=[]
        if plan.get('template_relink'):
            from relink import Template
            self.target_relink=Template()
        self.auto_target_frame=plan.get('auto_target_frame')
        self.nodes={};self.edges=set();self.last_cmd=None;self.current_anchor=None
        self.coverage=Counter();self.events=Counter();self.transitions=[];self.commands=[];self.reacquisitions=[]
        self.gap=None;self.previous=None;self.stats=Counter()
    def step(self,index,source_n,d,cls,rgb,bgr=None,prof=None):
        p=self.pipe
        tr=p.step(d,cls,(W,H),rgb)
        s=p.last_scmm
        active=set(tr['active'])
        states,events,checks=self.decision.step(index,s['edges'],active)
        p.rels={k:(v,0,s['frame_index']) for k,v in states.items()}
        s['events']=events
        selection=None
        if index in self.schedules:
            c=self.schedules[index]
            self.gap=None
            if 'command' in c:
                self.sem.issue_command(c['command'])
                self.last_cmd=c['command']
                self.current_anchor=None
                selection=dict(frame=index,command=c['command'],status='command_issued')
            else:
                k,scores,reason=select_anchor(p,active,c['reference_box'])
                selection=dict(frame=index,reference_id=c['reference_id'],reference_box=c['reference_box'],assigned_id=k,candidates=scores,status=reason)
                if k is not None:selection['native_class']=int(p.tracks[k][1])
                self.current_anchor=selection
                self.sem.issue_command(f'ID {k}yi takibe al' if k is not None else None)
                self.last_cmd=f'ID {k}yi takibe al' if k is not None else 'Hedef secilemedi'
            self.commands.append(selection)
        elif self.auto_target_frame is not None and index>=self.auto_target_frame and self.last_cmd is None:
            eligible=[k for k in active if p.tracks[k][3]>=2 and int(p.tracks[k][1]) in CLASS_NAMES]
            if eligible:
                k=max(eligible,key=lambda k:(float(np.prod(p.tracks[k][0][2:]-p.tracks[k][0][:2])),-int(k)))
                self.sem.issue_command(f'ID {k}yi takibe al')
                self.last_cmd=f'ID {k}yi takibe al'
                selection=dict(frame=index,assigned_id=int(k),native_class=int(p.tracks[k][1]),status='auto_selected_largest_stable')
                self.commands.append(selection)
        rec=self.sem.step(rgb,source_n,p,{**tr,'events':events}); cmd=rec['command']
        if self.current_anchor is not None and self.current_anchor['assigned_id'] is None:
            cmd={'status':'selection_failed','target_id':None,'candidates':[]}
            rec['command']=cmd
        mf=rec['mf_event']
        self.nodes,self.edges=GraphDelta.apply(self.nodes,self.edges,mf['delta'])
        assert self.nodes=={n['id']:n['class_id'] for n in rec['nodes']}
        assert self.edges=={tuple(r['pair']) for r in rec['near_relations']}
        tracks={str(k):p.tracks[k][0].tolist() for k in sorted(active)}
        classes={str(k):int(p.tracks[k][1]) for k in sorted(active)}
        if self.target_relink is not None:
            from contextlib import nullcontext
            with (prof.stage('target_template') if prof is not None else nullcontext()):
                rel=self.target_relink
                if selection is not None:rel.reset(selection.get('assigned_id'))
                observed=rel.run(index,bgr,tracks,classes)
                if rel.id is not None:
                    cmd=dict(cmd,status='tracking' if observed is not None else 'target_not_visible',
                             target_id=int(observed if observed is not None else rel.native),
                             persistent_target_id=int(rel.id))
                    if rel.event and rel.event['sample']==index:
                        self.template_events.append(dict(rel.event))
                        cmd['template_event']=rel.event
        st=(cmd['status'],cmd.get('persistent_target_id',cmd['target_id']))
        if st!=self.previous and st[0]!='not_requested':
            self.transitions.append([index,*st])
        if st[0]=='target_not_visible' and st[1] is not None and self.gap is None:
            self.gap=(index,st[1])
        if st[0]=='tracking' and self.gap and self.gap[1]==st[1]:
            self.reacquisitions.append([self.gap[0],index,st[1]]);self.gap=None
        self.previous=st
        self.coverage[st[0]]+=1;self.events.update(e[2] for e in events)
        self.stats.update(detections=len(d),active=len(active),pair_checks=len(checks),appearance_refresh=len(mf['refresh']))
        if st[0]=='tracking':assert str(cmd['target_id']) in tracks
        return dict(i=index,source_frame=source_n,cmd=cmd,command_text=self.last_cmd,command_issued=selection,
                    tracks=tracks,classes=classes,
                    refresh=len(mf['refresh']),checks=len(checks),wait=sum(z['action'].startswith('wait') for z in checks),
                    events=events,decision=checks,mf=mf,scmm=s,near_relations=rec['near_relations'],nodes=rec['nodes'])
    def summary(self):
        return dict(coverage=dict(self.coverage),commands=self.commands,reacquisitions=self.reacquisitions,
                    transitions=self.transitions,relation_events=dict(self.events),totals=dict(self.stats),
                    scmm_counters=dict(self.pipe.state.counts),canonical_ids=self.pipe.next_id,delta_errors=0,
                    spatial_skipped_short=getattr(self.pipe.base.memory,"spatial_skipped",0),
                    spatial_skipped_recovery=getattr(self.pipe.state,"spatial_skipped",0))

def open_capture(cv2,p):
    cap=cv2.VideoCapture(str(p))
    if cap.isOpened():return cap
    cap.release()
    # MP4 fallback, not the original bare-H264 GStreamer route.
    cap=cv2.VideoCapture(f'filesrc location="{p}" ! qtdemux ! h264parse ! decodebin ! videoconvert ! video/x-raw,format=BGR ! appsink sync=false',cv2.CAP_GSTREAMER)
    if not cap.isOpened():raise RuntimeError('VIDEO_OPEN_FAIL')
    return cap

def open_writer(cv2,out,fps,w,h):
    for ext,codec in [('mp4','mp4v'),('avi','MJPG')]:
        p=out/f'overlay.{ext}'
        wr=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*codec),fps,(w,h))
        if wr.isOpened():return wr,p
        wr.release()
        if p.exists():p.unlink()
    raise RuntimeError('VIDEO_WRITER_FAIL (retry --headless and render on PC)')

from split_view import render

def prepare_views(cv2, im, mode, dtype, prof, *, fast_chw=False):
    h,w=im.shape[:2]
    for box in views_for(w,h,mode):
        l,top,r,b=box
        with prof.stage('preprocess'):
            crop=im[top:b,l:r]; ch,cw=crop.shape[:2];scale=416/max(cw,ch)
            uw,uh=max(1,round(cw*scale)),max(1,round(ch*scale))
            if fast_chw:
                x=prep_chw(cv2,crop,uw,uh,dtype)
            else:
                frame=np.full((416,416,3),114,np.uint8)
                frame[:uh,:uw]=cv2.resize(crop,(uw,uh),interpolation=cv2.INTER_LINEAR)  # BGR contract used by VD02 UINT8
                x=np.ascontiguousarray(frame.transpose(2,0,1)[None],dtype=dtype)
        yield box,uw,uh,x

def source_packets(cv2, cap, plan, args, dtype, prof):
    for source_n in range((plan['frames']-1)*plan['sample_stride']+1):
        selected=source_n%plan['sample_stride']==0
        if args.decode_mode=='grab' and not selected:
            with prof.stage('decode_skip'):ok=cap.grab()
            if not ok:raise RuntimeError(f'INCOMPLETE_VIDEO at source frame {source_n}')
            continue
        with prof.stage('decode'):ok,im=cap.read()
        if not ok:raise RuntimeError(f'INCOMPLETE_VIDEO at source frame {source_n}')
        if not selected:continue
        if im.shape[:2]!=(plan['source_height'],plan['source_width']):raise RuntimeError(f'Unexpected source dimensions {im.shape}')
        # In serial mode preserve interleaving of preprocessing with inference.
        crops=prepare_views(cv2,im,args.views,dtype,prof,fast_chw=getattr(args,"qw_prep",False))
        if args.io_mode!='serial':
            crops=list(crops)  # independent ndarray per view; never mutate after handoff
        yield source_n,im,crops



def track_ab_input(d, cls):
    # Collapse car/van only in the experimental association input.
    # Native detector arrays and labels remain untouched in the native log.
    group = np.where(cls == 1, 0, cls)
    kept = []
    for i in np.argsort(-d[:, 4], kind='stable'):
        a = d[i, :4]
        aw = a[2:] - a[:2]
        dupe = False
        for j in kept:
            if group[i] != group[j]:
                continue
            b = d[j, :4]
            bw = b[2:] - b[:2]
            if iou(a, b) < .50:
                continue
            if np.max(np.maximum(aw / bw, bw / aw)) > 1.65:
                continue
            if np.max(np.abs((a[:2] + a[2:]) * .5 - (b[:2] + b[2:]) * .5) / np.maximum(aw, bw)) > .29:
                continue
            dupe = True
            break
        if not dupe:
            kept.append(i)
    return d[kept], group[kept]


def track_ab_input_fast(d,cls):
    group=np.where(cls==1,0,cls)
    kept=[]
    coords=d[:,:4].tolist()
    for i in np.argsort(-d[:,4],kind="stable"):
        a=d[i,:4];aw=a[2:]-a[:2]
        x1,y1,x2,y2=coords[i]
        for j in kept:
            if group[i]!=group[j]:continue
            u1,v1,u2,v2=coords[j]
            if x2<=u1 or u2<=x1 or y2<=v1 or v2<=y1:continue
            b=d[j,:4]
            if iou(a,b)<.50:continue
            bw=b[2:]-b[:2]
            if np.max(np.maximum(aw/bw,bw/aw))>1.65:continue
            if np.max(np.abs((a[:2]+a[2:])*.5-(b[:2]+b[2:])*.5)/np.maximum(aw,bw))>.29:continue
            break
        else:kept.append(i)
    return d[kept],group[kept]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--e30-dedup',action='store_true')
    ap.add_argument('--tree-demo',action='store_true',help='Embedded Marek clip early second command')
    ap.add_argument('--template-relink',action='store_true',help='Opt-in observed target relink for tree-demo')
    ap.add_argument('--qw-prep',action='store_true')
    ap.add_argument('--qw-map',action='store_true')
    ap.add_argument('--qw-fusion',action='store_true')
    ap.add_argument('--qw-scmm',action='store_true')
    ap.add_argument("--native-geom",default=None,help="explicit path to locally compiled geometry shared library")
    ap.add_argument("--native-geom-recovery",action="store_true",help="optional experimental SCMM gate (off by default)")
    ap.add_argument('--views',choices=['single','three'],default='three')
    ap.add_argument('--decode-mode',choices=['read','grab'],default='read')
    ap.add_argument('--neighbors',action='store_true',help='Optional CPU target-relative 2D neighbor labels')
    ap.add_argument('--neighbor-class-ids',default='0,1,2,3',help='VD02 labels 0 car, 1 van, 2 truck, 3 bus')
    ap.add_argument('--road-axis-deg',type=float,default=0.,help='Image-plane road tilt for this clip, degrees from upward')
    ap.add_argument('--headless',action='store_true')
    ap.add_argument('--io-mode',choices=['serial','prefetch','pipeline'],default='serial')
    ap.add_argument('--queue-depth',type=int,default=2)
    ap.add_argument('--opencv-threads',type=int,default=None,help='Optional diagnostic; default preserves OpenCV settings')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--root',type=Path,required=True,help='Unpacked Colab VD02 model package')
    ap.add_argument('--video',type=Path,help='Custom MP4; embedded Marek clip if omitted')
    ap.add_argument('--stride',type=int,default=4)
    ap.add_argument('--frames',type=int,help='Optional processed-frame limit')
    ap.add_argument('--score',type=float,default=.15)
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--command',help='ID or supported color command')
    group.add_argument('--auto-target',action='store_true',help='Select largest actual stable track once')
    ap.add_argument('--command-frame',type=int,default=7)
    ap.add_argument('--spatial-gate',choices=('on','off'),default='on')
    ap.add_argument('--fusion-gate', choices=('on','off'), default='on')
    ap.add_argument('--box-batch',choices=('on','off'),default='on')
    ap.add_argument('--geometry-cache',choices=('on','off'),default='on')
    ap.add_argument('--infer-mode', choices=('serial','dual'), default='serial')
    args=ap.parse_args()
    if args.template_relink and not args.tree_demo:ap.error('--template-relink requires --tree-demo')
    if args.tree_demo and (args.video or args.command or args.auto_target or args.stride!=4 or not args.e30_dedup):
        ap.error('--tree-demo requires embedded E30 video, stride 4, and --e30-dedup')
    if args.infer_mode=='dual' and (args.views!='three' or args.io_mode=='serial'):
        ap.error('dual requires --views three and pipeline/prefetch')
    if args.qw_map and args.box_batch!='on':ap.error('--qw-map requires --box-batch on')
    if args.qw_fusion and args.fusion_gate!='on':ap.error('--qw-fusion requires --fusion-gate on')
    if args.qw_scmm and args.native_geom_recovery:ap.error('--qw-scmm and native recovery are separate alternatives')
    from functools import partial
    map_view=(partial(mapped_batch,fast_mask=True) if args.qw_map else
              mapped_batch if args.box_batch=='on' else mapped)
    fuse_gate=fuse_scalar if args.qw_fusion else fuse_with_gate
    filter_tracks=track_ab_input_fast if args.box_batch=='on' else track_ab_input
    if args.e30_dedup:
        from e30_track_dedup import track_e30_input
        filter_tracks=track_e30_input
        if args.box_batch!='on':ap.error('--e30-dedup requires --box-batch on')
    print('BOX_BATCH',args.box_batch,flush=True)
    fusion_counts=Counter()
    print('FUSION_GATE',args.fusion_gate,flush=True)
    if not args.headless:
        ap.error('This A/B build requires --headless (car/van association grouping only).')
    print('TRACK_AB ON: car/van identity group + guarded IoU 0.50', flush=True)
    import cv2,onnxruntime as ort
    if not 1<=args.queue_depth<=8:ap.error('--queue-depth must be 1..8')
    if args.opencv_threads is not None:
        if args.opencv_threads<1:ap.error('--opencv-threads must be positive')
        cv2.setNumThreads(args.opencv_threads)
    out=args.output.resolve();out.mkdir(parents=False,exist_ok=True)
    if args.stride<1 or args.command_frame<0 or not .01<=args.score<=1:ap.error('Invalid stride, command frame or score')
    if args.frames is not None and args.frames<1:ap.error('--frames must be positive')
    video=(args.video or HERE/'marek_source.mp4').resolve()
    if not video.is_file():raise FileNotFoundError(video)
    original=json.loads((HERE/'plan.json').read_text())
    source_hash=sha(video)
    embedded=args.video is None
    if embedded and source_hash!=original['source_sha256']:raise RuntimeError('SOURCE_HASH_MISMATCH')
    model=args.root/'model'/MODEL_NAME; artifacts=args.root/'artifacts'
    if not model.is_file() or not artifacts.is_dir():raise RuntimeError('VD02_MODEL_OR_ARTIFACTS_MISSING')
    if not list(artifacts.glob('*tidl_net.bin')) or not list(artifacts.glob('*tidl_io_*.bin')):raise RuntimeError('TIDL_ARTIFACTS_MISSING')
    bundle_meta=args.root/'manifest.json'
    if not bundle_meta.is_file():raise RuntimeError('VD02_PACKAGE_MANIFEST_MISSING')
    bm=json.loads(bundle_meta.read_text())
    if args.e30_dedup:
        if bm.get('epoch')!=30 or sha(model)!='17c3485cc5d9271e8baa2d3e1c0e8086f9ff829708a593b58e8326d6d5ec4df1':
            ap.error('--e30-dedup only for the verified E30 AM67A model')
        print('E30_DEDUP ON: same group, IoU>=0.36, center/size guards',flush=True)
    if bm.get('device')!='AM67A' or bm.get('input_shape')!=[1,3,416,416] or bm.get('labels')!={'0':'car','1':'van','2':'truck','3':'bus'}:
        raise RuntimeError('VD02_PACKAGE_CONTRACT_MISMATCH')
    if bm.get('calibration_frames',0)<1:raise RuntimeError('Missing calibration metadata')
    if 'TIDLExecutionProvider' not in ort.get_available_providers():raise RuntimeError('TIDL_PROVIDER_NOT_AVAILABLE')
    def create_session(core=None):
        opt=ort.SessionOptions();opt.intra_op_num_threads=opt.inter_op_num_threads=1
        ep={'artifacts_folder':str(artifacts),'debug_level':0}
        if core is not None:
            ep['core_number']=str(core)
            print('SESSION_REQUEST core',core,flush=True)
        ss=ort.InferenceSession(str(model),sess_options=opt,providers=['TIDLExecutionProvider','CPUExecutionProvider'],
                               provider_options=[ep,{}])
        ss.disable_fallback()
        if ss.get_providers()[0]!='TIDLExecutionProvider':raise RuntimeError('TIDL_SESSION_NOT_ACTIVE')
        return ss
    if args.infer_mode=='dual':
        from dual_c7x import DualC7x
        sess=DualC7x(create_session)
    else:
        sess=create_session()
    print('INFER_MODE',args.infer_mode,flush=True)
    inp=sess.get_inputs()[0]
    if list(inp.shape)!=[1,3,416,416]:raise RuntimeError(f'Unexpected input {inp.shape}')
    if inp.name!='inputNet_IN' or inp.type!='tensor(uint8)':raise RuntimeError(f'VD02 expected inputNet_IN uint8, got {inp.name} {inp.type}')
    expected={'dets','labels'}
    if not expected.issubset({x.name for x in sess.get_outputs()}):raise RuntimeError('Missing named dets/labels outputs')
    dtype=np.uint8
    print('MODEL_READY',model,inp.shape,inp.type,sess.get_providers(),flush=True)
    cap=open_capture(cv2,video)
    fps=cap.get(cv2.CAP_PROP_FPS)
    sw=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));sh=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps<=0 or sw<=0 or sh<=0 or total<=0:raise RuntimeError('Video must have valid FPS, size and frame count')
    if embedded:
        fps=float(original['source_fps'])
        total=int(original['source_frames'])
    stride=args.stride
    n=(total-1)//stride+1
    if args.frames is not None:n=min(n,args.frames)
    commands=[]
    if args.command:commands=[dict(frame=args.command_frame,command=args.command)]
    elif embedded and not args.auto_target and stride==original['sample_stride']:commands=original['commands']
    plan=dict(source_sha256=source_hash,source_width=sw,source_height=sh,source_fps=fps,
              source_frames=total,sample_stride=stride,frames=n,fps=fps/stride,commands=commands)
    if args.tree_demo:
        from tree_demo import early_commands
        plan['commands']=early_commands(commands)
        plan['template_relink']=args.template_relink
    if args.auto_target:plan['auto_target_frame']=args.command_frame
    if not commands and not args.auto_target:print('NOTE: no target command scheduled; class boxes only. Use --command or --auto-target.',flush=True)
    writer=None;overlay=None;prefetch=None;sink=None
    prof=Profiler();host=HostPipeline(plan);frames=0;calls=0
    host.pipe.stage_prof=host.pipe.base.stage_prof=prof
    host.pipe.state.qw_class_bucket=args.qw_scmm
    if args.native_geom:
        from native_geom import Geometry
        host.pipe.base.memory.native_geometry=Geometry(args.native_geom)
        if args.native_geom_recovery:
            host.pipe.state.native_geometry=host.pipe.base.memory.native_geometry
    host.pipe.base.relations.geometry_cache=(args.geometry_cache=="on")
    print("GEOMETRY_CACHE",args.geometry_cache,flush=True)
    host.pipe.base.memory.spatial_gate=host.pipe.state.spatial_gate=(args.spatial_gate=="on")
    print("SPATIAL_GATE",args.spatial_gate,flush=True)
    graph=None; neighborhood=[];allowed=None
    if args.neighbors:
        from neighbors import Neighborhood
        try: allowed=set(map(int,args.neighbor_class_ids.split(',')))
        except ValueError: ap.error('--neighbor-class-ids expects comma-separated integers')
        if not allowed or min(allowed)<0 or not -180<=args.road_axis_deg<=180:ap.error('Invalid neighbor vehicle IDs or road axis')
        graph=Neighborhood(args.road_axis_deg)
    start=time.perf_counter()
    try:
        if not args.headless:
            writer,overlay=open_writer(cv2,out,plan['fps'],1280,720)
        def output_frame(im,rec):
            with prof.stage('overlay'):vis=render(cv2,im,rec,(1280,720),source_fps=plan['source_fps'])
            with prof.stage('encode'):writer.write(vis)
        if writer is not None and args.io_mode=='pipeline':
            sink=AsyncSink(output_frame,args.queue_depth)
        packet_stream=source_packets(cv2,cap,plan,args,dtype,prof)
        if args.io_mode!='serial':
            prefetch=Prefetch(packet_stream,args.queue_depth)
            packet_stream=prefetch
        packets=iter(packet_stream)
        with (out/'trace.jsonl').open('x') as trace,(out/'native_detections.jsonl').open('x') as rawlog:
            while True:
                try:
                    if prefetch is None:
                        source_n,im,crops=next(packets)
                    else:
                        with prof.stage('input_queue_wait'):
                            source_n,im,crops=next(packets)
                except StopIteration:break
                h,w=im.shape[:2]; allrows=[];native=[]
                t=time.perf_counter()
                wave=None
                if args.infer_mode=='dual':
                    with prof.stage('tidl_dual_frame'):
                        wave=sess.run_three(inp.name,crops)
                for v,(box,uw,uh,x) in enumerate(crops):
                    if wave is None:
                        with prof.stage('tidl_run'):
                            outputs=sess.run(['dets','labels'],{inp.name:x})
                    else:
                        outputs=wave[v]
                    calls+=1
                    with prof.stage('decode_native'):
                        d,c=decoded(outputs)
                        if len(d)!=200:raise RuntimeError(f'Native det capacity expected 200, got {len(d)}')
                        valid=(d[:,4]>=args.score)&(c>=0)
                        if np.any(~np.isin(c[valid],[0,1,2,3])):raise RuntimeError('Non-VD02 class label in native outputs')
                        native.append(dict(view=list(box),boxes_scores=d.tolist(),labels=c.tolist()))
                        allrows.extend(map_view(d,c,box,uw,uh,w,h,v,args.score))
                with prof.stage('view_fusion'):
                    d,cls,kept_views=(fuse_gate(allrows,fusion_counts) if args.fusion_gate=='on' else fuse(allrows))
                    rawlog.write(json.dumps(dict(i=frames,source_frame=source_n,views=native,fused_boxes=d.tolist(),labels=cls.tolist(),kept_views=kept_views),allow_nan=False,separators=(',',':'))+'\n')
                with prof.stage('track_ab_filter'):
                    td, tc = filter_tracks(d, cls)
                with prof.stage('scmm_mf_decision'):
                    bgr=cv2.resize(im,(W,H))
                    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                    rec=host.step(frames,source_n,td,tc,rgb,bgr,prof)
                neighbors=[]
                if graph is not None:
                    with prof.stage('target_neighbors'):
                        cmd=rec['cmd']
                        target=str(cmd['target_id']) if cmd['status']=='tracking' and cmd['target_id'] is not None else None
                        neighbors=graph.step(frames,target,rec['tracks'],rec['classes'],allowed)
                    neighborhood.append(dict(i=frames,target=target,neighbors=neighbors))
                rec['boxes']=d.tolist()
                rec['neighbors']=neighbors
                rec['frame_compute_ms']=(time.perf_counter()-t)*1000
                with prof.stage('trace_serialize'):trace.write(json.dumps(rec,allow_nan=False,separators=(',',':'))+'\n')
                if sink is not None:
                    # output worker reads only im + scalar/JSON-safe Python records.
                    render_rec={'i':rec['i'],'source_frame':rec['source_frame'],'cmd':dict(rec['cmd']),'command_text':rec['command_text'],'tracks':{k:list(b) for k,b in rec['tracks'].items()},'classes':dict(rec['classes']),'nodes':list(rec['nodes'])}
                    if graph is not None:render_rec['neighbors']=neighbors
                    with prof.stage('output_queue_wait'):sink.submit(im,render_rec)
                elif writer is not None:
                    output_frame(im,{**rec,'neighbors':neighbors} if graph is not None else rec)
                frames+=1
                if rec['command_issued']:print('COMMAND',json.dumps(rec['command_issued'],separators=(',',':')),flush=True)
                if frames%20==0:print('PROGRESS',frames,'/',plan['frames'],'detections',len(d),'tracks',len(rec['tracks']),rec['cmd']['status'],flush=True)
        if sink is not None:
            with prof.stage('output_drain'):sink.finish()
    finally:
        if prefetch is not None:prefetch.close()
        if sink is not None and sink.thread.is_alive():sink.abort()
        cap.release()
        if writer is not None:writer.release()
        if args.infer_mode=='dual':sess.close()
    loop_seconds=time.perf_counter()-start
    if frames!=plan['frames']:raise RuntimeError(f'INCOMPLETE {frames}/{plan["frames"]}')
    profile=prof.report(frames,loop_seconds)
    profile['quick_wins']={k:getattr(args,'qw_'+k) for k in ('prep','map','fusion','scmm')}
    native_geometry=getattr(host.pipe.base.memory,'native_geometry',None)
    profile['cpp_short_association']=None if native_geometry is None else {
        'calls':native_geometry.short_calls,'fallbacks':native_geometry.fallbacks}
    profile.update(io_mode=args.io_mode,decode_mode=args.decode_mode,queue_depth=args.queue_depth,opencv_threads=cv2.getNumThreads(),timing_note='Stage durations may overlap; use loop_seconds for throughput. frame_compute_ms excludes prefetched preprocessing and is NOT comparable across modes.')
    overlay_frames=None
    if overlay is not None:
        check=cv2.VideoCapture(str(overlay))
        if not check.isOpened():raise RuntimeError('OVERLAY_REOPEN_FAIL')
        try:
            overlay_frames=0
            while True:
                ok,_=check.read()
                if not ok:break
                overlay_frames+=1
        finally:check.release()
        if overlay_frames!=frames:raise RuntimeError(f'OVERLAY_FRAME_MISMATCH {overlay_frames}/{frames}')
    summary=host.summary()
    summary["infer_mode"]=args.infer_mode
    summary["e30_dedup"]=args.e30_dedup
    if args.tree_demo:
        summary.update(tree_demo=True,template_relink=args.template_relink,template_events=host.template_events)
        if host.target_relink is not None:summary['template_stats']=host.target_relink.stats
    summary["geometry_cache"]=args.geometry_cache
    summary.update(fusion_gate=args.fusion_gate,fusion_counts=dict(fusion_counts),box_batch=args.box_batch);summary.update(frames=frames,fps=plan['fps'],views=args.views,decode_mode=args.decode_mode,io_mode=args.io_mode,tidl_calls=calls,scope='Fresh TIDL EP execution; offload must be verified against board startup log. No independent GT.',overlay=overlay.name if overlay else None,overlay_frames_verified=overlay_frames)
    manifest={'infer_mode':args.infer_mode,'source_sha256':sha(video),'model':str(model),'model_sha256':sha(model),'artifacts':{str(p.relative_to(artifacts)):sha(p) for p in sorted(artifacts.rglob('*')) if p.is_file() and p.suffix in ('.bin','.txt')},'providers':sess.get_providers(),'onnxruntime':ort.__version__,'native_sha256':sha(out/'native_detections.jsonl'),'trace_sha256':sha(out/'trace.jsonl'),'views':args.views,'decode_mode':args.decode_mode,'io_mode':args.io_mode,'queue_depth':args.queue_depth,'opencv_threads':cv2.getNumThreads(),'source_rendition':f'{sw}x{sh} supplied video','source_frames':frames,'source_stride':plan['sample_stride'],'source_fps':plan['source_fps'],'scmm_canvas':[W,H],'scmm_exit_guard':'outward_center_v1','command_scope':'embedded spatial anchors, explicit command or actual largest stable tracked object; no copied detections','class_names':CLASS_NAMES,'bundle_manifest':bm,'score_threshold':args.score,'same_view_cross_class_iou':.85,'source_path':str(video)}
    manifest["e30_dedup"]=args.e30_dedup
    if args.tree_demo:manifest.update(tree_demo=True,template_relink=args.template_relink)
    if graph is not None:
        p=out/'neighbors.jsonl'
        with p.open('x',encoding='utf-8') as f:
            for row in neighborhood:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
        manifest.update(neighbors_version='image-plane-v1',neighbors_sha256=sha(p),neighbors_classes=sorted(allowed),road_axis_deg=args.road_axis_deg)
        summary['neighbors']={'frames_with_target':sum(r['target'] is not None for r in neighborhood),'frames_with_neighbors':sum(bool(r['neighbors']) for r in neighborhood),'labels':len([x for r in neighborhood for x in r['neighbors']])}
    for name,obj in [('summary',summary),('manifest',manifest),('profile',profile)]:
        (out/f'{name}.json').write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    print('SYSTEM_OK frames',frames,'TIDL_CALLS',calls,flush=True)
    print('SUMMARY',json.dumps(summary,ensure_ascii=False),flush=True)
    print('PROFILE',json.dumps(profile),flush=True)

if __name__=='__main__':main()
