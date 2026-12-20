"""Offline render from the actual captured track trace only; no detector or fake IDs."""
import argparse,json
from pathlib import Path
from vd02_o1 import HERE,open_capture,sha
from split_view import render
from verify_vd02 import verify

def main():
    import cv2
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--video',type=Path);a=p.parse_args()
    d=a.capture;video=a.video or HERE/'marek_source.mp4'
    m=json.loads((d/'manifest.json').read_text())
    if not verify(d,write_evidence=False)['full_offload_verified']:raise ValueError('Board full-offload evidence not verified')
    if sha(video)!=m['source_sha256']:raise ValueError('Source video differs from board capture')
    if a.output.exists() or a.output.suffix.lower()!='.mp4':raise ValueError('Supply new mp4 output')
    s=json.loads((d/'summary.json').read_text());cap=open_capture(cv2,video)
    w=cv2.VideoWriter(str(a.output),cv2.VideoWriter_fourcc(*'mp4v'),s['fps'],(1280,720))
    pos=-1;n=0;fps=m['source_fps']
    try:
        if not w.isOpened():raise RuntimeError('MP4 writer could not open')
        with (d/'trace.jsonl').open() as f:
            for row in map(json.loads,f):
                while pos+1<row['source_frame']:
                    if not cap.grab():raise RuntimeError('Source ended early')
                    pos+=1
                ok,im=cap.read();pos+=1
                if not ok or pos!=row['source_frame']:raise RuntimeError('Video/trace mismatch')
                w.write(render(cv2,im,row,source_fps=fps));n+=1
    except BaseException:
        w.release();a.output.unlink(missing_ok=True);raise
    finally:w.release();cap.release()
    c=cv2.VideoCapture(str(a.output));seen=0
    try:
        while c.grab():seen+=1
    finally:c.release()
    if seen!=n or n!=s['frames']:
        a.output.unlink(missing_ok=True);raise RuntimeError('MP4 frame count mismatch')
    print('VIDEO_READY',a.output,seen)
if __name__=='__main__':main()
