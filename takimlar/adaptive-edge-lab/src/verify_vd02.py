"""Verify saved capture and package stdout + real outputs. No non-stdlib dependencies."""
import argparse,hashlib,json,re
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

def sha(p):
    d=hashlib.sha256()
    with p.open('rb') as f:
        for v in iter(lambda:f.read(1<<20),b''):d.update(v)
    return d.hexdigest()

def verify(out, *, write_evidence=True):
    log=(out/'board.log').read_text(errors='replace')
    m=json.loads((out/'manifest.json').read_text())
    s=json.loads((out/'summary.json').read_text())
    assert m['providers'][0]=='TIDLExecutionProvider'
    assert s['frames']>0 and s['tidl_calls']==s['frames']*(3 if s['views']=='three' else 1)
    assert f"SYSTEM_OK frames {s['frames']}" in log
    assert m['trace_sha256']==sha(out/'trace.jsonl') and m['native_sha256']==sha(out/'native_detections.jsonl')
    n=0
    with (out/'trace.jsonl').open() as trace,(out/'native_detections.jsonl').open() as native:
        from itertools import zip_longest
        for i,(a,b) in enumerate(zip_longest(trace,native)):
            assert a and b
            x,y=json.loads(a),json.loads(b)
            assert x['i']==y['i']==i and x['source_frame']==y['source_frame']==i*m['source_stride']
            if x['cmd']['status']=='tracking':assert str(x['cmd']['target_id']) in x['tracks']
            assert len(y['views'])==(3 if s['views']=='three' else 1)
            n+=1
    assert n==s['frames']
    if m.get('neighbors_version'):
        ns=out/'neighbors.jsonl'
        assert m['neighbors_sha256']==sha(ns)
        rows=ns.read_text().splitlines()
        updates=0
        assert len(rows)==n
        with (out/'trace.jsonl').open() as tr:
            for k,(line,core) in enumerate(zip(rows,tr,strict=True)):
                r=json.loads(line);t=json.loads(core)
                cid=t['cmd']
                expected=str(cid['target_id']) if cid['status']=='tracking' and cid['target_id'] is not None else None
                assert r['i']==k and r['target']==expected
                if r['neighbors']:
                    assert expected in t['tracks']
                    assert all(x['id'] in t['tracks'] and x['id']!=expected and x['target']==expected
                               and t['classes'][x['id']] in m['neighbors_classes'] for x in r['neighbors'])
                    updates+=1
        assert updates==s['neighbors']['frames_with_neighbors']
    if s['overlay']:
        p=out/s['overlay']
        assert p.is_file() and p.stat().st_size>10000 and s['overlay_frames_verified']==s['frames']
    offload=[list(map(int,z)) for z in re.findall(r'Offloaded\s+Nodes\s*[-:=]\s*(\d+)\s*,?\s*Total\s+Nodes\s*[-:=]\s*(\d+)',log,re.I)]
    verified=bool(offload) and all(a==b and a>0 for a,b in offload)
    evidence={'frames_verified':n,'offload_log_pairs':offload,'full_offload_verified':verified,'status':'FULL_OFFLOAD_PASS' if verified else 'UNVERIFIED_OFFLOAD_CHECK_BOARD_LOG'}
    if write_evidence:(out/'verification.json').write_text(json.dumps(evidence,indent=2)+'\n')
    return evidence

def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('archive',type=Path);a=p.parse_args()
    evidence=verify(a.output)
    with ZipFile(a.archive,'x',ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(a.output.iterdir()):
            if f.is_file() and not f.is_symlink():z.write(f,f.name)
    print('CAPTURE_READY',a.archive,flush=True)
    print(json.dumps(evidence),flush=True)
    return 0 if evidence['full_offload_verified'] else 3
if __name__=='__main__':raise SystemExit(main())
