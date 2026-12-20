"""Separate video render; the FPS shown was measured without drawing."""
import importlib.util
import sys
from pathlib import Path
from split_view import label,FG,GREEN,BG,MUTED
import json

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('render_verified',here/'render-vd02.py')
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if len(sys.argv)!=3: raise SystemExit('Usage: python3 render-tree.py CAPTURE_DIR OUT.mp4')
root=Path(sys.argv[1])
summary=json.loads((root/'summary.json').read_text())
profile=json.loads((root/'profile.json').read_text())
if not summary.get('template_relink'):raise SystemExit('Expected the template ON capture')
# These figures and cues must also agree with the unedited session stdout.
def verify_labels(d, summary, profile):
    with (d/'board.log').open(encoding='utf-8',errors='replace') as f:
        records={'SUMMARY':[], 'PROFILE':[]}
        for line in f:
            prefix, _, payload=line.partition(' ')
            if prefix in records: records[prefix].append(json.loads(payload))
    for key,expected in (('SUMMARY',summary),('PROFILE',profile)):
        if records[key] != [expected]:
            raise ValueError(f'{key}: saved JSON differs from board.log')
    seen_commands=[]
    seen_relinks=[]
    with (d/'trace.jsonl').open(encoding='utf-8') as f:
        for row in map(json.loads,f):
            if row['command_issued'] is not None:
                seen_commands.append(row['command_issued'])
            e=row['cmd'].get('template_event')
            if e is not None:
                if row['i']!=e['sample'] or str(e['new_internal']) not in row['tracks']:
                    raise ValueError('Relink has no observed track on the stated sample')
                seen_relinks.append(e)
    if seen_commands!=summary['commands'] or seen_relinks!=summary['template_events']:
        raise ValueError('Commands/relinks differ from the per-frame trace')

verify_labels(root,summary,profile)
events={r['sample']:r for r in summary['template_events']}
commands={r['frame']:n for n,r in enumerate(summary['commands'],1)}
note=(-1,'')
original=mod.render

def draw(cv2,im,row,source_fps):
    global note
    i=row['i'];c=row['cmd']; stable=c.get('persistent_target_id')
    if i in commands:
        note=(i+13,f'PLANLI KOMUT {commands[i]}: HEDEF {stable} SECILDI' if stable is not None else f'PLANLI KOMUT {commands[i]}: HEDEF SECILEMEDI')
    if i in events:
        e=events[i]; note=(i+16,f'YENIDEN ESLESTI | IC IZ {e["old_internal"]} -> {e["new_internal"]}')
    frame=original(cv2,im,row,source_fps=source_fps)
    cv2.rectangle(frame,(222,13),(677,67),BG,-1)
    label(cv2,frame,'O1 KART TESTI  /  KAYITLI GIRDI',237,33,.51,GREEN)
    label(cv2,frame,f'{profile["loop_fps"]:.2f} FPS kart ortalamasi (cizim haric)',237,55,.45,MUTED)
    cv2.rectangle(frame,(22,674),(792,709),BG,-1)
    label(cv2,frame,note[1] if i<=note[0] else 'Hedef kutusu yalnizca takip kaydi varsa gosterilir.',35,695,.51,GREEN if i<=note[0] else MUTED)
    if c['status']=='target_not_visible':
        cv2.rectangle(frame,(833,527),(1256,573),BG,-1)
        label(cv2,frame,'HEDEF SISTEMDE YOK',835,560,.66,MUTED)
        cv2.rectangle(frame,(848,269),(1244,327),BG,-1)
        label(cv2,frame,'Hedefe ait takip kutusu yok',858,296,.60,MUTED)
    if stable is not None:
        cv2.rectangle(frame,(835,574),(1254,610),BG,-1)
        state=f'IC IZ {c["target_id"]}' if c['status']=='tracking' else 'SISTEMDE YOK'
        label(cv2,frame,f'KALICI HEDEF {stable}  |  {state}',850,598,.57,GREEN if c['status']=='tracking' else FG)
    cv2.rectangle(frame,(832,626),(1256,653),BG,-1)
    status_label=('TAKIP AKTIF' if c['status']=='tracking' else
                  'HEDEF SISTEMDE YOK' if c['status']=='target_not_visible'
                  else {'not_requested':'KOMUT BEKLENIYOR','selection_failed':'HEDEF SECILEMEDI'}.get(c['status'],c['status']))
    label(cv2,frame,status_label,835,641,.58,GREEN if c['status']=='tracking' else MUTED)
    return frame
mod.render=draw
mod.main()
