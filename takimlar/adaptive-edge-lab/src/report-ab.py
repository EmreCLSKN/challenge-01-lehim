import json,sys
from pathlib import Path
def read(d,name):return json.loads((d/(name+'.json')).read_text())
a,b=map(Path,sys.argv[1:])
ma,mb=[read(d,'manifest') for d in (a,b)]
sa,sb=[read(d,'summary') for d in (a,b)]
pa,pb=[read(d,'profile') for d in (a,b)]
assert sa['frames']==sb['frames']==330 and sa['tidl_calls']==sb['tidl_calls']==990
assert not sa['template_relink'] and sb['template_relink']
assert [x['frame'] for x in sa['commands']]==[7,120] and sa['commands']==sb['commands']
for key in ('model_sha256','source_sha256','native_sha256','artifacts'):
    if ma[key]!=mb[key]:raise SystemExit(f'AB_COMPARE_FAIL: {key} differs; inspect both captures')
assert all(read(d,'verification')['offload_log_pairs']==[[272,272]] for d in (a,b))
print('TREE_AB_RESULT',json.dumps(dict(off_fps=pa['loop_fps'],on_fps=pb['loop_fps'],
    off_tracked=sa['coverage'].get('tracking',0),on_tracked=sb['coverage'].get('tracking',0),
    relinks=sb['template_events'],template_ms=pb['stages']['target_template'],
    captures=[str(a)+'.zip',str(b)+'.zip']),ensure_ascii=False))
from shlex import quote
print('DRAW_COMMAND: cd '+quote(str(Path(__file__).resolve().parent))+' && python3 render-tree.py '+quote(str(b))+' '+quote(str(b)+'.mp4'))
