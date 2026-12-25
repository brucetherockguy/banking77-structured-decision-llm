"""Correct the epoch field in two original pilot summaries. Keep a byte-for-byte copy."""
import json, time, argparse, hashlib
from pathlib import Path

ORIGINAL='f90ac77546c88375d5c85663fc14156479266316a61bb2854b90a7b5450dc28e'
def repair(d):
    p=d/'done.json'
    raw=p.read_bytes()
    doc=json.loads(raw)
    selected=json.loads((d/'selection.json').read_text())
    man=json.loads((d/'manifest.json').read_text())
    if man['hashes']['run.py']!=ORIGINAL: return
    best=selected['epoch']
    if not isinstance(best,int) or not 1<=best<=man['args']['epochs']: raise ValueError('bad selection')
    if doc['best_score']!=selected['value']:raise ValueError('score does not match')
    if isinstance(doc['best_epoch'],int) and doc['best_epoch']==best:return
    if doc['best_epoch']!=doc['best_score']: raise ValueError('unexpected epoch')
    backup=d/'done.original.json'
    if not backup.exists():
        with backup.open('xb') as f:f.write(raw)
    if backup.read_bytes()!=raw:raise ValueError('incompatible backup')
    doc['best_epoch']=best
    tmp=d/'done.corrected.tmp'
    with tmp.open('x') as f:f.write(json.dumps(doc,indent=2,ensure_ascii=False)+'\n')
    if p.read_bytes()!=raw:raise RuntimeError('original changed')
    tmp.replace(p)
    print('Corrected', d, 'epoch',best,'score',doc['best_score'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--wait-seconds',type=int,default=0)
    a=ap.parse_args()
    deadline=time.monotonic()+a.wait_seconds
    for name in ('1.7B_smoke','1.7B_S_L_s101'):
        d=Path('runs')/name
        while not (d/'done.json').exists() and time.monotonic()<deadline:
            state=Path('runs/first.json')
            if state.exists() and json.loads(state.read_text())['event']=='failed':break
            time.sleep(5)
        if (d/'done.json').exists():repair(d)
        else:print('No completed run:',d)
