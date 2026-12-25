"""Start only selected runs on a single GPU. No downloading, OS shutdown or use of test data."""
from pathlib import Path
from datetime import datetime
import argparse, csv, fcntl, hashlib, json, os, subprocess, sys, time

def event(action,**fields):
    row=dict(time=datetime.now().astimezone().isoformat(timespec='seconds'),event=action,**fields)
    print(json.dumps(row,ensure_ascii=False),flush=True)
    tmp=Path('runs')/(args.tag+'.tmp')
    tmp.write_text(json.dumps(row,indent=2,ensure_ascii=False))
    tmp.replace(Path('runs')/(args.tag+'.json'))

def run(tag,options):
    path=Path('runs')/tag
    if path.exists():
        if not (path/'done.json').exists(): raise RuntimeError('Incomplete run. Inspect before reusing: '+str(path))
        old=json.loads((path/'manifest.json').read_text())['args']
        for k,v in options.items():
            if str(old[k.replace('-','_')])!=str(v): raise RuntimeError('Cannot reuse run, different '+k)
        event('already_done',run=tag)
        return
    if Path('PAUSE').exists() or time.monotonic()-start>=args.hours*3600:
        event('paused_before_next_run',run=tag)
        sys.exit(0)
    line=[sys.executable,'-u','run.py','--out',str(path)]
    for k,v in options.items(): line+=['--'+k,str(v)]
    if args.checkpoint:line+=['--checkpoint']
    event('starting',run=tag,command=line)
    with (Path('logs')/(tag+'.log')).open('a') as f:
        status=subprocess.call(line,stdout=f,stderr=subprocess.STDOUT)
    if status!=0 or not (path/'done.json').exists():
        raise RuntimeError(f'Run {tag} failed; inspect logs/{tag}.log, code {status}')
    event('finished',run=tag)

def verify(path):
    # Only local files referenced by the official ModelScope manifest are used.
    files=json.loads((path/'files.json').read_text())['Data']['Files']
    hash_map={item['Path']:item['Sha256'] for item in files}
    index=path/'model.safetensors.index.json'
    names=['config.json','generation_config.json','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt']
    if index.exists():
        names.append(index.name)
        names+=sorted(set(json.loads(index.read_text())['weight_map'].values()))
    else:names.append('model.safetensors')
    for name in names:
        if Path(name).name!=name:raise ValueError('unexpected path in manifest')
        h=hashlib.sha256()
        with (path/name).open('rb') as f:
            for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
        if h.hexdigest()!=hash_map[name]:raise RuntimeError(f'Checksum failed: {name}')
    event('verified',files=names)

def main():
    model='models/Qwen3-'+args.size
    path=Path(model)
    if args.wait:
        event('waiting_for_weights')
        deadline=time.monotonic()+args.wait
        while True:
            idx=path/'model.safetensors.index.json'
            needed=set(json.loads(idx.read_text())['weight_map'].values()) if idx.exists() else {'model.safetensors'}
            if all((path/k).is_file() for k in needed):break
            if time.monotonic()>deadline:raise RuntimeError('Weights unavailable. Check download logs.')
            time.sleep(5)
    verify(path)
    rows=list(csv.DictReader(open('run_matrix.csv',encoding='utf-8-sig')))
    rows=[r for r in rows if r['model']==args.size]
    if args.stage=='first':
        rows=[r for r in rows if r['train_seed']=='101' and r['tier']!='extra' and r['group']!='SC']
    elif args.stage=='main': rows=[r for r in rows if r['tier']!='extra']
    elif args.stage=='smoke': rows=[]
    common={'model':model,'micro':args.micro,'eval-batch':args.eval_batch}
    run(args.size+'_smoke'+args.suffix,dict(common,mode='smoke'))
    if args.stage!='smoke':
        run(args.size+'_B_dev'+args.suffix,dict(common,mode='base'))
        for r in rows:
            run(r['run_id']+args.suffix,dict(common,mode='train',seed=r['train_seed'],objective=r['objective'],
                                  book=r['codebook'],epochs=r['epochs'],effective=r['effective_batch']))
    event('queue_complete',training_runs=len(rows))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['smoke','first','main','all'],default='first')
    parser.add_argument('--size',choices=['1.7B','0.6B','4B'],default='1.7B')
    parser.add_argument('--micro',type=int,default=4)
    parser.add_argument('--eval-batch',type=int,default=4)
    parser.add_argument('--wait',type=int,default=0)
    parser.add_argument('--hours',type=float,default=4,help='Stop adding runs after this many hours; never interrupts a run')
    parser.add_argument('--suffix',default='',help='New suffix for a fresh set after changing a configuration')
    parser.add_argument('--checkpoint',action='store_true')
    parser.add_argument('--tag',default='queue')
    args=parser.parse_args()
    assert all('/' not in a and '..' not in a for a in (args.tag,args.suffix))
    Path('logs').mkdir(exist_ok=True)
    Path('runs').mkdir(exist_ok=True)
    lock=open('runs/gpu.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    start=time.monotonic()
    try:main()
    except Exception as e:
        event('failed',error=str(e))
        raise
