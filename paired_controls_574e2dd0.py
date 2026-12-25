"""Paired BANKING77 SFT controls. Execute as a module at the original project root."""
from pathlib import Path
import fcntl, hashlib, json, math, os, shutil, subprocess, sys, time
from datetime import datetime
from audit import audit, load, require

OUT=Path('next_stage')
RUNS=OUT/'runs'
LOGS=OUT/'logs'
MODEL='models/Qwen3-1.7B'
SEEDS={101:17,102:29,103:43}
ROOT=Path('/root/autodl-tmp/banking77')
MEMBERS='9d1f70547ef0ccd58e8fd349808652ad71c60c1f6de14843761562d20f8a2b9f'

def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')
    tmp.replace(p)

def mark(tag,phase,**extra):
    row=dict(time=datetime.now().astimezone().isoformat(timespec='seconds'),pid=os.getpid(),phase=phase,**extra)
    write(OUT/(tag+'.json'),row)
    print(json.dumps(row),flush=True)

def controls():
    return [dict(run=f'1.7B_S{g}_{g}{num}_s{seed}',group='S'+g,seed=seed,book=f'{g}{num}',objective='SFT')
            for seed,num in SEEDS.items() for g in ['R','D']]

def options(row):
    return dict(model=MODEL,mode='train',out=str(RUNS/row['run']),objective=row['objective'],
        book=row['book'],seed=row['seed'],micro=4,eval_batch=4,effective=32,epochs=2,lr=0.0001,limit=0,checkpoint=False)

def allowed():
    require(not any(p.exists() for p in (Path('PAUSE'),OUT/'STOP')),'paused by user')

def identity():
    allowed()
    require(Path.cwd()==ROOT and digest('results18/members.json')==MEMBERS,'wrong root or archive')
    checks=load(Path('results18/members.json'))
    for item in ('run.py','decision.py','adapters.py','audit.py','dev_generation.py','data/train.csv',
                 'data/split.csv','data/summary.json','data/codebooks.json','data/pilot.json'):
        require(digest(item)==checks[item],item+' changed')
    require(digest('autofinish18.py')=='913f7d56f843c49c186945a79a49787c402058f8f9424c51ed803847450dd4ee','checker changed')
    require(shutil.disk_usage('.').free>7*1024**3,'insufficient disk space')

def check(row):
    import autofinish18 as a
    d=RUNS/row['run']
    books,names,dev=a.dataset()
    args,man=a.config(d)
    require(args==options(row) and man['label_by_code']==sorted(names,key=books[row['book']].get),'configuration changed')
    done=load(d/'done.json')
    selected=load(d/'selection.json')
    require(done['steps']==530 and done['best_epoch']==selected['epoch'] and done['best_score']==selected['value'],'bad checkpoint')
    events=[json.loads(s) for s in (d/'events.jsonl').read_text().splitlines()]
    steps=[e for e in events if e['event']=='step']
    require(any(e['event']=='train_start' and e['n_train']==8463 and e['n_dev']==770 for e in events)
            and events[-1]['event']=='done' and steps[-1]['step']==530 and
            all(math.isfinite(s['loss']) and math.isfinite(s['grad_norm']) for s in steps),'incomplete training')
    a.check_adapter(d)
    scores,_=audit(d,dev,names)
    return dict(**row,best_epoch=selected['epoch'],accuracy=scores['tree']['accuracy'],macro_f1=scores['tree']['macro_f1'],
                seconds=done['training_wall_s'],sha256=digest(d/'best/adapter_model.safetensors'))

def execute(cmd,log):
    with log.open('x') as f:
        subprocess.run([sys.executable,'-B','-u',*cmd],stdout=f,stderr=subprocess.STDOUT,check=True)

def main():
    identity()
    with open('runs/gpu.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip(),'GPU busy')
        RUNS.mkdir(exist_ok=True)
        LOGS.mkdir(exist_ok=True)
        rows=controls()
        mark('controls','preflight',count=len(rows))
        import launch
        launch.event=lambda action,**kw:mark('controls',action,**kw)
        launch.verify(Path(MODEL))
        done=[]
        for row in rows:
            allowed()
            tag=row['run']
            if not (RUNS/tag/'done.json').is_file():
                require(not (RUNS/tag).exists(),'incomplete run '+tag)
                mark('controls','training',run=tag,finished=len(done),total=len(rows))
                execute(['run.py','--mode','train','--out',str(RUNS/tag),'--objective','SFT',
                         '--book',row['book'],'--seed',str(row['seed'])],LOGS/(tag+'.log'))
            done.append(check(row))
            write(OUT/'verified_controls.json',done)
            mark('controls','verified_run',run=tag,finished=len(done),macro_f1=done[-1]['macro_f1'])
        mark('controls','complete',finished=len(done))

if __name__=='__main__':
    try:main()
    except Exception as e:
        mark('controls','error',error=str(e)[:500])
        raise
