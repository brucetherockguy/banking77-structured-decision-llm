"""Single-use AutoDL supervisor for the BANKING77 Qwen3-1.7B 18-run matrix."""
import argparse, csv, fcntl, hashlib, json, math, os, shutil, subprocess, sys, time, traceback, zipfile
from datetime import datetime
from pathlib import Path
from audit import audit, load, metric, require

ROOT = Path('/root/autodl-tmp/banking77')
OUT = Path('results18')
RUNS = Path('runs')
FIRST = RUNS/'first.json'
MAIN = RUNS/'main18.json'
MODEL = 'models/Qwen3-1.7B'
SHA = {'run_matrix.csv':'35db48e3b4bb93a49b03b5a3f467d8f8f9385bf9992072ef167ccbea1f003acb',
 'launch.py':'bfd742b58bedfd6e528b91be089da055e53dd29d72a5f6f475172d6764d34730',
 'run.py':'94b376ad79fe273e16024cfafdcc8252d309f37070669756980414978b08d57e',
 'decision.py':'7579365839124312e6bdc80baef3b7637754bcdece001b4bd68908127da8b928',
 'audit.py':'1bd0f451c0c383b1d84a91aa0ef0db261cac6ad49d06e6e21760193283b779da',
 'adapters.py':'c188adb6870dd1cd945e2e12c24af79a4b699e4f39923b1acd23a3a29ee1ea01',
 '/usr/bin/shutdown':'0358e83eeeaf542aa98f64ba9e339c91df46f1e025892d52dba159f4fb1cf027'}
OLD='f90ac77546c88375d5c85663fc14156479266316a61bb2854b90a7b5450dc28e'
BASE='1.7B_B_dev'
SMOKE='1.7B_smoke'
ARCHIVE=OUT/'BANKING77-Qwen3-1.7B-18.zip'

def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write_json(path,obj):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def report(phase,**info):
    state=dict(time=datetime.now().astimezone().isoformat(timespec='seconds'),phase=phase,**info)
    write_json(OUT/'status.json',state)
    with (OUT/'history.jsonl').open('a') as f:
        print(json.dumps(state,ensure_ascii=False),file=f,flush=True)
    print(json.dumps(state,ensure_ascii=False),flush=True)

def can_proceed():
    require(not Path('PAUSE').exists() and not (OUT/'STOP').exists(),'PAUSE or STOP present')

def identity():
    require(Path.cwd()==ROOT and digest('/proc/sys/kernel/random/boot_id').startswith('7eee5dfd95a0815567'),
            'different work directory or boot')
    for path,h in SHA.items():require(digest(path)==h,'file changed: '+path)
    require(os.access('/usr/bin/shutdown',os.X_OK),'shutdown is unavailable')

def matrix():
    with open('run_matrix.csv',encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['model']=='1.7B' and r['tier']!='extra']
    expected={(str(seed),g) for seed in [101,102,103] for g in ['S','L','R','C','D','SC']}
    require(len(rows)==len({r['run_id'] for r in rows})==18 and
            {(r['train_seed'],r['group']) for r in rows}==expected,'unexpected matrix')
    pilot=[r for r in rows if r['train_seed']=='101' and r['group']!='SC']
    require(pilot==rows[:5] and len(pilot)==5,'unexpected first five')
    return rows

def check_adapter(d):
    import numpy as np
    from safetensors import safe_open
    cfg=load(d/'best'/'adapter_config.json')
    require(cfg['r']==16 and cfg['lora_alpha']==32,'LoRA mismatch')
    total=0
    with safe_open(str(d/'best'/'adapter_model.safetensors'),framework='numpy') as f:
        for name in f.keys():
            t=f.get_tensor(name)
            require('lora_' in name and np.isfinite(t).all(),f'invalid tensor {name}')
            total+=t.size
    require(total==17432576, f'incomplete LoRA in {d}')

def dataset():
    books=load(Path('data/codebooks.json'))
    names=sorted(books['L'])
    with open('data/split.csv') as f:
        dev={int(r['row_id']):names.index(r['label']) for r in csv.DictReader(f) if r['split']=='dev'}
    require(len(names)==77 and len(dev)==770, 'bad dev split')
    return books,names,dev

def config(d):
    m=load(d/'manifest.json')
    a=m['args']
    require(a['model']==MODEL and a['micro']==4 and a['eval_batch']==4 and a['limit']==0, str(d))
    for p,h in m['hashes'].items():
        require(digest(p)==h or (p=='run.py' and h==OLD and d.name in (BASE,SMOKE,'1.7B_S_L_s101')),
                f'version mismatch {p} in {d}')
    return a,m

def validate(rows):
    books,names,dev=dataset()
    require(config(RUNS/SMOKE)[0]['mode']=='smoke' and load(RUNS/SMOKE/'done.json')['best_score']>=.9,'smoke')
    require(config(RUNS/BASE)[0]['mode']=='base','bad baseline')
    audit(RUNS/BASE,dev,names)
    summary=[]
    for r in rows:
        d=RUNS/r['run_id']
        a,m=config(d)
        require(a['mode']=='train' and a['objective']==r['objective'] and a['book']==r['codebook'] and
                a['epochs']==2 and a['effective']==32 and a['seed']==int(r['train_seed']) and a['lr']==1e-4,
                'bad training options '+d.name)
        require(m['label_by_code']==sorted(names,key=books[a['book']].get),'wrong mapping '+d.name)
        done=load(d/'done.json'); sel=load(d/'selection.json')
        require(done['steps']==530 and done['best_epoch']==sel['epoch'] and done['best_score']==sel['value'],
                'bad selection '+d.name)
        events=[json.loads(line) for line in (d/'events.jsonl').read_text().splitlines()]
        require(any(e['event']=='train_start' and e['n_train']==8463 for e in events) and
                any(e['event']=='done' for e in events) and
                all(math.isfinite(e['loss']) and math.isfinite(e['grad_norm']) for e in events if e['event']=='step'),
                'incomplete or nonfinite training '+d.name)
        check_adapter(d)
        audit(d,dev,names)
        for ep in [1,2]:
            s=load(d/f'dev{ep}.json')['tree']
            require(s['n']==770 and s['invalid']==0 and math.isfinite(s['nll']) and
                    all(0<=s[k]<=1 for k in ('accuracy','macro_f1','ece15')), 'invalid dev metrics')
            predictions={}
            with (d/f'dev{ep}.jsonl').open() as f:
                for line in f:
                    item=json.loads(line); i=item['row_id']; vec=item['tree']
                    require(i in dev and i not in predictions and m['label_by_code'][item['gold_code']]==names[dev[i]],
                            'bad validation row')
                    require(len(vec)==77 and abs(sum(math.exp(x) for x in vec)-1)<1e-4,'bad probability vector')
                    predictions[i]=names.index(m['label_by_code'][vec.index(max(vec))])
            require(predictions.keys()==dev.keys(),'missing rows')
            actual=metric(list(dev.values()),[predictions[i] for i in dev])
            require(all(abs(s[k]-actual[k])<1e-8 for k in ('accuracy','macro_f1')),'metric mismatch')
        top=load(d/f"dev{sel['epoch']}.json")['tree']
        summary.append(dict(run=d.name,group=r['group'],seed=a['seed'],book=a['book'],best_epoch=sel['epoch'],
                            accuracy=top['accuracy'],macro_f1=top['macro_f1'],ece15=top['ece15'],
                            train_seconds=done['training_wall_s'],peak_GiB=done['peak_GiB']))
    return summary

def complete(path,n):
    st=load(path)
    require(st['event']=='queue_complete' and st['training_runs']==n,'incomplete queue '+str(path))

def gpu_lock():
    lock=(RUNS/'gpu.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return lock

def wait_first():
    while True:
        can_proceed()
        state=load(FIRST)
        require(state['event'] not in ('failed','paused_before_next_run'),'first queue failed or paused')
        if state['event']=='queue_complete':break
        try:
            with gpu_lock(): pass
        except BlockingIOError:pass
        else:
            time.sleep(2)
            complete(FIRST,5)
            break
        time.sleep(20)
    complete(FIRST,5)
    time.sleep(2)

def gpu_processes():
    result=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
                          capture_output=True,text=True,timeout=15,check=True)
    return result.stdout.strip()

def run_main(rows):
    wait_first()
    identity();can_proceed()
    with gpu_lock():
        report('checking_first_five')
        validated=validate(rows[:5])
        write_json(OUT/'first_five.json',validated)
        require(not MAIN.exists() and not any((RUNS/r['run_id']).exists() for r in rows[5:]),'main queue already started')
        require(shutil.disk_usage('.').free>4*1024**3,'not enough data disk space')
    can_proceed()
    report('running_remaining_13',verified=5)
    with open('logs/main18.log','x') as log:
        subprocess.run([sys.executable,'-u','launch.py','--stage','main','--tag','main18','--hours','inf'],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    complete(MAIN,18)
    events=[json.loads(l) for l in Path('logs/main18.log').read_text().splitlines()]
    require([e['run'] for e in events if e['event']=='already_done']==[SMOKE,BASE]+[r['run_id'] for r in rows[:5]],'wrong reuse')
    require([e['run'] for e in events if e['event']=='finished']==[r['run_id'] for r in rows[5:]],'wrong continuation')

def pack(rows,summary):
    with (OUT/'summary.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    with (OUT/'audit.json').open('x') as f:
        subprocess.run([sys.executable,'audit.py','--bootstrap','2000'],stdout=f,check=True)
    valid=load(OUT/'audit.json')['validation']
    require(all(r['run_id'] in valid for r in rows),'audit incomplete')
    files=[Path(s) for s in ('README.md','requirements.txt','run_matrix.csv','run.py','launch.py','adapters.py',
              'decision.py','audit.py','check.py','gpu_check.py','status.py','fetch_model.py','range_fetch.py',
              'repair_metadata.py','dev_generation.py','tests/reference_decision.py','summary_fix/original_run.py',
              'logs/check.log','logs/gpu_v3.log','logs/first.log','logs/main18.log','logs/summary_fix.log')]
    files+=list(Path('data').glob('*.json'))+list(Path('data').glob('*.csv'))
    files+=[FIRST,MAIN,OUT/'summary.csv',OUT/'audit.json',OUT/'first_five.json']
    for tag in [SMOKE,BASE]+[r['run_id'] for r in rows]:
        files.append(Path('logs')/(tag+'.log'))
        files.extend(p for p in (RUNS/tag).rglob('*') if p.is_file())
    require(all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT) for p in files),'missing or unsafe file')
    require(len(files)==len(set(files)), 'duplicate member')
    require(shutil.disk_usage('.').free>sum(p.stat().st_size for p in files)+512*1024**2,'not enough archive space')
    checks={str(p):digest(p) for p in files}
    write_json(OUT/'members.json',checks)
    temp=ARCHIVE.with_suffix('.partial')
    with zipfile.ZipFile(temp,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in files+[OUT/'members.json']:
            z.write(p,compress_type=zipfile.ZIP_STORED if p.suffix=='.safetensors' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp) as z:
        require(len(z.namelist())==len(files)+1 and json.loads(z.read(str(OUT/'members.json')))==checks,'manifest')
        for p,expected in checks.items():
            with z.open(p) as f:require(hashlib.file_digest(f,'sha256').hexdigest()==expected,'archive mismatch '+p)
    temp.rename(ARCHIVE)
    h=digest(ARCHIVE)
    (OUT/'SHA256SUMS').write_text(h+'  '+ARCHIVE.name+'\n')
    os.sync()
    return h

def finish(rows):
    with gpu_lock():
        can_proceed();identity()
        complete(FIRST,5);complete(MAIN,18)
        report('checking_all_18')
        summary=validate(rows)
        report('archiving_on_data_disk',verified=len(summary))
        h=pack(rows,summary)
        report('archive_verified',verified=18,sha256=h,bytes=ARCHIVE.stat().st_size)
        while True:
            can_proceed()
            if not gpu_processes():
                time.sleep(12)
                if not gpu_processes():break
            report('waiting_for_other_gpu_process',verified=18)
            time.sleep(60)
        require(digest(ARCHIVE)==h,'archive changed')
        identity();complete(MAIN,18);can_proceed()
        require(not gpu_processes(),'GPU became busy')
        with (OUT/'shutdown.request').open('x') as f:f.write(h+'\n')
        report('shutdown_requested',verified=18,sha256=h)
        os.sync()
        # This instance provides an executable shell wrapper without a shebang.
        # Invoke the AutoDL-provided shutdown once. No deletion or instance release.
        subprocess.run(['/usr/bin/bash','/usr/bin/shutdown'],check=True)
        report('shutdown_command_returned',verified=18,sha256=h)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['preview','supervise'])
    a=ap.parse_args()
    identity();can_proceed()
    rows=matrix()
    if a.mode=='preview':
        existing=[r for r in rows if (RUNS/r['run_id']/'done.json').is_file()]
        print('verified',json.dumps(validate(existing)))
        print('first', [r['run_id'] for r in rows[:5]],'then', [r['run_id'] for r in rows[5:]])
        print('AutoDL data disk only:',ARCHIVE,'then /usr/bin/shutdown after all checks')
        return
    OUT.mkdir(exist_ok=False)
    try:
        report('waiting_for_first_five',pid=os.getpid())
        run_main(rows)
        finish(rows)
    except BaseException as error:
        report('stopped',error=str(error)[:600],shutdown_requested=(OUT/'shutdown.request').exists())
        traceback.print_exc()
        raise

if __name__=='__main__':main()
