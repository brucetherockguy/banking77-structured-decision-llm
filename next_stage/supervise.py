"""Single GPU continuation; fail closed before shutdown. Never releases or deletes the instance."""
import argparse, fcntl, json, os, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path
from audit import load,require
from .core import OUT,LOGS,RUNS,controls,identity,mark,digest,allowed,check,execute,write,MODEL
from .study import extras,all_rows
from .robust import plan

ARCHIVE=OUT/'BANKING77-BoolQ-followup.zip'
BOOT=Path('/proc/sys/kernel/random/boot_id')
SHUTDOWN=Path('/usr/bin/shutdown')
BOOL_ARCHIVE=Path('boolq/BoolQ-Qwen3-1.7B-19.zip')

def report(phase,**kw):mark('state',phase,**kw)

def check_host(boot):
    identity()
    require(len(boot)==64 and digest(BOOT)==boot,'different boot session')
    require(digest(SHUTDOWN)=='0358e83eeeaf542aa98f64ba9e339c91df46f1e025892d52dba159f4fb1cf027' and
            os.access(SHUTDOWN,os.X_OK),'unexpected shutdown utility')
    require(digest(BOOL_ARCHIVE)=='abf55a1da4a33fd1405be04b5726fdf8920af6c4e0d4f3c6a227e68b48674510','old BoolQ archive changed')
    require(not (OUT/'shutdown.request').exists(),'shutdown previously requested')

def sources():
    return {str(p):digest(p) for p in sorted(OUT.glob('*.py'))}

def preflight(boot):
    check_host(boot)
    require(not ARCHIVE.exists() and not ARCHIVE.with_suffix('.partial').exists(),'archive already exists')
    probe=load(OUT/'probe.json')
    require(probe['train']==27 and probe['existing']==19 and probe['new']==127 and probe['models']==46,'preflight incomplete')
    members=load(Path('results18/members.json'))
    for p,h in members.items():
        require(digest(p)==h,'source changed '+p)
    rows=all_rows()
    require(len({r['run'] for r in rows})==len(rows)==45 and len(plan())==46,'matrix size')
    for row in rows:
        if row['folder']=='runs':
            d=Path('runs')/row['run']
            require((d/'best/adapter_model.safetensors').exists(),'missing old adapter')
    return dict(training=controls()+extras(),readout=rows,
                boolq=[dict(run=r['run'],variants=keys) for r,keys in plan()],
                boot=boot,source_hashes=sources(),prior_hashes={'results18/members.json':digest('results18/members.json'),
                str(BOOL_ARCHIVE):digest(BOOL_ARCHIVE)},poweroff_after_verified_archive=True)

def gpu():
    return subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
                                   text=True,timeout=20).strip()

def wait_controls():
    report('waiting_for_six_controls')
    while True:
        allowed()
        row=load(OUT/'controls.json')
        if row['phase']=='complete':
            require(row['finished']==6,'control count')
            return
        require(row['phase']!='error','controls failed')
        pid=row['pid']
        require(Path(f'/proc/{pid}/cmdline').exists() and b'next_stage.core' in Path(f'/proc/{pid}/cmdline').read_bytes(),'control queue exited')
        time.sleep(15)

def run_extras():
    verified=[check(r) for r in controls()]
    require(verified==load(OUT/'verified_controls.json'),'control digest changed')
    write(OUT/'verified_train.json',verified)
    for row in extras():
        allowed()
        tag=row['run']
        d=RUNS/tag
        report('training',run=tag,finished=len(verified),total=27)
        if not (d/'done.json').exists():
            require(not d.exists(),'inspect incomplete experiment '+tag)
            execute(['-m','next_stage.study',tag],LOGS/(tag+'.log'))
        meta=load(d/'objective.json')
        require(meta['design']==row and meta['source']==digest(OUT/'study.py'),'loss protocol changed')
        verified.append(check(row))
        write(OUT/'verified_train.json',verified)
        report('verified_training',finished=len(verified),total=27,run=tag,macro_f1=verified[-1]['macro_f1'])
    require(len(verified)==27,'incomplete experiments')

def stage(name):
    allowed()
    report('running_'+name)
    log=LOGS/(name+'_'+str(time.time_ns())+'.log')
    execute(['-m','next_stage.'+name],log)
    report('finished_'+name,log=str(log))

def pack():
    files=[p for d in [RUNS,LOGS,OUT/'report',OUT/'banking_dev',OUT/'boolq'] for p in d.rglob('*') if p.is_file()]
    files+=sorted(OUT.glob('*.py'))+[OUT/n for n in ['plan.json','controls.log','verified_controls.json','verified_train.json',
             'probe.json','probe.log','protocol.md']]
    files+=[Path(n) for n in ['run.py','decision.py','adapters.py','audit.py','launch.py','autofinish18.py',
             'results18/members.json','results18/summary.csv','boolq/complete.json','boolq/inputs/source.json',
             'boolq/inputs/validation.jsonl.gz','boolq/eval_v1/manifest.json','data/summary.json',
             'data/train.csv','data/split.csv','data/pilot.json','data/codebooks.json']]
    require(len(files)==len(set(files)) and all(p.is_file() and not p.is_symlink() and
              p.resolve().is_relative_to(Path.cwd()) for p in files),'unsafe archive member')
    require(shutil.disk_usage('.').free>sum(p.stat().st_size for p in files)+1024**3,'insufficient archive space')
    members={str(p):digest(p) for p in files}
    mp=OUT/'members.json'
    write(mp,members)
    temp=ARCHIVE.with_suffix('.partial')
    with zipfile.ZipFile(temp,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in files+[mp]:
            z.write(p,compress_type=zipfile.ZIP_STORED if p.suffix=='.safetensors' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp) as z:
        require(len(z.namelist())==len(files)+1 and json.loads(z.read(str(mp)))==members,'archive manifest')
        for p,h in members.items():
            with z.open(p) as f:require(__import__('hashlib').file_digest(f,'sha256').hexdigest()==h,'bad member '+p)
    temp.rename(ARCHIVE)
    h=digest(ARCHIVE)
    (OUT/'SHA256SUMS').write_text(h+'  '+ARCHIVE.name+'\n')
    os.sync()
    return h

def finish(plan_info):
    allowed()
    verified=load(OUT/'report/verified.json')
    require(verified['training_jobs']==27 and verified['dev_pairs']==45*770 and
          verified['new_boolq_rows']==127*3270 and not verified['test_used'],'incomplete report')
    require([check(r) for r in controls()+extras()]==load(OUT/'verified_train.json'),'final validation mismatch')
    require(sources()==plan_info['source_hashes'],'changed code')
    report('archiving',**verified)
    h=pack()
    report('archive_verified',sha256=h,bytes=ARCHIVE.stat().st_size)
    if (OUT/'NO_SHUTDOWN').exists():
        report('complete_without_shutdown',sha256=h)
        return
    for _ in range(2):
        allowed()
        require(not gpu(),'GPU in use, skipping shutdown')
        time.sleep(6)
    check_host(plan_info['boot'])
    require(not gpu() and digest(ARCHIVE)==h,'GPU in use or archive invalid')
    allowed()
    require(not (OUT/'NO_SHUTDOWN').exists() and not gpu(),'shutdown cancelled')
    with (OUT/'shutdown.request').open('x') as f:print(h,file=f)
    report('shutdown_requested',sha256=h,**verified)
    os.sync()
    subprocess.run(['/usr/bin/bash','/usr/bin/shutdown'],check=True)
    report('shutdown_command_returned',sha256=h)

def run(boot):
    info=preflight(boot)
    write(OUT/'plan.json',info)
    wait_controls()
    with open('runs/gpu.lock','a') as lock:
        for i in range(30):
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:time.sleep(1)
        else:raise RuntimeError('GPU queue busy')
        check_host(boot)
        require(not gpu() and info['source_hashes']==sources(),'GPU in use or changed code')
        run_extras()
        stage('readout')
        stage('robust')
        stage('report')
        finish(info)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--boot',required=True)
    ap.add_argument('--run-and-shutdown',action='store_true')
    a=ap.parse_args()
    if not a.run_and_shutdown:
        info=preflight(a.boot)
        print('Preview only, no GPU work or shutdown. Controls',len(controls()),'extras',len(extras()),
              'readout',len(info['readout']),'BoolQ models',len(info['boolq']),'target',ARCHIVE,
              'shutdown only after validation and idle GPU.')
    else:
        with (OUT/'supervisor.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:run(a.boot)
            except BaseException as e:
                report('stopped',error=str(e)[:500])
                traceback.print_exc()
                raise
