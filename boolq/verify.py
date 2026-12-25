"""Independently audit per-example predictions, construct grouped estimates and validate the on-instance archive."""
import argparse, csv, fcntl, gzip, hashlib, json, math, os, statistics, sys, time, zipfile
from pathlib import Path
from datetime import datetime
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
os.chdir(ROOT)
HERE=Path('boolq')
D=HERE/'eval_v1'
REPORT=HERE/'report_v1'
ARCHIVE=HERE/'BoolQ-Qwen3-1.7B-19.zip'
G=['B','S','L','R','C','D','SC']
N=3270

def req(condition,why):
    if not condition:raise ValueError(why)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,obj):
    w=p.with_suffix('.part')
    w.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    w.replace(p)
def write_table(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader();w.writerows(rows)
def inputs():
    raw=gzip.decompress((HERE/'inputs/validation.jsonl.gz').read_bytes())
    req(hashlib.sha256(raw).hexdigest()=='ff4cc691d180321b236379f0140dae287709c1d6f74549deb429b6f6bb2b30d5','invalid validation data')
    examples=[json.loads(s) for s in raw.splitlines()]
    y=np.array([x['answer'] for x in examples],dtype=int)
    req(len(y)==N and y.sum()==2033,'wrong label counts')
    groups={}; idx=[groups.setdefault(x['passage'],len(groups)) for x in examples]
    return y,np.array(idx)
def audit_one(run,y):
    name=run['run']; meta=read(D/(name+'.json')); p=D/(name+'.csv')
    req(meta['n']==N and all(meta[k]==v for k,v in run.items()) and sha(p)==meta['sha256'],'invalid output '+name)
    if run['group']!='B':
        req(sha(Path('runs')/name/'best/adapter_model.safetensors')==run['adapter_sha256'],'adapter changed')
    with p.open() as f:rows=list(csv.DictReader(f))
    req(len(rows)==N and all(int(z['row_id'])==i and int(z['gold'])==y[i] for i,z in enumerate(rows)),'row misalignment')
    numeric=lambda key:np.array([float(t[key]) for t in rows])
    z0,z1=numeric('logit_no'),numeric('logit_yes')
    diff=z1-z0
    pred=(diff>0).astype(int); yes=np.exp(-np.logaddexp(0,-diff))
    req(np.all(np.isfinite(diff)) and np.array_equal(pred,numeric('pred')) and
        np.allclose(yes,numeric('p_yes'),atol=2e-12,rtol=0),'logits or prediction mismatch')
    gold=y.astype(bool);hit=pred==y
    tn,fp,fn,tp=map(int,np.bincount(2*y+pred,minlength=4))
    confidence=np.maximum(yes,1-yes)
    bins=np.minimum((confidence*15).astype(int),14)
    ece=float(np.abs(np.bincount(bins,hit.astype(float)-confidence,minlength=15)).sum()/N)
    mass=numeric('yes_no_mass')
    req(np.all((mass>=0)&(mass<=1)),'out of range probability mass')
    accuracy=float(hit.mean())
    verify={'tn':tn,'fp':fp,'fn':fn,'tp':tp,'correct':int(hit.sum()),'accuracy':accuracy,
        'macro_f1':tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn),'yes_recall':tp/(tp+fn),'no_recall':tn/(tn+fp),
        'yes_rate':float(pred.mean()),'ece15':ece,'ties':int((diff==0).sum()),
        'mean_nll':float(np.logaddexp(0,np.where(gold,-diff,diff)).mean()),'brier':float(((yes-y)**2).mean()),
        'mean_yes_no_mass':float(mass.mean()),'top1_yes_no_rate':float(np.isin(numeric('full_vocab_top_id'),[2753,9454]).mean())}
    for k,v in verify.items():req(math.isclose(meta[k],v,rel_tol=1e-8,abs_tol=1e-8),name+' changed '+k)
    verify['balanced_accuracy']=(verify['yes_recall']+verify['no_recall'])/2
    verify['acc_if_tie_yes']=float(((diff>=0)==y).mean())
    verify['expected_acc_tie_random']=.5*(accuracy+verify['acc_if_tie_yes'])
    verify['elapsed_s']=meta['elapsed_s']
    return {**run,**verify},hit

def estimates(by_group,passage):
    # Resample the same passages for all checkpoints. The seed average for each question is formed first.
    comparisons=[(g,'B') for g in G[1:]]+[('L','S'),('SC','S'),('C','R'),('D','R'),('C','SC'),('R','L'),('C','L')]
    effects=np.stack([np.mean(by_group[g],axis=0)-np.mean(by_group[h],axis=0) for g,h in comparisons])
    sizes=np.bincount(passage); effects_by_passage=np.stack([np.bincount(passage,weights=t) for t in effects],axis=1)
    rng=np.random.default_rng(42); stats=[]
    for _ in range(40):
        idx=rng.integers(0,len(sizes),size=(50,len(sizes)))
        stats.append(effects_by_passage[idx].sum(axis=1)/sizes[idx].sum(axis=1,keepdims=True))
    lo,hi=np.quantile(np.concatenate(stats,axis=0),[.025,.975],axis=0)
    return [dict(left=g,right=h,delta_pp=100*float(effects[k].mean()),low_pp=100*float(lo[k]),high_pp=100*float(hi[k]),
                 n_questions=N,unique_passages=len(sizes),resamples=2000) for k,(g,h) in enumerate(comparisons)]
def scan(full):
    manifest=read(D/'manifest.json')
    for path,h in manifest['scripts'].items():req(sha(path)==h,'changed code '+path)
    runs=manifest['runs']
    req(len(runs)==19 and len({r['run'] for r in runs})==19 and runs[0]['group']=='B','unexpected list')
    y,passage=inputs()
    scores=[];hits={g:[] for g in G}
    for r in runs:
        if not full and not (D/(r['run']+'.json')).exists():continue
        info,hit=audit_one(r,y)
        if r['group']=='B':base_hit=hit
        else:
            info.update(delta_pp=100*(float(hit.mean())-float(base_hit.mean())),
              gained=int((hit & ~base_hit).sum()),lost=int((~hit & base_hit).sum()))
        scores.append(info);hits[r['group']].append(hit.astype(float))
        print(info['run'],info['correct'],round(info['accuracy']*100,3),round(info['yes_rate']*100,2),info['ties'])
    if not full:return
    req(len(scores)==19 and len(hits['B'])==1 and all(len(hits[k])==3 for k in G[1:]),'incomplete groups')
    agg=[]
    for g in G:
        allg=[s for s in scores if s['group']==g]
        if g!='B':req([x['seed'] for x in allg]==[101,102,103],'order')
        a=dict(group=g,n_models=len(allg))
        for k in ['accuracy','macro_f1','balanced_accuracy','ece15','mean_nll','brier','yes_rate','yes_recall','no_recall',
                  'mean_yes_no_mass','top1_yes_no_rate','expected_acc_tie_random','acc_if_tie_yes']:
            a[k]=statistics.mean(i[k] for i in allg)
        a['accuracy_sd']=statistics.stdev(i['accuracy'] for i in allg) if g!='B' else None
        a['delta_pp']=100*(a['accuracy']-scores[0]['accuracy'])
        if g!='B':a['banking_dev_accuracy']=statistics.mean(i['banking_dev_accuracy'] for i in allg)
        agg.append(a)
    pairs=estimates(hits,passage)
    REPORT.mkdir(exist_ok=True)
    write_table(REPORT/'models.csv',scores);write_table(REPORT/'groups.csv',agg);write_table(REPORT/'paired.csv',pairs)
    summary=dict(n_validation=N,positive=int(y.sum()),majority_baseline=float(y.mean()),verified=len(scores),
        predictions=N*len(scores),groups=agg,paired=pairs)
    save(REPORT/'verified.json',summary)
    print('INDEPENDENT CHECK PASSED',len(scores),N*len(scores))
    return summary
def pack():
    paths=[HERE/'evaluate.py',HERE/'verify.py',HERE/'inputs'/'source.json',HERE/'inputs'/'prepare_data.py',
        HERE/'protocol.md',HERE/'evaluate.log',Path('run.py'),Path('decision.py'),Path('adapters.py'),
        Path('results18/summary.csv'),Path('requirements.txt')]
    paths+=sorted(x for p in (D,REPORT) for x in p.iterdir() if x.suffix in {'.json','.jsonl','.csv','.md'})
    req(len([x for x in paths if x.parent==D and x.suffix=='.csv'])==19,'missing predictions')
    req(all(p.is_file() and not p.is_symlink() for p in paths),'bad archive member')
    hashes={str(p):sha(p) for p in paths}
    partial=ARCHIVE.with_suffix('.part')
    req(not ARCHIVE.exists(),'archive already present')
    with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in paths:z.write(p)
        z.writestr('members.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(partial) as z:
        req(len(z.namelist())==len(paths)+1 and json.loads(z.read('members.json'))==hashes,'wrong member list')
        for name,digest in hashes.items():
            with z.open(name) as f:req(hashlib.file_digest(f,'sha256').hexdigest()==digest,'archive mismatch '+name)
    partial.rename(ARCHIVE)
    h=sha(ARCHIVE)
    (HERE/'SHA256SUMS').write_text(h+'  '+ARCHIVE.name+'\n')
    os.sync()
    req(sha(ARCHIVE)==h,'archive changed')
    save(HERE/'complete.json',dict(phase='verified',n=19,rows=N*19,archive=str(ARCHIVE),bytes=ARCHIVE.stat().st_size,
         sha256=h,time=datetime.now().astimezone().isoformat(timespec='seconds')))
    os.sync()
    print('ARCHIVE VERIFIED',ARCHIVE,h)
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('mode',choices=['progress','final'])
    args=arg.parse_args()
    if args.mode=='progress':scan(False)
    else:
        with Path('runs/gpu.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            req(read(D/'state.json')['phase']=='predictions_complete','inference incomplete')
            scan(True);pack()
