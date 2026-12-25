"""Verify each paired prediction and export metrics by seed and group. No test/calibration labels."""
import csv, json, math, statistics
from collections import defaultdict
from pathlib import Path
from audit import load,require
from . import robust as b,readout as dev
from .core import OUT,SEEDS,write,digest
from .study import all_rows

REPORT=OUT/'report'

def table(name,rows):
    require(len(rows)>0,'empty table')
    p=REPORT/(name+'.csv')
    with p.with_suffix('.tmp').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    p.with_suffix('.tmp').replace(p)

def aggregate(rows,metrics,group):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in group)].append(r)
    out=[]
    for key,subset in sorted(groups.items()):
        seeds=[r['seed'] for r in subset]
        require(seeds==[None] or sorted(seeds)==list(SEEDS),'missing seed')
        row=dict(zip(group,key))
        row['n_models']=len(seeds)
        for metric in metrics:
            values=[r[metric] for r in subset]
            row[metric+'_mean']=statistics.fmean(values)
            row[metric+'_sd']=statistics.stdev(values) if len(values)>1 else None
        out.append(row)
    return out

def banking():
    import autofinish18 as first
    _,labels,gold=first.dataset()
    rows=[];pred={}
    for r in all_rows():
        s=dev.verify(r)
        d=Path(r['folder'])/r['run']
        by_code=load(d/'manifest.json')['label_by_code']
        pairs=[json.loads(l) for l in (dev.DEST/(r['run']+'.jsonl')).read_text().splitlines()]
        require([a['row_id'] for a in pairs]==list(gold) and
                all(by_code[v['gold']]==labels[gold[v['row_id']]] for v in pairs),'dev misalignment')
        pred[r['group'],r['seed']]=[labels.index(by_code[v['tree']]) for v in pairs]
        detail=load(d/('dev'+str(s['epoch'])+'.json'))
        row={k:s[k] for k in ('run','group','seed','book','objective','epoch','n','tree_ms_per_sample',
            'gen_ms_per_sample','root_nll','units_nll','root_accuracy','left_only','right_only','changes',
            'recovered_invalid','delta_macro_f1','reload_changed','max_logp_delta','dev_selected_macro_f1')}
        row.update(tree_weight=r.get('tree_weight'),tree_nll=detail['tree']['nll'],
                   original_tree_ece=detail['tree']['ece15'],seconds=load(d/'done.json')['training_wall_s'])
        for method in ('tree','generation'):
            for k in ('accuracy','macro_f1','invalid','ece15'):row[method+'_'+k]=s[method][k]
        rows.append(row)
    require(len(rows)==45,'training count')
    table('banking_dev_per_seed',rows)
    fields=['tree_accuracy','generation_accuracy','tree_macro_f1','generation_macro_f1','delta_macro_f1',
            'tree_ece15','generation_ece15','generation_invalid','root_nll','units_nll','root_accuracy',
            'tree_ms_per_sample','gen_ms_per_sample','seconds']
    grouped=aggregate(rows,fields,['group'])
    table('banking_dev_groups',grouped)
    contrasts(rows,pred,list(gold.values()))
    return grouped

def contrasts(rows,pred,gold):
    import numpy as np
    settings=[('L','S'),('C','SC'),('R','SR'),('D','SD'),('C','R'),('D','R'),('SC','SR'),
              ('SD','SR'),('SC','S'),('S2','S'),('L','S2')]
    for suffix,s,t in [('L','S','L'),('C','SC','C')]:
        for ratio in (25,50,75):
            settings.extend([(f'H{suffix}{ratio}',s),(f'H{suffix}{ratio}',t)])
    values={(r['group'],r['seed']):r for r in rows}
    lookup=np.array(gold)
    ix=np.array([np.flatnonzero(lookup==i) for i in range(77)])
    rng=np.random.default_rng(42)
    samples=rng.choice(10,(2000,77,10))
    draw=ix[np.arange(77)[None,:,None],samples].reshape(2000,-1)
    counts=np.zeros((2000,len(gold)),dtype=np.int16)
    np.add.at(counts,(np.arange(2000)[:,None],draw),1)
    correct={}
    for g in {r['group'] for r in rows}:
        hit=np.array([pred[g,s] for s in SEEDS])==lookup
        correct[g]=hit.mean(0)
    out=[]
    for left,right in settings:
        d=correct[left]-correct[right]
        vals=(counts@d)/len(lookup)
        lo,hi=np.quantile(vals,[.025,.975])
        row=dict(left=left,right=right,mean_accuracy_delta=float(d.mean()),
                 paired_rows_ci_low=float(lo),paired_rows_ci_high=float(hi))
        for k in ['tree_macro_f1','tree_accuracy','tree_ece15']:
            diff=[values[left,seed][k]-values[right,seed][k] for seed in SEEDS]
            row['mean_delta_'+k]=statistics.fmean(diff)
            for s,v in zip(SEEDS,diff):row[k+'_s'+str(s)]=v
        out.append(row)
    table('banking_dev_contrasts',out)

def boolq():
    ys=[int(x['answer']) for x in b.cases()]
    proto=load(b.DEST/'protocol.json')
    require(proto==load(OUT/'probe.json')['summaries'],'prompt protocol changed')
    records=[]
    for r,keys in b.plan():
        ref=b.baseline(r,ys)
        for key in keys:
            path=b.path_for(r,key)
            summary=load(path.with_suffix('.json'))
            require(digest(path)==summary['sha256'] and summary['run']==r['run'],'wrong scores')
            if r['folder']:
                require(digest(Path(r['folder'])/r['run']/'best/adapter_model.safetensors')==summary['adapter_sha256'],'wrong adapter')
            scores=b.read_scores(path,ys)
            values=b.metrics(scores,ys,proto[key]['candidates'],ref)
            for k,v in values.items():
                if k in summary:require(math.isclose(v,summary[k],rel_tol=1e-7,abs_tol=1e-8),'mismatched '+k)
            records.append(dict(run=r['run'],group=r['group'],seed=r['seed'],book=r['book'],variant=key,**values))
    require(len(records)==146 and sum(r['variant']=='original' for r in records)==46,'wrong evaluation count')
    table('boolq_per_seed',records)
    grouped=aggregate(records,['accuracy','macro_f1','yes_rate','yes_recall','no_recall','ece15','flip_rate',
                               'mean_nll','brier','mean_candidate_mass','top1_candidate_rate','ties'],['variant','group'])
    table('boolq_groups',grouped)
    return grouped

def finish():
    REPORT.mkdir(exist_ok=True)
    bank=banking()
    bools=boolq()
    require(len(bank)==15 and len(bools)==52,'incomplete groups')
    write(REPORT/'verified.json',dict(bank_checkpoints=45,dev_pairs=45*770,boolq_evaluations=146,
                             new_boolq_evaluations=127,new_boolq_rows=127*3270,training_jobs=27,
                             test_used=False,calibration_used=False))

if __name__=='__main__':finish()
