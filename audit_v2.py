"""Offline verification for BANKING77 dev predictions. No model, GPU or test set needed."""
from collections import Counter
from pathlib import Path
import argparse, csv, json, math, random

def load(p):
    return json.loads(p.read_text(encoding='utf8'))

def require(ok, msg):
    if not ok: raise ValueError(msg)

def metric(y, p):
    hits = Counter(a for a,b in zip(y,p,strict=True) if a==b)
    denom = Counter(y)+Counter(p)
    return dict(correct=sum(hits.values()), accuracy=sum(hits.values())/len(y),
                macro_f1=sum(2*hits[k]/max(1,denom[k]) for k in range(77))/77,
                invalid=p.count(-1))

def compare(y, a, b, repeats=0):
    paired = list(zip(y,a,b,strict=True))
    result = dict(left_only=sum(t==l and t!=r for t,l,r in paired),
                  right_only=sum(t!=l and t==r for t,l,r in paired),
                  changes=sum(l!=r for t,l,r in paired),
                  recovered_invalid=sum(t==l and r==-1 for t,l,r in paired),
                  delta_macro_f1=metric(y,a)['macro_f1']-metric(y,b)['macro_f1'])
    if repeats:
        rng=random.Random(42)
        vals=[]
        for _ in range(repeats):
            g,l,r=zip(*rng.choices(paired,k=len(y)))
            vals.append(metric(g,l)['macro_f1']-metric(g,r)['macro_f1'])
        vals.sort()
        result['paired_bootstrap_95']=[vals[int((repeats-1)*q)] for q in (.025,.975)]
    return result

def audit(d,dev,labels):
    man=load(d/'manifest.json')
    mode=man['args']['mode']
    require(mode in ('base','train') and (d/'done.json').is_file(),f'incomplete or invalid run {d}')
    names=man['label_by_code']
    require(sorted(names)==labels, 'label map mismatch')
    remap=[labels.index(x) for x in names]
    stem='dev'
    if mode=='train':
        choices=[(load(d/f'dev{e}.json')['tree']['macro_f1'],e) for e in range(1,man['args']['epochs']+1)]
        sel=load(d/'selection.json')
        require(max(choices,key=lambda t:t[0])==(sel['value'],sel['epoch']), 'bad checkpoint selection')
        require((d/'best'/'adapter_model.safetensors').stat().st_size>0, 'missing adapter')
        stem+=str(sel['epoch'])
    expected=load(d/(stem+'.json'))
    methods=['tree','raw2','corrected']+(['generation'] if 'generation' in expected else [])
    rows={}
    full=d/(stem+'.jsonl')
    if full.is_file():
        with full.open() as f:
            for line in f:
                row=json.loads(line)
                r=dict(row_id=row['row_id'],gold_code=row['gold_code'])
                for k in methods:
                    if k=='generation':
                        r[k]=row['gen_code']
                    else:
                        v=row[k]
                        require(len(v)==77 and abs(sum(math.exp(x) for x in v)-1)<1e-4, 'bad probabilities')
                        r[k]=v.index(max(v))
                require(r['row_id'] not in rows,'duplicate row')
                rows[r['row_id']]=r
    else:
        with (d/'predictions.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                r={k:int(v) for k,v in row.items()}
                require(r['row_id'] not in rows,'duplicate row')
                rows[r['row_id']]=r
    require(rows.keys()==dev.keys(), 'validation indices differ')
    def mapped(i,k):
        x=rows[i][k]
        require(0<=x<77 or (k=='generation' and x==-1),'bad code')
        return remap[x] if x>=0 else -1
    y=list(dev.values())
    require(y==[mapped(i,'gold_code') for i in dev],'gold label mismatch')
    preds={m:[mapped(i,m) for i in dev] for m in methods}
    summary={}
    for m,pred in preds.items():
        s=metric(y,pred)
        for k in ['accuracy','macro_f1','invalid']:
            require(abs(s[k]-expected[m][k])<1e-8, f'{m} {k} mismatch')
        summary[m]=s
        if m!='tree':summary['tree_minus_'+m]=compare(y,preds['tree'],pred)
    return summary,preds['tree']

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('runs'))
    parser.add_argument('--bootstrap',type=int,default=2000)
    a=parser.parse_args()
    data=Path(__file__).resolve().parent/'data'
    labels=sorted(load(data/'codebooks.json')['L'])
    with (data/'split.csv').open() as f:
        dev={int(r['row_id']):labels.index(r['label']) for r in csv.DictReader(f) if r['split']=='dev'}
    require(len(dev)==770 and len(labels)==77 and set(Counter(dev.values()).values())=={10},'bad split')
    results={}; trees={}
    for done in sorted(a.root.glob('*/done.json')):
        d=done.parent
        cfg=load(d/'manifest.json')['args']
        if cfg['mode']=='smoke' or cfg.get('limit',0):continue
        if Path(cfg['model']).name not in {'Qwen3-0.6B','Qwen3-1.7B','Qwen3-4B'}:continue
        results[d.name],trees[d.name]=audit(d,dev,labels)
    require(bool(results),'no finished validation runs')
    with (data.parent/'run_matrix.csv').open(encoding='utf-8-sig') as f:
        bykey={(r['group'],r['train_seed']):r['run_id'] for r in csv.DictReader(f)
               if r['tier']!='extra' and r['model']=='1.7B'}
    pairs={}
    for seed in ('101','102','103'):
        for left,right in (('L','S'),('C','R'),('D','R'),('C','L'),('SC','S')):
            l,r=bykey[left,seed],bykey[right,seed]
            if l in trees and r in trees:
                pairs[l+' minus '+r]=compare(list(dev.values()),trees[l],trees[r],a.bootstrap)
    print(json.dumps(dict(validation=results,paired=pairs),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
