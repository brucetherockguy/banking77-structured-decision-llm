"""Fixed design. Paired seeds and checkpoint criterion match the initial 18 runs."""
import argparse, csv, json
from pathlib import Path
from audit import load, require
from .core import SEEDS, RUNS, OUT, MODEL, controls, options, digest

def extras():
    rows=[]
    for percent in (50,25,75):
        for seed,suffix in SEEDS.items():
            for family,book in [('L','L'),('C',f'C{suffix}')]:
                group=f'H{family}{percent}'
                rows.append(dict(run=f'1.7B_{group}_{book}_s{seed}',group=group,book=book,
                                 seed=seed,objective='Hybrid',tree_weight=percent/100))
    for seed in SEEDS:
        rows.append(dict(run=f'1.7B_S2_L_s{seed}',group='S2',book='L',seed=seed,objective='SFT2'))
    return rows

def old():
    with open('results18/summary.csv',encoding='utf-8-sig') as f:
        rows=[dict(run=r['run'],group=r['group'],seed=int(r['seed']),book=r['book'],
                   objective='SFT' if r['group'] in ('S','SC') else 'Tree') for r in csv.DictReader(f)]
    require(len(rows)==18 and {(r['group'],r['seed']) for r in rows}==
            {(g,s) for g in ['S','SC','L','R','C','D'] for s in SEEDS},'unexpected old runs')
    return rows

def all_rows():
    return [dict(r,folder='runs') for r in old()]+[dict(r,folder=str(RUNS)) for r in controls()+extras()]

def make_loss(alpha):
    from decision import gold_tree, pos
    import torch
    import torch.nn.functional as F
    def objective_loss(model,x,mask,gold,digits,eos,objective):
        require(objective in ('Hybrid','SFT2'),'unknown objective')
        a,b=gold//10,gold%10
        target=torch.stack((digits[a],digits[b],torch.full_like(a,eos)),dim=1)
        k=3 if objective=='Hybrid' else 2
        mm=F.pad(mask,(0,k-1),value=1)
        xx=torch.cat((x,target[:,:k-1]),1)
        logits=model(input_ids=xx,attention_mask=mm,position_ids=pos(mm),use_cache=False,logits_to_keep=k).logits
        ce=F.cross_entropy(logits.float().flatten(0,1),target[:,:k].reshape(-1))
        if objective=='SFT2':return ce
        require(0<=alpha<=1,'weight not in [0,1]')
        return (1-alpha)*ce+alpha*gold_tree(logits,digits,gold)/2
    return objective_loss

def train(tag):
    import run
    row=next(r for r in extras() if r['run']==tag)
    run.args=argparse.Namespace(**options(row))
    run.directory=RUNS/tag
    run.directory.mkdir(exist_ok=False)
    run.write(run.directory/'objective.json',dict(design=row,source=digest(__file__),
              sft_tokens=2 if row['objective']=='SFT2' else 3,tree_divisor=2))
    run.train_loss=make_loss(row.get('tree_weight'))
    run.main()

if __name__=='__main__':
    import sys
    train(sys.argv[1])
