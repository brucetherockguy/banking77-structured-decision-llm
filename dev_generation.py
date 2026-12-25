"""Optional post-queue comparison of greedy generation and tree predictions on dev only."""
import argparse, fcntl, json, time
from pathlib import Path
from audit import compare, load, require

def summarize(tree, generated):
    require(len(tree)==len(generated)>0,'unequal lengths')
    gold=[]; greedy=[]; constrained=[]; merged=[]
    for row, (pred,text,confidence) in zip(tree,generated,strict=True):
        choice=max(range(77),key=row['tree'].__getitem__)
        gold.append(row['gold_code'])
        greedy.append(pred)
        constrained.append(choice)
        merged.append(dict(row_id=row['row_id'],gold_code=gold[-1],tree=choice,gen_code=pred,
                           generated_text=text,gen_confidence=confidence))
    return merged, compare(gold,constrained,greedy)

def run_one(name):
    import torch
    from transformers import AutoTokenizer
    from run import load_base, write, tick
    from adapters import restore
    from decision import dataset, Codec, batch, predict, generate, metrics
    d=Path('runs')/name
    man=load(d/'manifest.json')
    cfg=man['args']
    require(cfg['mode']=='train' and (d/'done.json').is_file(),'run incomplete or not a training run')
    out=Path('dev_generation')/name
    require(not out.exists(),'output already exists')
    best=load(d/'selection.json')['epoch']
    saved=[json.loads(line) for line in (d/f'dev{best}.jsonl').read_text().splitlines()]
    tok=AutoTokenizer.from_pretrained(cfg['model'],local_files_only=True)
    tok.padding_side='left'
    codec=Codec(tok,cfg['book'])
    require(codec.template==man['template'] and
            [codec.labels[i] for i in codec.code_to_label]==man['label_by_code'],'changed template or labels')
    dev=codec.encode(dataset()['dev'])
    require(len(dev)==len(saved)==770 and all((idx,y)==(r['row_id'],r['gold_code'])
        for (idx,_,y),r in zip(dev,saved,strict=True)), 'changed data')
    model=restore(load_base(cfg['model']),d/'best')
    n=cfg['eval_batch']
    x,m,_=batch(dev[:n],tok.pad_token_id,'cuda')
    actual=predict(model,x,m,torch.tensor(codec.digits,device='cuda'))['tree'].cpu()
    reference=torch.tensor([r['tree'] for r in saved[:n]])
    delta=(actual-reference).abs().max().item()
    require(delta<0.01, f'first batch reload mismatch {delta}')
    gens=[]
    start=tick()
    for i in range(0,len(dev),n):
        x,m,_=batch(dev[i:i+n],tok.pad_token_id,'cuda')
        gens.extend(generate(model,x,m,tok))
    elapsed=tick()-start
    merged,paired=summarize(saved,gens)
    summary=metrics(torch.tensor([r['gold_code'] for r in merged]),torch.tensor([g[0] for g in gens]),
                    torch.tensor([g[2] for g in gens]))
    result=dict(run=name,epoch=best,book=cfg['book'],dev_n=len(dev),first_batch_max_delta=delta,
                generation=summary,tree=load(d/f'dev{best}.json')['tree'],tree_minus_generation=paired,
                gen_examples_sec=len(dev)/elapsed)
    out.mkdir(parents=True,exist_ok=False)
    with (out/'predictions.jsonl').open('x') as f:
        for row in merged:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    write(out/'summary.json',result)
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_ids',nargs='+')
    args=p.parse_args()
    require(all(Path(n).name==n and n not in ('.','..','') for n in args.run_ids),'invalid name')
    with open('runs/gpu.lock','a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Training queue active. Run after it finishes.')
        for name in args.run_ids:
            if Path('PAUSE').exists():raise SystemExit('PAUSE present, stopped.')
            run_one(name)
