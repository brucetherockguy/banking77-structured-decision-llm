"""Paired, uncalibrated development-set readout. Time both on the same GPU and checkpoint."""
import json, time, math
from pathlib import Path
from audit import compare, load, require, metric
from .core import OUT, MODEL, allowed, digest, write, mark
from .study import all_rows

DEST=OUT/'banking_dev'
def summarize(rows):
    from collections import Counter
    n=len(rows)
    require(n==770 and len(set(r['row_id'] for r in rows))==770 and
            Counter(r['gold'] for r in rows)==Counter({i:10 for i in range(77)}),'dev coverage')
    y=[r['gold'] for r in rows]
    by_method={}
    for method in ['tree','generation']:
        p=[r[method] for r in rows]
        probs=[r[method+'_confidence'] for r in rows]
        require(all(0<=v<=1 for v in probs) and all((0<=v<77 or (method=='generation' and v==-1)) for v in p),'invalid output')
        bins=[0.]*15
        for label,pred,conf in zip(y,p,probs):
            bins[min(14,int(conf*15))]+=(label==pred)-conf
        by_method[method]=dict(**metric(y,p),ece15=sum(map(abs,bins))/n)
    diff=compare(y,[r['tree'] for r in rows],[r['generation'] for r in rows])
    return dict(**by_method,**diff)

def one(r,tok,dev):
    import torch
    from run import load_base, tick
    from adapters import restore
    from decision import Codec,batch,predict,generate
    d=Path(r['folder'])/r['run']
    man=load(d/'manifest.json')
    cfg=man['args']
    codec=Codec(tok,r['book'])
    require(cfg['model']==MODEL and cfg['book']==r['book'] and cfg['seed']==r['seed'] and
            codec.template==man['template'] and [codec.labels[i] for i in codec.code_to_label]==man['label_by_code'],'changed prompt')
    ep=load(d/'selection.json')['epoch']
    saved=[json.loads(l) for l in (d/f'dev{ep}.jsonl').read_text().splitlines()]
    ref=load(d/f'dev{ep}.json')
    encoded=codec.encode(dev)
    require(len(saved)==770 and all((a,c)==(v['row_id'],v['gold_code']) for (a,_,c),v in zip(encoded,saved,strict=True)),'dev mismatch')
    weights=d/'best'/'adapter_model.safetensors'
    model=restore(load_base(MODEL),d/'best')
    digits=torch.tensor(codec.digits,device='cuda')
    n=cfg['eval_batch']
    require(n==4,'batch size changed')
    chunks=[batch(encoded[i:i+n],tok.pad_token_id,'cuda') for i in range(0,770,n)]
    x,m,_=chunks[0]
    predict(model,x,m,digits)
    generate(model,x,m,tok)
    start=tick()
    scores=torch.cat([predict(model,x,m,digits)['tree'] for x,m,_ in chunks],0)
    tree_time=tick()-start
    start=tick()
    greedy=[v for x,m,_ in chunks for v in generate(model,x,m,tok)]
    gen_time=tick()-start
    scores=scores.cpu()
    original=torch.tensor([s['tree'] for s in saved])
    delta=(scores-original).abs().max().item()
    differs=(scores.argmax(-1)!=original.argmax(-1)).sum().item()
    require(torch.isfinite(scores).all().item() and differs<=8 and delta<2.0,'large reload discrepancy '+r['run'])
    rows=[]
    for v,s,(gen,text,conf) in zip(saved,scores,greedy,strict=True):
        rows.append(dict(row_id=v['row_id'],gold=v['gold_code'],tree=int(s.argmax()),tree_confidence=float(s.max().exp()),
                         generation=gen,generated_text=text,generation_confidence=conf))
    result=dict(**r,epoch=ep,n=len(rows),reload_changed=differs,max_logp_delta=delta,
        tree_ms_per_sample=tree_time*1000/770,gen_ms_per_sample=gen_time*1000/770,
        root_nll=ref['root_nll'],units_nll=ref['units_nll'],root_accuracy=ref['root_acc'],
        dev_selected_macro_f1=ref['tree']['macro_f1'],weights_sha256=digest(weights),**summarize(rows))
    path=DEST/(r['run']+'.jsonl')
    with path.with_suffix('.tmp').open('w') as f:
        for row in rows:print(json.dumps(row,allow_nan=False),file=f)
    path.with_suffix('.tmp').replace(path)
    result['sha256']=digest(path)
    write(path.with_suffix('.json'),result)
    return result

def verify(r):
    d=Path(r['folder'])/r['run']
    path=DEST/(r['run']+'.jsonl')
    res=load(path.with_suffix('.json'))
    require(res['run']==r['run'] and digest(path)==res['sha256'] and
            digest(d/'best/adapter_model.safetensors')==res['weights_sha256'],'readout file mismatch')
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    require(all(res[k]==v for k,v in summarize(rows).items()),'readout summary mismatch')
    return res

def main():
    import gc,torch
    from transformers import AutoTokenizer
    from decision import dataset
    torch.set_num_threads(4)
    DEST.mkdir(exist_ok=True)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    tok.padding_side='left'
    dev=dataset()['dev']
    for i,r in enumerate(all_rows(),1):
        allowed()
        if not (DEST/(r['run']+'.json')).exists():
            one(r,tok,dev)
            gc.collect()
            torch.cuda.empty_cache()
        s=verify(r)
        mark('readout','verified_pair',run=r['run'],finished=i,tree=s['tree']['accuracy'],
             generation=s['generation']['accuracy'],invalid=s['generation']['invalid'],reload_changed=s['reload_changed'])

if __name__=='__main__':main()
