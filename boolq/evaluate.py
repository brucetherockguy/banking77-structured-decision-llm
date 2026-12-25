"""Zero-shot Google BoolQ validation with a fixed binary candidate set; no training, no threshold tuning."""
import csv, fcntl, gc, gzip, hashlib, io, json, math, os, sys, time, traceback
from pathlib import Path
from datetime import datetime
os.environ.update(TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
ROOT=Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
from run import load_base
from adapters import restore
import torch,transformers,peft
from transformers import AutoTokenizer

DIR=Path('boolq')
OUT=DIR/'eval_v1'
MODEL=Path('models/Qwen3-1.7B')
N=3270
BUDGET=8192
MAXB=48
PROMPT="Read the passage and answer the question. Respond with only Yes or No.\n\nPassage: {passage}\n\nQuestion: {question}"
def require(cond,msg):
    if not cond:raise RuntimeError(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return Path(p).read_text(encoding='utf-8')
def data(p):return json.loads(read(p))
def write(p,obj):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    t.replace(p)
def mark(phase,**kw):
    d=dict(time=datetime.now().astimezone().isoformat(timespec='seconds'),phase=phase,**kw)
    write(OUT/'state.json',d)
    with (OUT/'events.jsonl').open('a') as f:print(json.dumps(d,allow_nan=False),file=f)
    print(json.dumps(d,allow_nan=False),flush=True)
def validate():
    require(sha('results18/members.json')=='9d1f70547ef0ccd58e8fd349808652ad71c60c1f6de14843761562d20f8a2b9f','wrong training archive')
    sums=data('results18/members.json')
    def check(p):
        require(sha(p)==sums[str(p)],'mismatch '+str(p))
    for path in ['run.py','adapters.py','decision.py','results18/summary.csv','run_matrix.csv']:check(path)
    rows=list(csv.DictReader(read('results18/summary.csv').lstrip('\ufeff').splitlines()))
    require(len(rows)==len(set(r['run'] for r in rows))==18 and
            {(r['group'],r['seed']) for r in rows}=={(g,str(s)) for s in range(101,104) for g in ['S','L','R','C','D','SC']},'unexpected run matrix')
    runs=[dict(run='Qwen3-1.7B',group='B',seed=None,book=None)]
    for r in rows:
        d=Path('runs')/r['run']
        for name in ['best/adapter_model.safetensors','best/adapter_config.json','selection.json','manifest.json','done.json']:check(d/name)
        cfg=data(d/'manifest.json')['args']
        require(cfg['model']==str(MODEL) and cfg['seed']==int(r['seed']) and cfg['book']==r['book'] and
                data(d/'selection.json')['epoch']==int(r['best_epoch']),'wrong checkpoint')
        runs.append(dict(run=r['run'],group=r['group'],seed=int(r['seed']),book=r['book'],epoch=int(r['best_epoch']),
            banking_dev_accuracy=float(r['accuracy']),adapter_sha256=sums[str(d/'best'/'adapter_model.safetensors')]))
    hashes={p['Path']:p['Sha256'] for p in data(MODEL/'files.json')['Data']['Files']}
    files=['tokenizer.json','tokenizer_config.json','config.json','model.safetensors.index.json']+sorted(set(data(MODEL/'model.safetensors.index.json')['weight_map'].values()))
    for n in files:require(sha(MODEL/n)==hashes[n],'bad base file '+n)
    return runs,{k:hashes[k] for k in files}
def prepare(tok):
    raw=gzip.decompress((DIR/'inputs/validation.jsonl.gz').read_bytes())
    require(hashlib.sha256(raw).hexdigest()=='ff4cc691d180321b236379f0140dae287709c1d6f74549deb429b6f6bb2b30d5','dataset mismatch')
    cases=[json.loads(l) for l in raw.splitlines()]
    require(len(cases)==N and sum(i['answer'] for i in cases)==2033,'wrong split')
    proto=tok.apply_chat_template([{'role':'user','content':PROMPT}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    def question(q):
        q=q.strip()
        return q if q.endswith('?') else q+'?'
    prompts=[proto.format(passage=i['passage'].strip(),question=question(i['question'])) for i in cases]
    encode=lambda texts:tok(texts,add_special_tokens=False,truncation=False,padding=False)['input_ids']
    ids=encode(prompts)
    for word,j in [('No',2753),('Yes',9454)]:
        suffix=encode([s+word for s in prompts])
        require(all(t==x+[j] for x,t in zip(ids,suffix,strict=True)),'bad candidate token boundary')
    lengths=list(map(len,ids))
    require(max(lengths)<int(data(MODEL/'config.json')['max_position_embeddings']),'input exceeds context')
    splits=[]; group=[]
    for i in sorted(range(N),key=lengths.__getitem__):
        if group and (len(group)>=MAXB or lengths[i]*(len(group)+1)>BUDGET):splits.append(group);group=[]
        group.append(i)
    if group:splits.append(group)
    def batch(g):
        n=max(lengths[i] for i in g)
        x=torch.tensor([[tok.pad_token_id]*(n-lengths[i])+ids[i] for i in g],dtype=torch.long,device='cuda')
        mask=(torch.arange(n,device='cuda')[None,:]>=n-torch.tensor([lengths[i] for i in g],device='cuda')[:,None]).long()
        return x,mask,(mask.cumsum(-1)-1).clamp_min(0)
    ys=[int(c['answer']) for c in cases]
    hints=dict(prompt=proto,candidates={'No':2753,'Yes':9454},tie='No',n=N,positive=sum(ys),max_tokens=max(lengths),
               total_tokens=sum(lengths),batches=len(splits),truncated=0,max_batch=MAXB,token_budget=BUDGET)
    return ys,[(g,*batch(g)) for g in splits],hints
@torch.inference_mode()
def forward(model,x,mask,pos):
    z=model(input_ids=x,attention_mask=mask,position_ids=pos,use_cache=False,logits_to_keep=1).logits[:,-1].float()
    pair=z[:,[2753,9454]]
    best=z.argmax(-1)
    relmass=(pair.logsumexp(-1)-z.logsumexp(-1)).exp().clamp(0,1)
    return torch.cat((pair,best[:,None],relmass[:,None]),1)
def evaluate(r,ys,batches,idx):
    tag=r['run']; start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model=load_base(str(MODEL))
    if r['group']!='B':model=restore(model,Path('runs')/tag/'best')
    model.requires_grad_(False);model.eval()
    require(not model.training and not any(p.requires_grad for p in model.parameters()),'not in eval mode')
    g,x,m,pos=batches[len(batches)//2]
    # Audit padding/position handling against a one-example, no-padding call.
    bat=forward(model,x,m,pos)
    solo=forward(model,x[:1,m[0].bool()],m[:1,m[0].bool()],pos[:1,m[0].bool()])
    diff=(bat[0,:2]-solo[0,:2]).abs().max().item()
    require(math.isfinite(diff) and diff<=1.25,'unexpected padded batch drift')
    mark('evaluating',run=tag,index=idx,pad_check_delta=diff)
    predictions=torch.empty((N,4),device='cuda')
    filled=0
    for j,(g,x,m,p) in enumerate(batches):
        predictions[g]=forward(model,x,m,p)
        filled+=len(g)
        if (j+1)%50==0:
            torch.cuda.synchronize();mark('progress',run=tag,index=idx,rows=filled,seconds=round(time.monotonic()-start,1))
    require(filled==N and torch.isfinite(predictions).all().item(),'bad predictions')
    logits=predictions[:,:2].double()
    probs=logits.softmax(-1)
    pred=logits.argmax(-1)
    y=torch.tensor(ys,device='cuda')
    hits=pred.eq(y);confidence=probs.max(-1).values
    ece=torch.zeros(15,device='cuda',dtype=torch.double).scatter_add_(0,(confidence*15).long().clamp_max(14),hits.double()-confidence).abs().sum()/N
    counts=torch.bincount(y*2+pred,minlength=4).tolist()
    tn,fp,fn,tp=counts
    raw=predictions.cpu().tolist()
    yes=probs[:,1].cpu().tolist()
    tmp=OUT/(tag+'.tmpcsv')
    with tmp.open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['row_id','gold','pred','logit_no','logit_yes','p_yes','full_vocab_top_id','yes_no_mass'])
        for i,(no,positive,top,mass) in enumerate(raw):
            w.writerow([i,ys[i],int(positive>no),no,positive,yes[i],int(top),mass])
    dst=OUT/(tag+'.csv')
    tmp.replace(dst)
    result=dict(**r,n=N,correct=tn+tp,accuracy=(tn+tp)/N,macro_f1=tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn),
                ece15=ece.item(),mean_nll=torch.nn.functional.cross_entropy(logits,y).item(),brier=((probs[:,1]-y)**2).mean().item(),
                yes_rate=(tp+fp)/N,yes_recall=tp/(tp+fn),no_recall=tn/(tn+fp),tn=tn,fp=fp,fn=fn,tp=tp,
                mean_yes_no_mass=sum(t[3] for t in raw)/N,top1_yes_no_rate=sum(t[2] in (2753,9454) for t in raw)/N,
                ties=sum(t[0]==t[1] for t in raw),pad_check_delta=diff,sha256=sha(dst),peak_gib=torch.cuda.max_memory_allocated()/2**30,
                elapsed_s=time.monotonic()-start)
    write(OUT/(tag+'.json'),result)
    mark('scored',index=idx,run=tag,correct=tn+tp,accuracy=round(result['accuracy'],6),ece=round(result['ece15'],5),
         peak_gib=round(result['peak_gib'],2),seconds=round(result['elapsed_s'],2))
    del model
def main():
    start=time.monotonic()
    torch.set_num_threads(4)
    transformers.set_seed(42)
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 GPU not ready')
    mark('preflight')
    runs,hashes=validate()
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    ys,batches,hints=prepare(tok)
    manifest=dict(runs=runs,model=str(MODEL),base_hashes=hashes,source=data(DIR/'inputs/source.json'),protocol=hints,
        gpu=torch.cuda.get_device_name(),framework=dict(torch=str(torch.__version__),transformers=transformers.__version__,peft=peft.__version__),
        scripts={str(p):sha(p) for p in [DIR/'evaluate.py',Path('run.py'),Path('adapters.py'),Path('decision.py')]})
    write(OUT/'manifest.json',manifest)
    mark('ready',models=len(runs),batches=len(batches),n=N,max_tokens=hints['max_tokens'],total_tokens=hints['total_tokens'])
    for idx,r in enumerate(runs,1):
        require(not Path('PAUSE').exists() and not (DIR/'STOP').exists(),'paused')
        evaluate(r,ys,batches,idx)
        gc.collect();torch.cuda.empty_cache()
    mark('predictions_complete',models=len(runs),predictions=N*len(runs),elapsed=round(time.monotonic()-start,2))
if __name__=='__main__':
    with (Path('runs')/'gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        OUT.mkdir(exist_ok=False)
        try:main()
        except BaseException as ex:
            mark('failed',error=str(ex)[:500]);traceback.print_exc();raise
