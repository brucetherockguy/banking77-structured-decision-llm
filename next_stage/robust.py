"""Pre-specified prompt perturbations. Always score both semantic candidates, ties go to No."""
import csv,gc,gzip,hashlib,json,math,os,time
from pathlib import Path
from audit import load,require
from .core import OUT,MODEL,allowed,digest,write,mark
from .study import old,all_rows,controls

DEST=OUT/'boolq'
PRIOR=Path('boolq/eval_v1')
SOURCE=Path('boolq/inputs/validation.jsonl.gz')
N=3270
TAIL='\n\nPassage: {passage}\n\nQuestion: {question}'
INTRO='Read the passage and answer the question. '
PROMPTS={
    'original':(INTRO+'Respond with only Yes or No.','No','Yes'),
    'reverse':(INTRO+'Respond with only No or Yes.','No','Yes'),
    'wording':('Based on the passage, answer the question. Respond with only Yes or No.','No','Yes'),
    'a_yes':(INTRO+'A means Yes and B means No. Respond with only A or B.','B','A'),
    'a_no':(INTRO+'A means No and B means Yes. Respond with only A or B.','A','B')}
BASE=dict(run='Qwen3-1.7B',group='B',seed=None,book=None,folder=None)

def cases():
    raw=gzip.decompress(SOURCE.read_bytes())
    require(hashlib.sha256(raw).hexdigest()=='ff4cc691d180321b236379f0140dae287709c1d6f74549deb429b6f6bb2b30d5','incorrect BoolQ source')
    data=[json.loads(line) for line in raw.splitlines()]
    require(len(data)==N and sum(c['answer'] for c in data)==2033,'wrong split')
    return data

def prepare(tok,data,variant):
    prefix,no,yes=PROMPTS[variant]
    content=prefix+TAIL
    proto=tok.apply_chat_template([dict(role='user',content=content)],tokenize=False,
                                  add_generation_prompt=True,enable_thinking=False)
    def prompt(case):
        q=case['question'].strip()
        return proto.format(passage=case['passage'].strip(),question=q if q.endswith('?') else q+'?')
    texts=[prompt(i) for i in data]
    encode=lambda p:tok(p,add_special_tokens=False,truncation=False,padding=False)['input_ids']
    ids=encode(texts)
    candidates=[]
    for word in (no,yes):
        token=encode([word])[0]
        require(len(token)==1,'candidate not one token')
        candidates.append(token[0])
        suffixed=encode([s+word for s in texts])
        require(all(p+token==q for p,q in zip(ids,suffixed,strict=True)),'candidate boundary')
    require(candidates[0]!=candidates[1],'indistinguishable candidates')
    if variant=='original':
        require(candidates==[2753,9454] and proto==load(PRIOR/'manifest.json')['protocol']['prompt'],'protocol drift')
    lengths=list(map(len,ids))
    require(max(lengths)<load(Path(MODEL)/'config.json')['max_position_embeddings'],'too long')
    splits=[];group=[]
    for i in sorted(range(N),key=lengths.__getitem__):
        if group and (len(group)>=48 or lengths[i]*(len(group)+1)>8192):
            splits.append(group);group=[]
        group.append(i)
    if group:splits.append(group)
    require(sorted(i for g in splits for i in g)==list(range(N)),'missing examples')
    info=dict(proto=proto,no=no,yes=yes,candidates=candidates,longest=max(lengths),batches=len(splits),
              n=N,total_tokens=sum(lengths),tie='No',truncated=0,batch_token_limit=8192,max_batch=48)
    return info,ids,splits

def prepare_all():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    data=cases()
    variants={key:prepare(tok,data,key) for key in PROMPTS}
    return tok,[int(c['answer']) for c in data],variants

def batches(tok,prepared):
    import torch
    from decision import batch,pos
    info,ids,splits=prepared
    out=[]
    for group in splits:
        x,m,_=batch([(i,ids[i],0) for i in group],tok.pad_token_id,'cuda')
        out.append((group,x,m,pos(m)))
    return out

def forward(model,prepared,candidates):
    import torch
    with torch.inference_mode():
        result=torch.full((N,4),float('nan'),device='cuda')
        for group,x,m,p in prepared:
            z=model(input_ids=x,attention_mask=m,position_ids=p,use_cache=False,logits_to_keep=1).logits[:,-1].float()
            pair=z[:,candidates]
            mass=(pair.logsumexp(-1)-z.logsumexp(-1)).exp().clamp(0,1)
            result[group]=torch.cat((pair,z.argmax(-1)[:,None],mass[:,None]),1)
        require(torch.isfinite(result).all().item(),'non-finite prediction')
        return result.cpu().tolist()

def read_scores(path,ys):
    with path.open(newline='') as f:
        rows=list(csv.reader(f))[1:]
    require(len(rows)==N,'missing predictions')
    scores=[]
    for i,(ix,y,p,n,a,q,top,mass) in enumerate(rows):
        n,a=float(n),float(a)
        require(int(ix)==i and int(y)==ys[i] and int(p)==int(a>n),'misaligned prediction')
        require(abs(float(q)-prob(a-n))<1e-8 and 0<=float(mass)<=1,'probability mismatch')
        scores.append([n,a,int(top),float(mass)])
    return scores

def prob(x):
    t=math.exp(-abs(x))
    return 1/(1+t) if x>=0 else t/(1+t)

def save_scores(path,ys,scores):
    temp=path.with_suffix('.part')
    with temp.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['row_id','gold','pred','logit_no','logit_yes','p_yes','full_vocab_top_id','candidate_mass'])
        for i,(n,a,top,mass) in enumerate(scores):
            w.writerow([i,ys[i],int(a>n),n,a,prob(a-n),int(top),mass])
    temp.replace(path)

def metrics(scores,ys,candidates,reference):
    bins=[0.]*15
    tn=fp=fn=tp=wrong_to_right=right_to_wrong=ties=0
    nll=brier=0.
    for (n,a,top,mass),y,(n0,a0,*_) in zip(scores,ys,reference,strict=True):
        pred=int(a>n)
        correct=pred==y
        previous=int(a0>n0)==y
        wrong_to_right+=correct and not previous
        right_to_wrong+=previous and not correct
        tn+=not y and not pred
        tp+=y and pred
        fp+=not y and pred
        fn+=y and not pred
        ties+=n==a
        p=prob(a-n)
        conf=max(p,1-p)
        bins[min(14,int(conf*15))]+=correct-conf
        nll+=max(0,(1-2*y)*(a-n))+math.log1p(math.exp(-abs(a-n)))
        brier+=(p-y)**2
    return dict(n=N,accuracy=(tn+tp)/N,macro_f1=tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn),yes_rate=(tp+fp)/N,
        yes_recall=tp/(tp+fn),no_recall=tn/(tn+fp),ece15=sum(map(abs,bins))/N,ties=ties,
        mean_nll=nll/N,brier=brier/N,tn=tn,fp=fp,fn=fn,tp=tp,wrong_to_right=wrong_to_right,
        right_to_wrong=right_to_wrong,flip_rate=(wrong_to_right+right_to_wrong)/N,
        top1_candidate_rate=sum(s[2] in candidates for s in scores)/N,mean_candidate_mass=sum(s[3] for s in scores)/N)

def plan():
    paired={'B','L','S','C','R','D','SC','SR','SD'}
    return [(r,list(PROMPTS) if r['group'] in paired else ['original']) for r in [BASE]+all_rows()]

def cached(r):
    return r['group']=='B' or r['folder']=='runs'

def path_for(r,key):
    directory=PRIOR if key=='original' and cached(r) else DEST/key
    return directory/(r['run']+'.csv')

def baseline(r,ys):
    prior=path_for(r,'original')
    s=load(prior.with_suffix('.json'))
    require(digest(prior)==s['sha256'],'baseline changed')
    if r['group']!='B':
        require(s['adapter_sha256']==digest(Path(r['folder'])/r['run']/'best/adapter_model.safetensors'),'mismatched LoRA')
    raw=read_scores(prior,ys)
    require(abs(metrics(raw,ys,[2753,9454],raw)['accuracy']-s['accuracy'])<1e-10,'baseline accuracy changed')
    return raw

def main():
    import torch,transformers
    from run import load_base
    from adapters import restore
    torch.set_num_threads(4)
    transformers.set_seed(42)
    tok,ys,variants=prepare_all()
    DEST.mkdir(exist_ok=True)
    for k in variants:(DEST/k).mkdir(exist_ok=True)
    write(DEST/'protocol.json',{k:v[0] for k,v in variants.items()})
    ready={k:batches(tok,v) for k,v in variants.items()}
    done=0
    for i,(r,keys) in enumerate(plan(),1):
        tag=r['run']
        adapter=Path(r['folder'])/tag/'best' if r['folder'] else None
        weight=digest(adapter/'adapter_model.safetensors') if adapter else None
        model=None
        ref=None
        for k in keys:
            allowed()
            target=path_for(r,k)
            tokens=variants[k][0]['candidates']
            if k=='original' and cached(r):
                ref=baseline(r,ys)
                continue
            if target.with_suffix('.json').exists():
                s=load(target.with_suffix('.json'))
                require(digest(target)==s['sha256'] and weight==s['adapter_sha256'],'different previous evaluation')
                raw=read_scores(target,ys)
            else:
                if model is None:
                    model=load_base(MODEL)
                    if adapter:model=restore(model,adapter)
                    model.requires_grad_(False).eval()
                start=time.monotonic()
                raw=forward(model,ready[k],tokens)
                save_scores(target,ys,raw)
                if k=='original':ref=raw
                s=dict(**r,variant=k,adapter_sha256=weight,sha256=digest(target),elapsed_s=time.monotonic()-start,
                       **metrics(raw,ys,tokens,ref))
                write(target.with_suffix('.json'),s)
            if k=='original':ref=raw
            done+=1
            mark('bool_progress','scored',model=i,run=tag,variant=k,accuracy=s['accuracy'],scored=done)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    require(done==127,'wrong number of BoolQ evaluations')

if __name__=='__main__':main()
