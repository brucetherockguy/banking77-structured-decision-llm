"""Two-digit BANKING77 decisions. Input and output label order is always explicit."""
import csv
import hashlib
import json
import math
import random
import re
from pathlib import Path
import torch
import torch.nn.functional as F

DATA = Path(__file__).parent / "data"

def load_json(name):
    return json.loads((DATA/name).read_text(encoding='utf8'))

def dataset():
    meta=load_json('summary.json')
    assert hashlib.sha256((DATA/'train.csv').read_bytes()).hexdigest()==meta['train_sha256']
    with (DATA/'train.csv').open(newline='',encoding='utf8') as f, (DATA/'split.csv').open(newline='',encoding='utf8') as g:
        splits={'train':[], 'dev':[], 'calib':[]}
        seen={}
        for i,(r,s) in enumerate(zip(csv.DictReader(f),csv.DictReader(g),strict=True)):
            assert i==int(s['row_id']) and s['label']==r['category']
            norm=' '.join(r['text'].casefold().split())
            assert seen.setdefault(norm,s['split'])==s['split']
            splits[s['split']].append((i,r['text'],r['category']))
    assert {k:len(v) for k,v in splits.items()}==meta['split_sizes']
    return splits

class Codec:
    def __init__(self,tok,book,order_seed=None):
        mapping=load_json('codebooks.json')
        self.tok=tok
        self.labels=sorted(mapping['L'],key=mapping['L'].get)
        self.book=mapping[book]
        assert set(self.book)==set(self.labels) and sorted(self.book.values())==[f'{i:02d}' for i in range(77)]
        self.code_order=[int(self.book[c]) for c in self.labels]
        self.code_to_label=[self.code_order.index(i) for i in range(77)]
        display=self.labels.copy()
        if order_seed is not None: random.Random(order_seed).shuffle(display)
        options='\n'.join(self.book[c]+' '+c.replace('_',' ') for c in display)
        prompt='Classify the banking query. Reply with the intent code only.\n'+options+'\nQuery: {text}'
        self.template=tok.apply_chat_template([dict(role='user',content=prompt)],add_generation_prompt=True,
                                              enable_thinking=False,tokenize=False)
        if book=='L' and order_seed is None:
            assert self.template==load_json('pilot.json')['templates']['00-76']['template'], 'Template drift'
        def ids(s): return tok.encode(s,add_special_tokens=False)
        self.digits=[ids(str(i))[0] for i in range(10)]
        assert len(set(self.digits))==10 and tok.eos_token_id is not None
        p=self.template.replace('{text}','Is my card on its way?')
        prefix=ids(p)
        for i in range(77):
            assert ids(p+f'{i:02d}'+tok.eos_token)==prefix+[self.digits[i//10],self.digits[i%10],tok.eos_token_id]
    def encode(self,rows):
        ans=[]
        for i in range(0,len(rows),128):
            part=rows[i:i+128]
            ids=self.tok([self.template.replace('{text}',s) for _,s,_ in part],add_special_tokens=False)['input_ids']
            for (idx,_,c),p in zip(part,ids):
                if len(p)+3>768: raise ValueError(f'Example {idx} exceeds 768 tokens')
                ans.append((idx,p,int(self.book[c])))
        return ans

def batch(rows,pad,device):
    n=max(len(r[1]) for r in rows)
    x=torch.tensor([[pad]*(n-len(r[1]))+r[1] for r in rows],device=device)
    lens=torch.tensor([len(r[1]) for r in rows],device=device)
    mask=(torch.arange(n,device=device)[None,:]>=n-lens[:,None]).long()
    return x,mask,torch.tensor([r[2] for r in rows],device=device)

def pos(mask):
    return (mask.cumsum(-1)-1).clamp_min(0)

def train_loss(model,x,mask,gold,digits,eos,objective):
    # Only project the last positions. Padding is on the left, so targets align for all lengths.
    a,b=gold//10,gold%10
    targets=torch.stack((digits[a],digits[b],torch.full_like(a,eos)),dim=1)
    k={'Tree':2,'SFT':3}[objective]
    xx=torch.cat((x,targets[:,:k-1]),1)
    mm=F.pad(mask,(0,k-1),value=1)
    result=model(input_ids=xx,attention_mask=mm,position_ids=pos(mm),use_cache=False,logits_to_keep=k)
    if objective=='SFT':
        return F.cross_entropy(result.logits.float().flatten(0,1),targets.flatten())
    return gold_tree(result.logits,digits,gold)

def gold_tree(z,digits,gold):
    a,b=gold//10,gold%10
    root=z[:,0].index_select(1,digits[:8]).float()
    child=z[:,1].index_select(1,digits).float()
    mask=(a[:,None]==7) & (torch.arange(10,device=z.device)[None,:]>=7)
    return F.cross_entropy(root,a)+F.cross_entropy(child.masked_fill(mask,-torch.inf),b)

def distributions(root,child,digits):
    # root [N,V], child [N,8,V]. digit-only token codes 00 through 76.
    root8=root.index_select(1,digits[:8]).float()
    ten=child.index_select(2,digits).float()
    allowed=torch.arange(80,device=root.device).reshape(8,10)<77
    cond=ten.masked_fill(~allowed,-torch.inf).log_softmax(-1)
    log_group=root8.log_softmax(-1)
    logp=(log_group[:,:,None]+cond).flatten(1)[:,:77]
    # Root full-vocabulary log normalizer cancels in the last softmax.
    raw=(root8[:,:,None]+ten-torch.logsumexp(child.float(),dim=-1,keepdim=True)).flatten(1)[:,:77].log_softmax(-1)
    sizes=allowed.sum(-1).float().log()
    fixed=((root8+sizes).log_softmax(-1)[:,:,None]+cond).flatten(1)[:,:77]
    return dict(tree=logp,raw2=raw,corrected=fixed,group=log_group)

@torch.inference_mode()
def predict(model,x,mask,digits):
    pre=model(input_ids=x,attention_mask=mask,position_ids=pos(mask),use_cache=True,logits_to_keep=1)
    cache=pre.past_key_values
    cache.batch_repeat_interleave(8)
    tokens=digits[:8].repeat(len(x)).reshape(-1,1)
    m=F.pad(mask.repeat_interleave(8,0),(0,1),value=1)
    out=model(input_ids=tokens,attention_mask=m,position_ids=pos(m)[:, -1:],past_key_values=cache,
              use_cache=True,logits_to_keep=1)
    return distributions(pre.logits[:,-1],out.logits.reshape(len(x),8,-1),digits)

@torch.inference_mode()
def generate(model,x,mask,tok):
    # Greedy full-vocabulary decoding. No candidate constraint. Score all tokens up to and including EOS.
    stop=model.generation_config.eos_token_id
    stop=set(stop if isinstance(stop,(list,tuple)) else [stop])
    stop.add(tok.eos_token_id)
    cache=None
    texts=[[] for _ in range(len(x))]
    logp=[0.]*len(x)
    done=[False]*len(x)
    for i in range(6):
        out=model(input_ids=x,attention_mask=mask,position_ids=pos(mask)[:,-x.shape[1]:],
                  past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=out.past_key_values
        best,ids=out.logits[:,-1].float().log_softmax(-1).max(-1)
        for j,(v,p) in enumerate(zip(ids.tolist(),best.tolist())):
            if done[j]:continue
            logp[j]+=p
            if v in stop:done[j]=True
            else:texts[j].append(v)
        if all(done):break
        x=ids[:,None]
        mask=F.pad(mask,(0,1),value=1)
    decoded=tok.batch_decode(texts,skip_special_tokens=False)
    return [(int(s.strip()) if re.fullmatch(r'(?:[0-6][0-9]|7[0-6])',s.strip()) else -1,s,math.exp(lp))
            for s,lp in zip(decoded,logp)]

def metrics(y,pred,conf):
    # Bin 15 includes confidence=1. An invalid prediction is a false negative for the gold class.
    y,pred,conf=y.cpu(),pred.cpu(),conf.cpu().double()
    hit=y.eq(pred)
    tp=torch.bincount(y[hit],minlength=77)
    denom=torch.bincount(y,minlength=77)+torch.bincount(pred[pred>=0],minlength=77)
    f1=2*tp.double()/denom.clamp_min(1)
    bins=(conf*15).long().clamp(0,14)
    ece=torch.zeros(15,dtype=torch.float64).scatter_add_(0,bins,hit.double()-conf).abs().sum()/len(y)
    return dict(n=len(y),accuracy=hit.double().mean().item(),macro_f1=f1.mean().item(),ece15=ece.item(),
                invalid=int((pred<0).sum()))

def summarize(preds,y):
    res={}
    for name in ('tree','raw2','corrected'):
        p=preds[name].cpu()
        assert torch.isfinite(p).all() and (p.exp().sum(-1)-1).abs().max()<1e-4
        score,idx=p.max(-1)
        res[name]=metrics(y,idx,score.exp())
        res[name]['nll']=F.nll_loss(p,y).item()
    group=preds['group'].cpu()
    res['root_nll']=F.nll_loss(group,y//10).item()
    res['units_nll']=res['tree']['nll']-res['root_nll']
    res['root_acc']=(group.argmax(-1)==y//10).float().mean().item()
    return res
