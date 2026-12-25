"""Numerical and integration checks, including a tiny random Qwen3, no pretrained weights."""
import argparse, json, sys
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from decision import Codec, dataset, load_json, batch, pos, gold_tree, distributions, train_loss, predict, generate, metrics
sys.path.insert(0,str(Path(__file__).resolve().parent/'tests'))
from reference_decision import score77, correct_last_branch

def check():
    torch.manual_seed(101)
    d=torch.tensor([11,3,10,9,5,31,19,13,0,2])
    r=torch.randn(77,37,requires_grad=True)
    c=torch.randn(77,8,37,requires_grad=True)
    dist=distributions(r,c,d)
    for i in (0,11,69,70,76):
        tree,raw=score77(r[i].tolist(),c[i].tolist(),d.tolist())
        for k,z in [('tree',tree),('raw2',raw),('corrected',correct_last_branch(tree))]:
            torch.testing.assert_close(dist[k][i],torch.tensor(z),atol=2e-6,rtol=1e-6)
    y=torch.arange(77)
    full=F.nll_loss(dist['tree'],y)
    path=gold_tree(torch.stack((r,c[y,y//10]),dim=1),d,y)
    torch.testing.assert_close(path,full)
    for a,b in zip(torch.autograd.grad(path,(r,c)),torch.autograd.grad(full,(r,c))):
        torch.testing.assert_close(a,b)
    assert metrics(y,y,torch.ones(77))['macro_f1']==1
    assert metrics(y,torch.full_like(y,-1),torch.ones(77))['invalid']==77
    print('Reference, normalization, gradients and metrics OK')
    cfg=Qwen3Config(vocab_size=90,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,
        num_key_value_heads=2,head_dim=8,intermediate_size=48,eos_token_id=89,pad_token_id=88)
    small=Qwen3ForCausalLM(cfg).eval()
    x,m,g=batch([(0,[5,6],0),(1,[6,7,8,9],76)],88,'cpu')
    fast=predict(small,x,m,d)
    branches=[]
    for digit in d[:8]:
        xx=torch.cat([x,digit.expand(len(x),1)],1)
        mm=F.pad(m,(0,1),value=1)
        branches.append(small(input_ids=xx,attention_mask=mm,position_ids=pos(mm),use_cache=False).logits[:,-1])
    root=small(input_ids=x,attention_mask=m,position_ids=pos(m),use_cache=False).logits[:,-1]
    slow=distributions(root,torch.stack(branches,dim=1),d)
    for key in fast:torch.testing.assert_close(fast[key],slow[key],atol=2e-5,rtol=1e-5)
    for obj in ('Tree','SFT'):
        loss=train_loss(small,x,m,g,d,89,obj)
        if obj=='Tree':torch.testing.assert_close(loss,F.nll_loss(fast['tree'],g))
        else:
            target=torch.tensor([[11,11,89],[13,19,89]])
            xx=torch.cat((x,target),1)
            mm=F.pad(m,(0,3),value=1)
            labels=torch.cat((torch.full_like(x,-100),target),1)
            direct=small(input_ids=xx,attention_mask=mm,position_ids=pos(mm),labels=labels,use_cache=False)
            torch.testing.assert_close(loss,direct.loss)
        loss.backward()
        assert torch.isfinite(small.model.embed_tokens.weight.grad).all()
        small.zero_grad()
    print('Tiny Qwen3 cache vs 8 branches, both objectives and backward OK')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tokenizer',default='models/Qwen3-1.7B')
    args=ap.parse_args()
    torch.set_num_threads(2)
    check()
    data=dataset()
    t=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    for key in load_json('codebooks.json'):
        co=Codec(t,key)
        rows=co.encode(data['dev'][:16])
        for (idx,p,g),(_,_,name) in zip(rows,data['dev']):
            assert co.labels[co.code_to_label[g]]==name
    rows=Codec(t,'L').encode(data['train'])
    print('Ten mappings checked; train',len(rows),'tokens',sum(len(r[1])+3 for r in rows),
          'longest',max(len(r[1])+3 for r in rows))
    print('CHECK_OK')
