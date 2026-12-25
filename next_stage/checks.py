"""Small numerical tests. No pretrained model weights needed."""
import torch
import torch.nn.functional as F
from decision import train_loss, batch, load_json
from .study import make_loss, controls, extras, SEEDS

def check():
    torch.set_num_threads(2)
    torch.manual_seed(101)
    digits=torch.tensor([23,2,8,9,15,4,20,13,21,28])
    y=torch.arange(77)
    x,m,_=batch([(i,[1,2,3][:1+i%3],i) for i in range(77)],0,'cpu')
    z=torch.randn(77,3,32,requires_grad=True)
    class TestModel:
        def __call__(self,input_ids,attention_mask,position_ids,use_cache,logits_to_keep):
            k=logits_to_keep
            assert input_ids.shape==attention_mask.shape==position_ids.shape==(77,x.shape[1]+k-1)
            assert torch.equal(input_ids[:,x.shape[1]],digits[y//10])
            if k==3:assert torch.equal(input_ids[:,-1],digits[y%10])
            self.logits=z[:,:k]
            return self
    args=TestModel(),x,m,y,digits,30
    s=train_loss(*args,'SFT')
    tree=train_loss(*args,'Tree')/2
    refs=[F.cross_entropy(z[:,i],digits[code]) for i,code in enumerate([y//10,y%10])]
    def check_loss(a,b):
        torch.testing.assert_close(a,b)
        grad=lambda l:torch.autograd.grad(l,z,retain_graph=True)[0]
        torch.testing.assert_close(grad(a),grad(b))
    check_loss(make_loss(None)(*args,'SFT2'),sum(refs)/2)
    for w in (0.,.25,.50,.75,1.):
        check_loss(make_loss(w)(*args,'Hybrid'),(1-w)*s+w*tree)
    books=load_json('codebooks.json')
    rows=controls()+extras()
    assert len({r['run'] for r in rows})==len(rows)==27
    for r in rows:
        assert r['book'] in books and (r['book']=='L' or int(r['book'][1:])==SEEDS[r['seed']])
    assert len({r['group'] for r in rows})==9
    for group in set(r['group'] for r in rows):
        assert sorted(r['seed'] for r in rows if r['group']==group)==list(SEEDS)
    print('Passed all 77 codes, loss values and gradients, 27 unique training configurations.',flush=True)

if __name__=='__main__':check()

def tiny_model():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from decision import gold_tree
    from .robust import metrics,N
    from .readout import summarize
    cfg=Qwen3Config(vocab_size=90,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,
        num_key_value_heads=2,head_dim=8,intermediate_size=48,eos_token_id=89,pad_token_id=88)
    model=Qwen3ForCausalLM(cfg).eval()
    digits=torch.tensor([11,3,10,9,5,31,19,13,0,2])
    x,m,y=batch([(0,[5,6],0),(1,[6,7,8,9],76)],88,'cpu')
    args=model,x,m,y,digits,89
    for obj,w in [('Hybrid',.25),('Hybrid',.50),('Hybrid',.75),('SFT2',None)]:
        value=make_loss(w)(*args,obj)
        if w:
            expected=(1-w)*train_loss(*args,'SFT')+w*train_loss(*args,'Tree')/2
            torch.testing.assert_close(value,expected,atol=1e-5,rtol=1e-5)
        value.backward()
        assert torch.isfinite(value) and torch.isfinite(model.model.embed_tokens.weight.grad).all()
        model.zero_grad()
    ys=[i%2 for i in range(N)]
    raw=[[1-y,y,0,1.] for y in ys]
    ref=[[y,1-y,0,1.] for y in ys]
    s=metrics(raw,ys,[0,1],ref)
    assert s['accuracy']==s['macro_f1']==s['flip_rate']==1. and s['wrong_to_right']==N
    toy=[dict(row_id=i,gold=i%77,tree=i%77,generation=-1,tree_confidence=1.,generation_confidence=0.) for i in range(770)]
    result=summarize(toy)
    assert result['recovered_invalid']==770 and result['tree']['accuracy']==1 and result['generation']['invalid']==770
    print('Tiny Qwen3 forward/backward, BoolQ paired changes and greedy-invalid metrics passed.',flush=True)

if __name__=='__main__':tiny_model()
