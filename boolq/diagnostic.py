"""Resume the identical, fixed BF16 scoring pipeline after a batch sensitivity diagnostic. No score selection."""
import csv,fcntl,gc,hashlib,json,math,os,sys,time,traceback
from pathlib import Path
import torch, numpy as np
from transformers import AutoModelForCausalLM
import evaluate as e, verify as v, finalize as fin
HERE=e.DIR
D=e.OUT
R=v.REPORT
def dual(model,batches):
    g,x,m,p=batches[len(batches)//2]
    pair=e.forward(model,x,m,p)[0,:2]
    solo=e.forward(model,x[:1,m[0].bool()],m[:1,m[0].bool()],p[:1,m[0].bool()])[0,:2]
    delta=abs((pair[1]-pair[0])-(solo[1]-solo[0])).item()
    return dict(index=g[0],batch_logits=pair.tolist(),single_logits=solo.tolist(),margin_difference=delta)
def fp_model(r):
    b=AutoModelForCausalLM.from_pretrained(str(e.MODEL),dtype=torch.float32,device_map=None,local_files_only=True,attn_implementation='sdpa',use_safetensors=True).to('cuda')
    if r['group']!='B':b=e.restore(b,Path('runs')/r['run']/'best')
    return b.eval().requires_grad_(False)
def setup():
    fin.bound()
    torch.set_num_threads(4)
    e.transformers.set_seed(42)
    runs,hh=e.validate()
    manifest=v.read(D/'manifest.json')
    tok=e.AutoTokenizer.from_pretrained(str(e.MODEL),local_files_only=True)
    ys,batches,hints=e.prepare(tok)
    e.require(runs==manifest['runs'] and hh==manifest['base_hashes'] and hints==manifest['protocol'],'protocol mismatch')
    return runs,ys,batches
def compare():
    runs,y,batches=setup()
    last=runs[-1]
    bf=e.restore(e.load_base(str(e.MODEL)),Path('runs')/last['run']/'best')
    gap=dual(bf,batches)
    print('BF16',gap,flush=True)
    del bf;gc.collect();torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    fp=fp_model(last)
    reference=dual(fp,batches)
    print('FP32',reference,flush=True)
    v.save(HERE/'precision_probe.json',dict(bf16=gap,fp32=reference))
if __name__=='__main__' and sys.argv[1:]==['probe']:
    with Path('runs/gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        compare()
