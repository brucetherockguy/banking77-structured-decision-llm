"""Single GPU BANKING77 pilot, baseline and reproducible LoRA finetuning."""
import argparse, csv, hashlib, json, math, os, random, sys, time
from pathlib import Path
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
os.environ.setdefault("HF_HUB_OFFLINE","1")
import torch
import transformers, peft
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel
from decision import *
from adapters import restore

def write(p,obj):
    temp=p.with_suffix('.new')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    temp.replace(p)

def tick():
    torch.cuda.synchronize()
    return time.monotonic()

def emit(**kw):
    row=dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**kw)
    print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
    with (directory/'events.jsonl').open('a') as f:
        f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')

def load_base(path):
    return AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                attn_implementation='sdpa',use_safetensors=True).to('cuda')

@torch.inference_mode()
def evaluate(model,rows,codec,digits,name,with_gen=False):
    model.eval()
    t0=tick()
    batches=[rows[i:i+args.eval_batch] for i in range(0,len(rows),args.eval_batch)]
    ys=[]; outputs=[]
    for chunk in batches:
        x,m,y=batch(chunk,codec.tok.pad_token_id,'cuda')
        preds=predict(model,x,m,digits)
        outputs.append({k:v.cpu() for k,v in preds.items()})
        ys.append(y.cpu())
    t1=tick()
    y=torch.cat(ys)
    preds={k:torch.cat([d[k] for d in outputs]) for k in outputs[0]}
    summary=summarize(preds,y)
    summary['tree_examples_sec']=len(rows)/(t1-t0)
    gens=[]
    if with_gen:
        start=tick()
        for chunk in batches:
            x,m,_=batch(chunk,codec.tok.pad_token_id,'cuda')
            gens.extend(generate(model,x,m,codec.tok))
        summary['gen_examples_sec']=len(rows)/(tick()-start)
        summary['generation']=metrics(y,torch.tensor([g[0] for g in gens]),torch.tensor([g[2] for g in gens]))
    write(directory/(name+'.json'),summary)
    # Scores always in code order; the run manifest records the inverse label mapping.
    with (directory/(name+'.jsonl')).open('w') as f:
        for i,(row,_,target) in enumerate(rows):
            rec={'row_id':row,'gold_code':target,**{k:v[i].tolist() for k,v in preds.items()}}
            if gens:rec['gen_code'],rec['generated_text'],rec['gen_confidence']=gens[i]
            f.write(json.dumps(rec,ensure_ascii=False)+'\n')
    emit(event='eval',split=name,**summary)
    return summary,preds['tree']

def train(model,training,dev,codec,digits):
    smoke=args.mode=='smoke'
    cfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias='none',task_type='CAUSAL_LM',
                   target_modules=['q_proj','k_proj','v_proj','o_proj','up_proj','down_proj','gate_proj'])
    model=get_peft_model(model,cfg)
    if args.checkpoint:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    params=[p for p in model.parameters() if p.requires_grad]
    assert all('lora_' in n for n,p in model.named_parameters() if p.requires_grad)
    batches=math.ceil(len(training)/args.effective)
    total=batches*args.epochs
    optimizer=torch.optim.AdamW(params,lr=args.lr,weight_decay=.01,fused=True)
    scheduler=get_cosine_schedule_with_warmup(optimizer,max(1,round(total*.05)),total)
    emit(event='train_start',n_train=len(training),n_dev=len(dev),trainable=sum(p.numel() for p in params),steps=total)
    t0=tick()
    best=-1
    step=0
    start=t0
    nseen=0
    for epoch in range(1,args.epochs+1):
        model.train()
        order=list(training)
        random.Random(args.seed+epoch).shuffle(order)
        # Same sort buckets for all groups, keeping random minibatch order within each epoch.
        groups=[]
        for i in range(0,len(order),args.effective*10):
            bucket=sorted(order[i:i+args.effective*10],key=lambda r:len(r[1]))
            groups.extend([bucket[j:j+args.effective] for j in range(0,len(bucket),args.effective)])
        random.Random(args.seed+1000+epoch).shuffle(groups)
        start=tick(); nseen=0
        for group in groups:
            step+=1
            optimizer.zero_grad(set_to_none=True)
            value=0.
            for j in range(0,len(group),args.micro):
                chunk=group[j:j+args.micro]
                x,m,y=batch(chunk,codec.tok.pad_token_id,'cuda')
                with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                    loss=train_loss(model,x,m,y,digits,codec.tok.eos_token_id,args.objective)
                weighted=loss*(len(chunk)/len(group))
                weighted.backward()
                value=value+weighted.detach()
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            nseen+=len(group)
            if step in (1,2,5,10) or step%10==0 or step==total:
                now=tick()
                emit(event='step',epoch=epoch,step=step,total=total,loss=value.item(),grad_norm=norm.item(),
                     train_examples_sec=nseen/(now-start),peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3),
                     elapsed_sec=round(now-t0,2),lr=scheduler.get_last_lr()[0])
                start=now;nseen=0
        if smoke and epoch not in (1,5,10,args.epochs):continue
        results,probs=evaluate(model,dev,codec,digits,('fit' if smoke else 'dev')+str(epoch))
        score=results['tree']['accuracy' if smoke else 'macro_f1']
        if score>best:
            best=score
            bestepoch=epoch
            model.save_pretrained(directory/'best',safe_serialization=True)
            write(directory/'selection.json',dict(epoch=epoch,criterion='fit_acc' if smoke else 'dev_macro_f1',value=score))
            if smoke:before=probs
        if smoke and score>=.96875:break
    if smoke:
        del optimizer,scheduler,model,params
        torch.cuda.empty_cache()
        restored=restore(load_base(args.model),directory/'best')
        check,after=evaluate(restored,dev,codec,digits,'reload')
        delta=(before-after).abs().max().item()
        if delta>0.01 or best<.90:raise RuntimeError(f'Overfit or reload failed: {best=}, {delta=}')
        emit(event='smoke_pass',train32_acc=best,max_reload_delta=delta)
    return dict(best_epoch=bestepoch,best_score=best,steps=step,training_wall_s=tick()-t0)

def main():
    torch.set_num_threads(4)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 CUDA GPU required')
    transformers.set_seed(args.seed)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    tok.padding_side='left'
    codec=Codec(tok,args.book)
    digits=torch.tensor(codec.digits,device='cuda')
    ds=dataset()
    model=load_base(args.model)
    info=dict(args=vars(args),label_by_code=[codec.labels[v] for v in codec.code_to_label],template=codec.template,
         versions=dict(torch=str(torch.__version__),transformers=transformers.__version__,peft=peft.__version__,cuda=torch.version.cuda),
         gpu=torch.cuda.get_device_name(),hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
             [Path('run.py'),Path('decision.py'),DATA/'split.csv',DATA/'codebooks.json',DATA/'train.csv',Path(args.model)/'config.json']})
    write(directory/'manifest.json',info)
    emit(event='loaded',gpu=info['gpu'],mode=args.mode,objective=args.objective,book=args.book,seed=args.seed)
    if args.mode=='base':
        rows=codec.encode(ds['dev'][:args.limit] if args.limit else ds['dev'])
        result,_=evaluate(model,rows,codec,digits,'dev',with_gen=True)
    else:
        if args.mode=='smoke':
            # 32 distinct intents, fit and re-evaluate on the same rows. This is purely an overfit check.
            by_class={}
            for r in ds['train']:by_class.setdefault(r[2],r)
            trainrows=codec.encode(random.Random(42).sample(list(by_class.values()),32))
            devrows=trainrows
        else:
            trainrows=codec.encode(ds['train'])
            devrows=codec.encode(ds['dev'])
        result=train(model,trainrows,devrows,codec,digits)
    result['peak_GiB']=torch.cuda.max_memory_allocated()/2**30
    write(directory/'done.json',result)
    emit(event='done',out=str(directory),peak_GiB=result['peak_GiB'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='models/Qwen3-1.7B')
    p.add_argument('--mode',choices=['base','smoke','train'],required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--objective',choices=['Tree','SFT'],default='Tree')
    p.add_argument('--book',default='L')
    p.add_argument('--micro',type=int,default=4)
    p.add_argument('--effective',type=int,default=32)
    p.add_argument('--eval-batch',type=int,default=4)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=101)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--checkpoint',action='store_true')
    args=p.parse_args()
    if args.mode=='smoke':
        args.epochs=24;args.lr=2e-4;args.effective=8
    assert min(args.epochs,args.effective,args.micro,args.eval_batch)>0
    directory=Path(args.out)
    directory.mkdir(parents=True,exist_ok=False)
    main()
