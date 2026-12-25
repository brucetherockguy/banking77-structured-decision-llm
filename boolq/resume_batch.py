"""Supplement for the last model. Same 80 fixed BF16 batches. The diagnostic uses the FP32 reference on the flagged row."""
from evaluate import *
import diagnostic as dx
import verify as v
import finalize as fin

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
    require(math.isfinite(diff) and diff==1.5 and bat[0,:2].tolist()==probe['bf16']['batch_logits']
            and solo[0,:2].tolist()==probe['bf16']['single_logits'],'BF16 diagnostic not reproducible')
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
if __name__=='__main__':
    with Path('runs/gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,ys,batches=dx.setup()
        probe=v.read(DIR/'precision_probe.json')
        require(probe['fp32']['index']==probe['bf16']['index']==batches[len(batches)//2][0][0],'different input')
        require(probe['fp32']['margin_difference']<0.005 and
            all(probe['fp32'][k][1]>probe['fp32'][k][0] for k in ['batch_logits','single_logits']),'FP32 reference failed')
        v.scan(False)
        last=rows[-1]
        require(last['run']=='1.7B_SC_C43_s103','run mismatch')
        require(all((OUT/(r['run']+'.json')).is_file() for r in rows[:-1]) and
                not any((OUT/(last['run']+s)).exists() for s in ['.json','.csv','.tmpcsv']),'invalid run list')
        try:
            mark('resuming',reason='FP32 reference matched; preserve original BF16 protocol for all',probe=probe)
            evaluate(last,ys,batches,19)
            mark('predictions_complete',models=19,predictions=62130,resumed=True)
        except BaseException as ex:
            mark('failed',error=str(ex)[:360]);raise
