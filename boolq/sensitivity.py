"""Label-blind FP32 robustness check. Does not edit or select the BF16 predictions."""
import csv,fcntl,random,json,sys,torch,traceback,gc,time,os
from pathlib import Path
import numpy as np
import diagnostic as dx
import verify as v
import evaluate as e
import finalize as fin
H=e.DIR;D=e.OUT;R=v.REPORT
def check(r,lookup,lengths,ys,batches,common):
    name=r['run']
    with (D/(name+'.csv')).open() as f:pred=list(csv.DictReader(f))
    y=np.array(ys)
    m=np.array([float(t['logit_yes'])-float(t['logit_no']) for t in pred])
    near=np.flatnonzero(abs(m)<=1.5)
    idx=sorted(set(near.tolist())|set(common)|{3240},key=lambda i:(lengths[i],i))
    fp=dx.fp_model(r)
    info=dx.dual(fp,batches)
    v.req(info['margin_difference']<.01,'high precision batch check failed '+name)
    margins=np.full(len(y),np.nan)
    for j in range(0,len(idx),32):
        ids=idx[j:j+32]
        n=max(lengths[t] for t in ids)
        x=torch.stack([torch.nn.functional.pad(lookup[t],(n-lengths[t],0),value=dx.PAD) for t in ids])
        mask=(torch.arange(n,device='cuda')[None,:]>=n-torch.tensor([lengths[t] for t in ids],device='cuda')[:,None]).long()
        z=e.forward(fp,x,mask,(mask.cumsum(-1)-1).clamp_min(0))[:,:2]
        margins[ids]=(z[:,1]-z[:,0]).cpu().numpy()
    v.req(np.isfinite(margins[idx]).all(),'nonfinite reference')
    mix=m.copy();mix[near]=margins[near]
    acc=float(((m>0)==y).mean())
    sens=float(((mix>0)==y).mean())
    rec=dict(run=name,group=r['group'],seed=r['seed'],n_check=len(idx),n_near=len(near),
            near_flips=int(((m[near]>0)!=(margins[near]>0)).sum()),sample_n=len(common),
            sample_flips=int(((m[common]>0)!=(margins[common]>0)).sum()),
            primary=acc,near_rescored=sens,change_pp=100*(sens-acc),fp32_pad_margin_error=info['margin_difference'])
    print('FP32',name,len(idx),rec['near_flips'],rec['sample_flips'],round(rec['change_pp'],4),flush=True)
    with (R/'fp32_rows.csv').open('a',newline='') as f:
        writer=csv.writer(f)
        for i in idx:writer.writerow([name,i,ys[i],m[i],margins[i],int(abs(m[i])<=1.5),int(i in common)])
    del fp
    return rec
def perform():
    rows,ys,batches=dx.setup()
    dx.PAD=e.AutoTokenizer.from_pretrained(str(e.MODEL),local_files_only=True).pad_token_id
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    lookup={};lengths={}
    for g,x,mask,pos in batches:
        for t,i in enumerate(g):
            lookup[i]=x[t,mask[t].bool()]
            lengths[i]=lookup[i].numel()
    common=random.Random(101).sample(range(3270),128)
    v.req(v.read(D/'state.json')['phase']=='predictions_complete','wait for primary results')
    R.mkdir(exist_ok=True)
    with (R/'fp32_rows.csv').open('x') as f:f.write('run,row_id,gold,bf16_margin,fp32_margin,near,common_sample\n')
    recs=[]
    for r in rows:
        v.req(not (H/'STOP').exists() and not Path('PAUSE').exists(),'paused')
        recs.append(check(r,lookup,lengths,ys,batches,common))
        v.write_table(R/'fp32_checks.csv',recs)
        gc.collect();torch.cuda.empty_cache()
    return recs
def document(recs):
    import statistics
    groups={g:[t for t in recs if t['group']==g] for g in v.G}
    report=['# 浮点精度复核','',
    '以完整的固定批次 BF16 评估为主结果。BF16 的有限精度会影响接近决策边界的题。最后一个检查点首批诊断触发暂停，抽查行号 3240 的 BF16 批量与单条选择分别为 No 和 Yes。FP32 关闭 TF32 后两次均为 Yes，候选分差的变化为 0.00019。确认该现象可复现后，最后一组保留与其他模型相同的批次、精度、提示、候选和判定规则。未按对错修改任何主结果。','',
    '作为事后敏感性检查，对所有模型复算绝对分差不超过 1.5 的样本及种子 101 抽取的统一 128 题。按候选分差筛选，不使用金标准标签选题。下表只将低分差样本换成 FP32 结果，其余维持 BF16。它衡量边界样本对主结果的影响，并非全量 FP32 评估。','',
    '| 组 | BF16 | 低分差题改为 FP32 | 变化（百分点） |','|---|---:|---:|---:|']
    for g,vv in groups.items():
        a,b,c=[statistics.mean(q[k] for q in vv) for k in ['primary','near_rescored','change_pp']]
        report.append(f'| {fin.names[g]} | {a:.3%} | {b:.3%} | {c:+.3f} |')
    report+=['','逐题差值见 fp32_rows.csv。fp32_checks.csv 给出各模型的翻转数和精度变化。小于此量级的组间差距需谨慎解释。','',
             '## 补充脚本','', '在项目副本内可按下列顺序复核数值问题。最初脚本的失败状态、诊断记录及统一评分结果均保留在原始日志中。以下文件位于 boolq 目录。fin 函数包含原云端实例专用的收尾逻辑，复现实验只需运行比较和汇总部分。']
    for f in ['diagnostic.py','resume_batch.py','sensitivity.py','finalize.py']:
        report+=['','### '+f,'','```python',(H/f).read_text(),'```']
    (R/'精度复核.md').write_text('\n'.join(report)+'\n')
    for f in ['precision_probe.json','resume.log','probe.log']:
        if (H/f).exists():(R/(f+'.md')).write_text('```text\n'+(H/f).read_text()+'\n```\n')
if __name__=='__main__':
    try:
        with Path('runs/gpu.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fin.bound()
            fin.log('numerical_audit')
            recs=perform()
            document(recs)
            fin.log('numerics_verified',models=len(recs))
    except BaseException as err:
        fin.log('stopped',reason=str(err)[:250]);traceback.print_exc();raise
