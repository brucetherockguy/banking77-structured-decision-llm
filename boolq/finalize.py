"""Bound to the active AutoDL clone. Score files are read only. No training or external writes."""
import csv,datetime,fcntl,hashlib,json,os,sys,time,traceback,subprocess
from pathlib import Path
import verify as v
BASE=Path('/root/autodl-tmp/banking77')
DIR=v.HERE
FLAG=DIR/'final_status.json'
names={'B':'Qwen3-1.7B 原模型','S':'原始 SFT','L':'原始 Tree','R':'随机 Tree','C':'集中 Tree','D':'分散 Tree','SC':'集中 SFT'}
def render(s):
    with (v.REPORT/'models.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    by={a['group']:a for a in s['groups']}
    seed_scores={g:[float(t['accuracy']) for t in rows if t['group']==g] for g in names}
    lines=['# BANKING77 后训练对 BoolQ 零样本判断的影响','',
        '本次核对了 19 个模型各 3,270 条逐题预测，共 62,130 条记录。候选固定为 Yes 和 No，2,033 题的正确答案是 Yes。未在 BoolQ 上更新权重、选点或调整阈值。','',
        '## 验证准确率','',
        '| 模型 | 种子 101 | 种子 102 | 种子 103 | 平均准确率 | 相对原模型 | 种子间标准差 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for g in names:
        r=by[g]
        per=' | '.join([f'{v*100:.2f}%' for v in seed_scores[g]]) if g!='B' else '— | — | —'
        sd=f"{100*r['accuracy_sd']:.2f} 个百分点" if g!='B' else '—'
        lines.append(f"| {names[g]} | {per} | {100*r['accuracy']:.2f}% | {r['delta_pp']:+.2f} 个百分点 | {sd} |")
    lines+=['','## 两类判断与置信度','',
            '| 模型 | Macro-F1 | Yes 预测比例 | Yes 召回率 | No 召回率 | 平衡准确率 | ECE |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for g in names:
        r=by[g]
        lines.append(f"| {names[g]} | {r['macro_f1']:.4f} | {r['yes_rate']:.2%} | {r['yes_recall']:.2%} | {r['no_recall']:.2%} | {r['balanced_accuracy']:.2%} | {r['ece15']:.4f} |")
    lines+=['','## 配对比较','',
        '准确率差按左项减右项计算，单位为百分点。以相同段落为一簇，保留同一段落中的所有问题作为整体。对每道题先求三个训练种子的答对比例，再做 2,000 次配对重采样。原模型只运行了一次。','',
        '| 左项 | 右项 | 差值 | 95% 区间 |','|---|---|---:|---:|']
    for p in s['paired']:
        lines.append(f"| {names[p['left']]} | {names[p['right']]} | {p['delta_pp']:+.2f} | [{p['low_pp']:+.2f}, {p['high_pp']:+.2f}] |")
    lines+=['','## 解读范围','',
        '各组均用同一提示、同一分词器和同一二分类规则。相近的点估计应结合逐个种子的变化与区间判断。区间只反映这些固定权重在不同段落抽样下的波动，组间为探索性多重比较。训练种子与映射种子配对变化，不能单独识别各自的影响。',
        '','逐题输出及并列判定的敏感性详见 models.csv 和 eval_v1。评估协议、数据版本与候选判定规则详见 protocol.md。BANKING77 一栏使用开发集选点结果，官方测试集仍然封存。']
    (v.REPORT/'BoolQ-结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
def log(stage,**fields):
    state={'time':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'stage':stage,**fields}
    v.save(FLAG,state)
    with (DIR/'final_events.jsonl').open('a') as f:print(json.dumps(state,ensure_ascii=False),file=f)
    print(json.dumps(state,ensure_ascii=False),flush=True)
def bound():
    v.req(Path.cwd()==BASE and v.sha('/proc/sys/kernel/random/boot_id').startswith('c21308cc6489f688f7'),'different server')
    v.req(v.sha('/usr/bin/shutdown')=='0358e83eeeaf542aa98f64ba9e339c91df46f1e025892d52dba159f4fb1cf027','unexpected platform wrapper')
    v.req(v.sha(DIR/'evaluate.py')=='1a837d0e6359ecd82c47eaa90fbb564b0212562236749359e569d5931bb3d29b' and
          v.sha(DIR/'verify.py')=='127ce830628e888ab2c8edc99d26f5a4e0277e7e79ecfd90495d8406403d7c30','changed code')
def active():
    return subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,timeout=15,check=True).stdout.strip()
def stop():
    return any(p.exists() for p in [Path('PAUSE'),DIR/'STOP',DIR/'NO_SHUTDOWN'])
def finalize():
    log('waiting_for_inference',pid=os.getpid())
    while True:
        st=v.read(v.D/'state.json')
        if st['phase']=='predictions_complete':break
        v.req(st['phase']!='failed','evaluation failed')
        v.req(time.time()-(v.D/'state.json').stat().st_mtime<600,'no progress for 10 minutes')
        time.sleep(3)
    with Path('runs/gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        bound()
        v.req(st['models']==19 and st['predictions']==62130,'unfinished')
        log('verifying')
        summary=v.scan(True)
        render(summary)
        v.pack()
        good=v.read(DIR/'complete.json')
        v.req(good['n']==19 and good['rows']==62130 and good['sha256']==v.sha(v.ARCHIVE),'bad final archive')
        log('archive_verified',models=19,sha256=good['sha256'],bytes=good['bytes'])
        # Leave a brief window to read the aggregate summary while the instance is still available.
        time.sleep(45)
        if stop() or active():
            log('kept_on',reason='user override or GPU in use');return
        bound()
        v.req(v.sha(v.ARCHIVE)==good['sha256'] and v.read(v.D/'state.json')['phase']=='predictions_complete','result changed')
        if stop() or active():
            log('kept_on',reason='user override or GPU in use');return
        with (DIR/'shutdown.request').open('x') as f:f.write(good['sha256']+'\n')
        log('shutdown_requested',models=19)
        os.sync()
        subprocess.run(['/usr/bin/bash','/usr/bin/shutdown'],check=True)
        log('shutdown_command_returned',models=19)
if __name__=='__main__':
    bound()
    if sys.argv[1:]==['preview']:
        print('AutoDL 27458, 19 models, all 62130 rows verified before archive, then /usr/bin/shutdown if idle')
        print(v.read(v.D/'state.json'))
        print('active pids',active())
        v.scan(False)
    elif sys.argv[1:]==['watch']:
        v.req(not FLAG.exists() and not (DIR/'shutdown.request').exists() and not v.ARCHIVE.exists(),'already initiated')
        with (DIR/'watch.lock').open('x') as lock:
            try:finalize()
            except BaseException as e:
                log('stopped',reason=str(e)[:350]);traceback.print_exc();raise
    else:raise SystemExit('Specify preview or watch')
