"""Read-only status of the BANKING77 work directory. This script never initializes CUDA."""
import csv
import json
from pathlib import Path
from datetime import datetime
def read(p):
    if p.is_file():return json.loads(p.read_text())
    return {}
def report(root=Path('runs')):
    rows=[]
    for p in sorted(root.glob('*/manifest.json')):
        d=p.parent
        cfg=read(p)['args']
        events=[]
        for line in (d/'events.jsonl').read_text().splitlines():
            try:events.append(json.loads(line))
            except ValueError:continue
        last=events[-1] if events else {}
        steps=[e for e in events if e['event']=='step']
        speed=[e['train_examples_sec'] for e in steps if e['step']>=5]
        sel=read(d/'selection.json')
        ok=(d/'done.json').is_file()
        selected=read(d/('dev'+str(sel.get('epoch',''))+'.json')) if cfg['mode']!='smoke' else {}
        row=dict(run=d.name,mode=cfg['mode'],complete=ok,event=last.get('event'),time=last.get('time'))
        if steps:
            row.update(step=steps[-1]['step'],total=steps[-1]['total'],loss=round(steps[-1]['loss'],5),
                       peak_GiB=max(e['peak_GiB'] for e in steps))
        if speed:
            median=sorted(speed)[len(speed)//2]
            row.update(train_rows_s=round(median,2))
            if not ok:row.update(remaining_train_min=round((row['total']-row['step'])*cfg['effective']/median/60,1))
        for method in ['tree','raw2','corrected','generation']:
            if method in selected:
                for k in ['accuracy','macro_f1','ece15','invalid']:
                    row[method+'_'+k]=round(selected[method][k],6)
        if sel:row['best_epoch']=sel['epoch']
        if cfg['mode']=='smoke':row['fit32_accuracy']=sel.get('value')
        rows.append(row)
    return rows
if __name__=='__main__':
    for state in sorted(Path('runs').glob('*.json')):
        print(state.name,read(state).get('event'),read(state).get('run',''))
    for row in report():print(json.dumps(row,ensure_ascii=False))
