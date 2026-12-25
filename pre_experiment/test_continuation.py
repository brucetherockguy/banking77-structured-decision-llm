"""Run the stopping rules and downstream table writers on synthetic data only."""
import contextlib, csv, json, os, shutil, sys, tempfile
from unittest.mock import patch
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root/'rtx'),str(root/'control')]
from next_stage import report,supervise as s,robust as b,readout as d,study
import autofinish18 as first
from next_stage.core import *
def put(p,v='x'):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(v if isinstance(v,str) else json.dumps(v))
def test():
    for p in ['data','results18','next_stage/report','next_stage/logs','boolq/inputs','boolq/eval_v1']:Path(p).mkdir(parents=True,exist_ok=True)
    for p in ['codebooks.json','split.csv']:shutil.copyfile(root/'rtx'/'data'/p,Path('data')/p)
    for p in ['run.py','decision.py','adapters.py','audit.py','launch.py','autofinish18.py',
              'results18/members.json','boolq/complete.json','boolq/inputs/source.json','boolq/inputs/validation.jsonl.gz',
              'boolq/eval_v1/manifest.json','data/summary.json','data/train.csv','data/pilot.json']:put(p)
    for n in ['plan.json','controls.log','verified_controls.json','probe.log','protocol.md']:put(OUT/n)
    with (root/'rtx'/'run_matrix.csv').open(encoding='utf-8-sig') as f:
        old=[r for r in csv.DictReader(f) if r['model']=='1.7B' and r['tier']=='main']
    with open('results18/summary.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['run','group','seed','book'])
        for r in old:w.writerow([r['run_id'],r['group'],r['train_seed'],r['codebook']])
    books,labels,dev=first.dataset()
    assert len(study.all_rows())==45
    for r in study.all_rows():
        path=Path(r['folder'])/r['run']
        names=sorted(labels,key=books[r['book']].get)
        put(path/'manifest.json',dict(label_by_code=names))
        put(path/'best/adapter_model.safetensors')
        put(path/'done.json',dict(training_wall_s=1))
        put(path/'dev2.json',dict(tree=dict(nll=.1,ece15=.04)))
        pairs=[]
        for ix,name in dev.items():
            c=names.index(labels[name])
            pairs.append(dict(row_id=ix,gold=c,tree=c,tree_confidence=.95,generation=-1,generation_confidence=0.))
        p=d.DEST/(r['run']+'.jsonl')
        put(p,'\n'.join(map(json.dumps,pairs)))
        put(p.with_suffix('.json'),dict(**r,epoch=2,n=770,tree_ms_per_sample=1,gen_ms_per_sample=2,
            root_nll=.1,units_nll=.1,root_accuracy=1.,max_logp_delta=0.,reload_changed=0,dev_selected_macro_f1=1.,
            sha256=digest(p),weights_sha256=digest(path/'best/adapter_model.safetensors'),**d.summarize(pairs)))
    ys=[0,1,1,0,1]
    proto={k:dict(candidates=[0,1]) for k in b.PROMPTS}
    put(OUT/'probe.json',dict(summaries=proto))
    put(b.DEST/'protocol.json',proto)
    with patch.object(b,'N',len(ys)),patch.object(b,'cases',return_value=[dict(answer=y) for y in ys]):
        for r,keys in b.plan():
            for k in keys:
                p=b.path_for(r,k)
                p.parent.mkdir(exist_ok=True,parents=True)
                scores=[[1-y,y,y,1.] for y in ys]
                b.save_scores(p,ys,scores)
                put(p.with_suffix('.json'),dict(**r,sha256=digest(p),
                    adapter_sha256=digest(Path(r['folder'])/r['run']/'best/adapter_model.safetensors') if r['folder'] else None,
                    **b.metrics(scores,ys,[0,1],scores)))
        report.finish()
    print('Paired metrics, groups, bootstrap tables and 146 BoolQ prediction files OK on simulated inputs')
    put(OUT/'verified_train.json',controls()+study.extras())
    with patch.object(os,'sync',create=True):
        h=s.pack()
        assert h==digest(s.ARCHIVE)
        print('Archive and roundtrip member verification passed')
        info=dict(boot='fake',source_hashes=s.sources())
        with patch.object(s,'check',side_effect=lambda r:r),patch.object(s,'check_host'),patch.object(s,'pack',return_value=h) as pack,patch.object(s,'gpu',return_value='') as gpu,patch.object(s.time,'sleep'),patch.object(s.subprocess,'run') as power:
            for p in [Path('PAUSE'),OUT/'STOP',OUT/'NO_SHUTDOWN']:
                put(p)
                try:s.finish(info)
                except ValueError:pass
                power.assert_not_called()
                p.unlink()
            gpu.return_value='235'
            try:s.finish(info)
            except ValueError:pass
            power.assert_not_called()
            gpu.return_value=''
            pack.return_value='bad'
            try:s.finish(info)
            except ValueError:pass
            power.assert_not_called()
            pack.return_value=h
            s.finish(info)
            power.assert_called_once_with(['/usr/bin/bash','/usr/bin/shutdown'],check=True)
            print('Shutdown simulation only: PAUSE, STOP, NO_SHUTDOWN, other GPU process and bad archive blocked shutdown.')
if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=root) as td,contextlib.chdir(td):test()
