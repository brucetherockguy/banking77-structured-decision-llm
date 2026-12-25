"""CPU-only preflight in the production Python environment."""
from . import robust as b
from .core import *
from .study import *
from .checks import check,tiny_model

def main():
    import torch
    require(not torch.cuda.is_available(),'use CPU for preflight')
    identity()
    check()
    tiny_model()
    plan=b.plan()
    assert len(plan)==46 and sum(len(keys) for r,keys in plan)==146 and sum(b.cached(r) for r,keys in plan)==19
    tok,ys,variants=b.prepare_all()
    for r,keys in plan:
        if b.cached(r):b.baseline(r,ys)
    result=dict(models=len(plan),existing=19,new=127,train=len(controls()+extras()),
                summaries={k:v[0] for k,v in variants.items()})
    write(OUT/'probe.json',result)
    print('PROBE_OK',len(plan),'models, verified full token boundaries, 19 matching baselines',flush=True)

if __name__=='__main__':main()
