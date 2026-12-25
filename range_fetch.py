"""Complete a partial Qwen shard using byte ranges and SHA256 validation."""
from pathlib import Path
import json,os,sys,hashlib,subprocess
from concurrent.futures import ThreadPoolExecutor

def complete(name,filename):
    assert Path(filename).name==filename and filename.endswith('.safetensors')
    d=Path('models')/name
    record=next(r for r in json.loads((d/'files.json').read_text())['Data']['Files'] if r['Path']==filename)
    size=record['Size']
    target=d/filename
    if target.exists():return
    buf=d/(filename+'.part')
    work=d/(filename+'.ranges')
    work.mkdir(exist_ok=True)
    url=f'https://www.modelscope.cn/models/Qwen/{name}/resolve/master/{filename}'
    first=(buf.stat().st_size if buf.exists() else 0)//(1024*1024)*1024*1024
    block=64*1024*1024
    def part(off):
        n=min(block,size-off)
        path=work/str(off)
        if not path.exists() or path.stat().st_size!=n:
            subprocess.run(['curl','-fsSL','--retry','4','--retry-all-errors','--range',f'{off}-{off+n-1}',
                            '--max-time','240','--connect-timeout','15',url,'-o',str(path)],check=True)
        if path.stat().st_size!=n:raise RuntimeError(f'Bad range {off}')
        print('range',off,n,'ok',flush=True)
        return path
    h=hashlib.sha256()
    tmp=work/'merged'
    with ThreadPoolExecutor(8) as pool,tmp.open('wb') as out:
        def write(x):
            h.update(x)
            out.write(x)
        if first:
            with buf.open('rb') as f:
                for _ in range(first//(1024*1024)):write(f.read(1024*1024))
        for p in pool.map(part,range(first,size,block)):write(p.read_bytes())
    assert tmp.stat().st_size==size and h.hexdigest()==record['Sha256']
    if not target.exists():tmp.rename(target)
    print('verified',filename,flush=True)
    for p in work.iterdir():
        if p.name.isnumeric():p.unlink()
    if buf.exists() and buf.stat().st_size<size:buf.unlink()
if __name__=='__main__':complete(sys.argv[1],sys.argv[2])
