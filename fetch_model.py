"""Download only Qwen public weights, tokenizer and config. Check hashes before use."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess, sys, json, hashlib
name=sys.argv[1] if len(sys.argv)>1 else 'Qwen3-1.7B'
assert name in ['Qwen3-1.7B','Qwen3-0.6B','Qwen3-4B']
dst=Path('models')/name
dst.mkdir(exist_ok=True,parents=True)
def get(url,path):
    subprocess.run(['curl','-fsSL','--connect-timeout','12','--max-time','900','--retry','3','--retry-all-errors','--output',str(path),url],check=True)
meta=dst/'files.json'
get(f'https://www.modelscope.cn/api/v1/models/Qwen/{name}/repo/files?Revision=master&Recursive=true',meta)
def fetch(i):
    k=i['Path']
    if k not in ['vocab.json','merges.txt','model.safetensors.index.json','generation_config.json','config.json','tokenizer.json','tokenizer_config.json','LICENSE'] and not (k.startswith('model') and k.endswith('.safetensors') and '/' not in k):return
    target=dst/k
    def valid(p):
        if not p.is_file() or p.stat().st_size!=i['Size']:return False
        dig=hashlib.sha256()
        with p.open('rb') as f:
            for buf in iter(lambda:f.read(2**22),b''):dig.update(buf)
        return dig.hexdigest()==i['Sha256']
    if valid(target):return
    print('fetch',k,i['Size'],flush=True)
    tmp=dst/(k+'.part')
    get(f'https://www.modelscope.cn/models/Qwen/{name}/resolve/master/{k}', tmp)
    if not valid(tmp):raise RuntimeError(f'Checksum mismatch: {k} ({tmp.stat().st_size})')
    tmp.replace(target)
    print('verified',k,flush=True)
with ThreadPoolExecutor(4) as pool:
    list(pool.map(fetch,json.loads(meta.read_text())['Data']['Files']))
if not list(dst.glob('*.safetensors')):raise RuntimeError('No model weights')
print('MODEL_OK',name,flush=True)
