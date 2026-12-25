"""Retrieve only google/boolq validation, verify pinned LFS SHA-256 and export deterministic JSONL gzip."""
from pathlib import Path
import gzip,hashlib,json,subprocess
import pyarrow as pa, pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parent
REV='35b264d03638db9f4ce671b711558bf7ff0f80d5'
SHA='52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8'
URL=f'https://huggingface.co/datasets/google/boolq/resolve/{REV}/data/validation-00000-of-00001.parquet'
data=subprocess.check_output(['curl','--connect-timeout','12','--max-time','50','--retry','1','-fsSL',URL])
assert hashlib.sha256(data).hexdigest()==SHA
rows=pq.read_table(pa.BufferReader(data),columns=['passage','question','answer']).to_pylist()
assert len(rows)==3270 and all(type(r['answer'])==bool and r['passage'] and r['question'] for r in rows)
out=(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows)).encode()
(ROOT/'validation.jsonl.gz').write_bytes(gzip.compress(out,mtime=0))
meta=dict(source=URL,revision=REV,parquet_sha256=SHA,jsonl_sha256=hashlib.sha256(out).hexdigest(),n=len(rows),
          positives=sum(r['answer'] for r in rows),license='CC BY-SA 3.0',changes='Exported passage, question and answer to JSONL, preserving original row order.')
print(meta)
(ROOT/'source.json').write_text(json.dumps(meta,indent=2)+'\n')
