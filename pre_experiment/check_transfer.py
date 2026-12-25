"""Measure whether the fixed codebooks also separate TF-IDF confusions on dev.
No refitting of codes, no test or calibration predictions, no LLM inference.
Run: python check_transfer.py --data-dir pilot_data --out-dir prepared
"""
import argparse
from pathlib import Path
import csv
import math
import json
from collections import Counter,defaultdict
from prepare_codes import load_inputs,unit,word_counts

def run(root,files):
    texts,y,labels=load_inputs(root/'train.csv',Path(__file__).with_name('pilot.json'))
    with (files/'split.csv').open(encoding='utf-8',newline='') as f:
        split=list(csv.DictReader(f))
    assert len(split)==len(texts)
    assert all(int(s['row_id'])==i and int(s['label_id'])==y[i] for i,s in enumerate(split))
    train=[i for i,s in enumerate(split) if s['split']=='train']
    dev=[i for i,s in enumerate(split) if s['split']=='dev']
    assert (len(train),len(dev))==(8463,770)
    counts={i:word_counts(texts[i]) for i in train}
    df=Counter()
    for row in counts.values():
        df.update(row.keys())
    idf={w:1+math.log((1+len(train))/(1+n)) for w,n in df.items()}
    def transform(counter):
        return unit({w:n*idf[w] for w,n in counter.items() if w in idf})
    centers=[defaultdict(float) for _ in labels]
    for i in train:
        for w,val in transform(counts[i]).items():
            centers[y[i]][w]+=val
    centers=list(map(unit,centers))
    wrong=[]
    for i in dev:
        x=transform(word_counts(texts[i]))
        def cosine(label):
            return sum(v*centers[label].get(w,0.) for w,v in x.items())
        guess=max(range(len(labels)),key=cosine)
        if guess!=y[i]:
            wrong.append((labels[y[i]],labels[guess]))
    books=json.loads((files/'codebooks.json').read_text(encoding='utf-8'))
    within={k:sum(b[a][0]==b[c][0] for a,c in wrong) for k,b in books.items()}
    means={prefix:sum(n for k,n in within.items() if k.startswith(prefix))/
        (len(wrong)*sum(k.startswith(prefix) for k in within)) for prefix in 'LRCD'}
    result={'source':'TF-IDF nearest centroids fitted on train, evaluated on dev. Fixed mappings. No Qwen weights.',
        'n_dev':len(dev),'wrong':len(wrong),'accuracy':1-len(wrong)/len(dev),
        'same_prefix_errors':within,'mean_fractions':means}
    data=json.dumps(result,indent=2,ensure_ascii=False)
    print(data)
    (files/'dev_check.json').write_text(data+'\n',encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('pilot_data'))
    p.add_argument('--out-dir',type=Path,default=Path('prepared'))
    a=p.parse_args()
    run(a.data_dir,a.out_dir)
