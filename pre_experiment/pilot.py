"""Reproduce BANKING77 train-only prompt counts. No model weights, test data or GPU.
Python 3.13, tokenizers==0.23.3, Jinja2==3.1.6, PyYAML==6.0.4.
Run: python pilot.py [--data-dir ./pilot_data]
Files are downloaded only if absent and checked against hashes from this measurement.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from itertools import product
import argparse, csv, json, math, statistics, string, urllib.request
import jinja2, tokenizers, yaml

def fetch(root):
    poly = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
    sources = {
        "train.csv": (poly+"train.csv", "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"),
        "categories.json": (poly+"categories.json", "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63"),
        "dataset.md": ("https://huggingface.co/datasets/PolyAI/banking77/resolve/main/README.md", "f3786a5327fd6533c7c0ff3ff654e20ee3d1261d2fa41667381f59a2e42364e1"),
    }
    for size, prefix in (("0.6B",""), ("1.7B","17-"), ("4B","4-")):
        repo = f"https://huggingface.co/Qwen/Qwen3-{size}/resolve/main/"
        for filename, digest in {
            "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
            "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
        }.items():
            sources[prefix+filename] = (repo+filename,digest)
    root.mkdir(parents=True,exist_ok=True)
    for name,(url,digest) in sources.items():
        path=root/name
        if path.exists():
            data=path.read_bytes()
        else:
            with urllib.request.urlopen(url,timeout=60) as request:
                data=request.read()
        if sha256(data).hexdigest()!=digest:
            raise ValueError(f"{url}: SHA256 changed. Check the data revision before measuring.")
        if not path.exists():
            path.write_bytes(data)

def stats(xs):
    xs=sorted(xs)
    n=len(xs)
    return dict(n=n,mean=round(statistics.mean(xs),4),min=xs[0],p50=xs[math.ceil(n*.5)-1],
                p95=xs[math.ceil(n*.95)-1],p99=xs[math.ceil(n*.99)-1],max=xs[-1],sum=sum(xs))

def main(root):
    fetch(root)
    def read(name):
        return (root/name).read_text(encoding="utf-8")
    # All three tokenizers and templates have identical hashes, so we only encode once.
    t=tokenizers.Tokenizer.from_file(str(root/"tokenizer.json"))
    env=jinja2.Environment(trim_blocks=True,lstrip_blocks=True)
    chat=env.from_string(json.loads(read("tokenizer_config.json"))["chat_template"])
    meta=yaml.safe_load(read("dataset.md").split("---")[1])
    mapping=meta["dataset_info"]["features"][1]["dtype"]["class_label"]["names"]
    labels=[mapping[str(i)] for i in range(77)]
    with (root/"train.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    # The original GitHub category order differs from Hugging Face ClassLabel IDs.
    assert set(labels)==set(json.loads(read("categories.json")))==set(p["category"] for p in rows)
    assert len(rows)==10003
    def ids(s):
        return t.encode(s,add_special_tokens=False).ids
    def render(s):
        return chat.render(messages=[dict(role="user",content=s)],add_generation_prompt=True,enable_thinking=False)
    def check(codes,prefix,suffix=""):
        ps=ids(prefix)
        assert len(set(codes))==77
        ci=[ids(s) for s in codes]
        assert len(set(map(tuple,ci)))==77
        for s,c in zip(codes,ci):
            assert ids(prefix+s+suffix)==ps+c+ids(suffix), f"token boundary changed at {s!r}"
        return dict(sorted(Counter(map(len,ci)).items()))
    def measure(codes,brackets):
        left,right=("[","]") if brackets else ("","")
        options="\n".join(left+code+right+" "+label.replace("_"," ") for code,label in zip(codes,labels))
        qualifier="bracketed " if brackets else ""
        instruction=f"Classify the banking query. Reply with the {qualifier}intent code only.\n"
        form=render(instruction+options+"\nQuery: {text}")+left
        suffix=right+"<|im_end|>"
        per_code=check(codes,form.replace("{text}",rows[0]["text"]),suffix)
        assert len(per_code)==1
        length=next(iter(per_code))+len(ids(suffix))
        lengths=[]
        for a in range(0,len(rows),256):
            encoded=t.encode_batch([form.replace("{text}",p["text"]) for p in rows[a:a+256]],add_special_tokens=False)
            lengths.extend(len(x) for x in encoded)
        return dict(template=form,code_lengths=per_code,options=len(ids(options)),prompt=stats(lengths),
                    sft_with_end=stats([l+length for l in lengths]))
    # Require a standalone token even inside brackets. E.g. "[A" can be a merged token.
    safe=["".join(pair) for pair in product(string.ascii_uppercase,repeat=2)
          if len(ids("".join(pair)))==1 and ids("["+"".join(pair)+"]")==ids("[")+ids("".join(pair))+ids("]")]
    formats={
        "0-76":[str(i) for i in range(77)],
        "01-77":[f"{i:02}" for i in range(1,78)],
        "00-76":[f"{i:02}" for i in range(77)],
        "A0-H6":[chr(65+i//10)+str(i%10) for i in range(77)],
        "A-Z,a-z,AA-AY":list(string.ascii_uppercase+string.ascii_lowercase)+["A"+c for c in string.ascii_uppercase[:25]],
        "single":safe[:77],
        "77labels":labels,
        "77names":[s.replace("_"," ") for s in labels],
    }
    result=dict(train_text=stats([len(ids(p["text"])) for p in rows]),label_counts=stats(Counter(p["category"] for p in rows).values()),
                codes={name:check(codes,render("Classify.")) for name,codes in formats.items()},
                total_safe_uppercase=len(safe),selected=safe[:77],templates={})
    for name,brackets in (("00-76",False),("00-76",True),("single",True),("single",False),("A-Z,a-z,AA-AY",False)):
        result["templates"][f"[{name}]" if brackets else name]=measure(formats[name],brackets)
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path("pilot_data"))
    main(parser.parse_args().data_dir)
