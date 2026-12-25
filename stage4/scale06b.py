"""Qwen3-0.6B scale comparison: smoke check, base dev, 9 paired LoRA trainings (S, L, SR x 3 seeds), BoolQ, and MMLU."""
from pathlib import Path
import argparse, gc, json, math, os, subprocess, sys, time
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import numpy as np
import torch
import transformers
from safetensors import safe_open
from transformers import AutoTokenizer

from adapters import restore
from audit import audit
from decision import Codec, batch, dataset, generate, predict
from run import load_base, tick
import autofinish18 as p1
from next_stage import readout as p2_readout, robust as p2_boolq
from stage3.eval_s3 import load_mmlu_cases, mmlu_forward_batch, prepare_mmlu, score_mmlu_predictions

from .config_s4 import (
    BOOLQ06_DIR, DEV06_DIR, LOGS, MAP_NUM, MMLU06_DIR, MODEL_06B, RUNS06, SEEDS,
    allowed, digest, load, mark, require, specs_06b, write,
)


def check_06b_adapter(d, expected_trainable):
    cfg = load(d / 'best/adapter_config.json')
    require(cfg['r'] == 16 and cfg['lora_alpha'] == 32, f'LoRA config mismatch in {d}')
    total = 0
    with safe_open(str(d / 'best/adapter_model.safetensors'), framework='numpy') as f:
        for name in f.keys():
            t = f.get_tensor(name)
            require('lora_' in name and np.isfinite(t).all(), f'invalid tensor {name} in {d}')
            total += t.size
    require(total == expected_trainable and total > 0, f'LoRA size {total} != {expected_trainable} in {d}')
    return total


def verify_06b_run(spec):
    d = Path(spec['folder']) / spec['run']
    books, names, dev = p1.dataset()
    man = load(d / 'manifest.json')
    args = man['args']
    require(
        args['model'] == MODEL_06B and args['mode'] == 'train' and args['objective'] == spec['objective']
        and args['book'] == spec['book'] and args['seed'] == spec['seed']
        and args['epochs'] == 2 and args['effective'] == 32 and args['lr'] == 1e-4
        and args['micro'] == 4 and args['eval_batch'] == 4,
        f'bad training options in {d}',
    )
    require(man['label_by_code'] == sorted(names, key=books[spec['book']].get), f'label map mismatch in {d}')
    done = load(d / 'done.json')
    sel = load(d / 'selection.json')
    require(done['steps'] == 530 and done['best_epoch'] == sel['epoch'] and done['best_score'] == sel['value'],
            f'selection mismatch in {d}')
    events = [json.loads(line) for line in (d / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
    train_start = next((e for e in events if e['event'] == 'train_start'), None)
    steps = [e for e in events if e['event'] == 'step']
    require(
        train_start is not None and train_start['n_train'] == 8463 and train_start['n_dev'] == 770
        and events[-1]['event'] == 'done' and steps[-1]['step'] == 530
        and all(math.isfinite(s['loss']) and math.isfinite(s['grad_norm']) for s in steps),
        f'incomplete events in {d}',
    )
    trainable = check_06b_adapter(d, train_start['trainable'])
    scores, _ = audit(d, dev, names)
    return dict(
        **spec,
        trainable_params=trainable,
        best_epoch=sel['epoch'],
        accuracy=scores['tree']['accuracy'],
        macro_f1=scores['tree']['macro_f1'],
        seconds=done['training_wall_s'],
        peak_GiB=done['peak_GiB'],
        sha256=digest(d / 'best/adapter_model.safetensors'),
    )


def evaluate_06b_dev_readout(spec, tok=None, dev_split=None):
    DEV06_DIR.mkdir(parents=True, exist_ok=True)
    tag = spec['run']
    d = Path(spec['folder']) / tag
    out_jsonl = DEV06_DIR / f'{tag}.jsonl'
    out_json = DEV06_DIR / f'{tag}.json'
    weights = d / 'best/adapter_model.safetensors'

    if out_json.is_file() and out_jsonl.is_file():
        res = load(out_json)
        require(res['run'] == tag and digest(out_jsonl) == res['sha256'] and digest(weights) == res['weights_sha256'],
                f'0.6B dev readout cache mismatch for {tag}')
        return res

    if tok is None:
        tok = AutoTokenizer.from_pretrained(MODEL_06B, local_files_only=True)
        tok.padding_side = 'left'
    if dev_split is None:
        dev_split = dataset()['dev']

    codec = Codec(tok, spec['book'])
    ep = load(d / 'selection.json')['epoch']
    saved = [json.loads(l) for l in (d / f'dev{ep}.jsonl').read_text(encoding='utf-8').splitlines()]
    ref = load(d / f'dev{ep}.json')
    encoded = codec.encode(dev_split)
    require(len(saved) == 770 and all((a, c) == (v['row_id'], v['gold_code']) for (a, _, c), v in zip(encoded, saved, strict=True)),
            f'dev mismatch for {tag}')

    model = restore(load_base(MODEL_06B), d / 'best')
    digits = torch.tensor(codec.digits, device='cuda')
    chunks = [batch(encoded[i:i + 4], tok.pad_token_id, 'cuda') for i in range(0, 770, 4)]
    x0, m0, _ = chunks[0]
    predict(model, x0, m0, digits)
    generate(model, x0, m0, tok)

    t0 = tick()
    scores = torch.cat([predict(model, x, m, digits)['tree'] for x, m, _ in chunks], 0)
    tree_time = tick() - t0

    t0 = tick()
    greedy = [v for x, m, _ in chunks for v in generate(model, x, m, tok)]
    gen_time = tick() - t0

    scores = scores.cpu()
    original = torch.tensor([s['tree'] for s in saved])
    delta = (scores - original).abs().max().item()
    differs = int((scores.argmax(-1) != original.argmax(-1)).sum().item())
    require(torch.isfinite(scores).all().item() and differs <= 8 and delta < 2.0, f'reload drift on {tag}')

    rows = []
    for v, s, (gen, text, conf) in zip(saved, scores, greedy, strict=True):
        rows.append(dict(
            row_id=v['row_id'],
            gold=v['gold_code'],
            tree=int(s.argmax()),
            tree_confidence=float(s.max().exp()),
            generation=gen,
            generated_text=text,
            generation_confidence=conf,
        ))
    tmp = out_jsonl.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(out_jsonl)

    result = dict(
        **spec,
        epoch=ep,
        n=len(rows),
        reload_changed=differs,
        max_logp_delta=delta,
        tree_ms_per_sample=tree_time * 1000 / 770,
        gen_ms_per_sample=gen_time * 1000 / 770,
        root_nll=ref['root_nll'],
        units_nll=ref['units_nll'],
        root_accuracy=ref['root_acc'],
        tree_nll=ref['tree']['nll'],
        dev_selected_macro_f1=ref['tree']['macro_f1'],
        weights_sha256=digest(weights),
        sha256=digest(out_jsonl),
        **p2_readout.summarize(rows),
    )
    write(out_json, result)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def evaluate_06b_transfer():
    """Evaluate 0.6B base and all 9 0.6B LoRA models on BoolQ (original) and MMLU validation."""
    BOOLQ06_DIR.mkdir(parents=True, exist_ok=True)
    MMLU06_DIR.mkdir(parents=True, exist_ok=True)
    transformers.set_seed(42)
    tok = AutoTokenizer.from_pretrained(MODEL_06B, local_files_only=True)
    tok.padding_side = 'left'

    # BoolQ prep
    bq_cases = p2_boolq.cases()
    bq_ys = [int(c['answer']) for c in bq_cases]
    bq_prep = p2_boolq.prepare(tok, bq_cases, 'original')
    bq_tokens = bq_prep[0]['candidates']
    require(bq_tokens == [2753, 9454], '0.6B BoolQ token IDs drifted')
    bq_batches = p2_boolq.batches(tok, bq_prep)

    # MMLU prep
    mm_cases = load_mmlu_cases()
    mm_batches, mm_cands, mm_proto = prepare_mmlu(tok, mm_cases)
    write(MMLU06_DIR / 'protocol.json', mm_proto)

    models = [dict(run='Qwen3-0.6B', size='0.6B', group='B', seed=None, book=None, adapter=None)]
    for s in specs_06b():
        models.append(dict(run=s['run'], size='0.6B', group=s['group'], seed=s['seed'], book=s['book'],
                           adapter=str(Path(s['folder']) / s['run'] / 'best')))

    bq_results, mm_results = [], []
    for item in models:
        allowed()
        tag = item['run']
        ad = Path(item['adapter']) if item['adapter'] else None
        w_sha = digest(ad / 'adapter_model.safetensors') if ad else None

        bq_csv = BOOLQ06_DIR / f'{tag}.csv'
        mm_json = MMLU06_DIR / f'{tag}.json'
        need_bq = not bq_csv.with_suffix('.json').is_file()
        need_mm = not mm_json.is_file()

        model = None
        if need_bq or need_mm:
            model = load_base(MODEL_06B)
            if ad is not None:
                model = restore(model, ad)
            model.requires_grad_(False).eval()

        if need_bq:
            t0 = time.monotonic()
            raw = p2_boolq.forward(model, bq_batches, bq_tokens)
            p2_boolq.save_scores(bq_csv, bq_ys, raw)
            res_bq = dict(
                run=tag, size='0.6B', group=item['group'], seed=item['seed'], book=item['book'],
                variant='original', adapter_sha256=w_sha, sha256=digest(bq_csv),
                elapsed_s=time.monotonic() - t0,
                **p2_boolq.metrics(raw, bq_ys, bq_tokens, raw),
            )
            write(bq_csv.with_suffix('.json'), res_bq)
        else:
            res_bq = load(bq_csv.with_suffix('.json'))
        bq_results.append(res_bq)

        if need_mm:
            t0 = time.monotonic()
            raw_mm = torch.empty((len(mm_cases), 6), device='cuda')
            for g, x, m, p in mm_batches:
                raw_mm[g] = mmlu_forward_batch(model, x, m, p, mm_cands)
            raw_cpu = raw_mm.cpu()
            scored = score_mmlu_predictions(mm_cases, raw_cpu, mm_cands)
            res_mm = dict(
                run=tag, size='0.6B', group=item['group'], seed=item['seed'], book=item['book'],
                adapter_sha256=w_sha, elapsed_s=time.monotonic() - t0, **scored,
            )
            write(mm_json, res_mm)
        else:
            res_mm = load(mm_json)
        mm_results.append(res_mm)

        if model is not None:
            del model
            gc.collect()
            torch.cuda.empty_cache()

    return dict(boolq=bq_results, mmlu=mm_results)


def run_06b_all():
    RUNS06.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    # 1. 0.6B smoke overfit & reload test
    smoke_dir = RUNS06 / '0.6B_smoke'
    if not (smoke_dir / 'done.json').is_file():
        require(not smoke_dir.exists(), f'incomplete {smoke_dir}')
        mark('scale06b', 'smoke')
        with (LOGS / '0.6B_smoke.log').open('x', encoding='utf-8') as f:
            subprocess.run(
                [sys.executable, '-B', '-u', 'run.py', '--model', MODEL_06B, '--mode', 'smoke', '--out', str(smoke_dir)],
                stdout=f, stderr=subprocess.STDOUT, check=True,
            )
    require(load(smoke_dir / 'done.json')['best_score'] >= 0.9, '0.6B smoke overfit check failed')

    # 2. 0.6B untrained base model on dev (with greedy generation)
    base_dir = RUNS06 / '0.6B_B_dev'
    if not (base_dir / 'done.json').is_file():
        require(not base_dir.exists(), f'incomplete {base_dir}')
        mark('scale06b', 'base_dev')
        with (LOGS / '0.6B_B_dev.log').open('x', encoding='utf-8') as f:
            subprocess.run(
                [sys.executable, '-B', '-u', 'run.py', '--model', MODEL_06B, '--mode', 'base', '--out', str(base_dir)],
                stdout=f, stderr=subprocess.STDOUT, check=True,
            )
    _, names, dev = p1.dataset()
    audit(base_dir, dev, names)

    # 3. 9 paired LoRA trainings (S, L, SR x seeds 101, 102, 103)
    tok = AutoTokenizer.from_pretrained(MODEL_06B, local_files_only=True)
    tok.padding_side = 'left'
    dev_split = dataset()['dev']

    verified = []
    dev_readouts = []
    for idx, spec in enumerate(specs_06b(), 1):
        allowed()
        tag = spec['run']
        d = RUNS06 / tag
        if not (d / 'done.json').is_file():
            require(not d.exists(), f'incomplete {d}')
            mark('scale06b', 'training', run=tag, index=idx, total=9)
            with (LOGS / f'{tag}.log').open('x', encoding='utf-8') as f:
                subprocess.run(
                    [
                        sys.executable, '-B', '-u', 'run.py',
                        '--model', MODEL_06B, '--mode', 'train', '--out', str(d),
                        '--objective', spec['objective'], '--book', spec['book'], '--seed', str(spec['seed']),
                    ],
                    stdout=f, stderr=subprocess.STDOUT, check=True,
                )
        v = verify_06b_run(spec)
        dr = evaluate_06b_dev_readout(spec, tok=tok, dev_split=dev_split)
        verified.append(v)
        dev_readouts.append(dr)
        write(RUNS06 / 'verified_06b.json', verified)
        mark('scale06b', 'verified_run', run=tag, index=idx, tree_acc=round(dr['tree']['accuracy'], 6),
             macro_f1=round(dr['tree']['macro_f1'], 6))

    mark('scale06b', 'transfer_eval')
    transfer = evaluate_06b_transfer()
    mark('scale06b', 'complete', trained=len(verified))
    return dict(verified=verified, dev_readouts=dev_readouts, transfer=transfer)


if __name__ == '__main__':
    run_06b_all()
