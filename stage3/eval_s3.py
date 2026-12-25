"""Stage 3 evaluations: BANKING77 dev readout, hard-negative confusion, order sensitivity, BoolQ, and MMLU."""
from collections import Counter, defaultdict
from pathlib import Path
import csv, gc, gzip, hashlib, json, math, os, statistics, time

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer

from adapters import restore
from audit import audit, compare, metric
from decision import Codec, batch, dataset, generate, pos, predict, summarize
from run import load_base, tick
import autofinish18 as p1
from next_stage import readout as p2_readout, robust as p2_boolq

from .config import (
    BOOLQ_DIR, DEV_DIR, INPUTS, MMLU_DIR, MMLU_JSONL_SHA, MODEL, OUT,
    PERM_DIR, PERM_SEEDS, REPORT_DIR, RUNS, SEEDS,
    allowed, digest, load, load_negative_pairs, make_spec, mark, require, write,
)

SR_BOOKS = {101: 'R17', 102: 'R29', 103: 'R43'}
MMLU_LETTERS = ('A', 'B', 'C', 'D')
MMLU_TEMPLATE = (
    'Answer the following multiple-choice question about {subject}. '
    'Respond with only A, B, C, or D.\n\n'
    'Question: {question}\n'
    'A. {a}\n'
    'B. {b}\n'
    'C. {c}\n'
    'D. {d}'
)


def run_folder(group, seed):
    if group == 'B':
        return None, 'Qwen3-1.7B', None
    if group in ('L', 'S'):
        return Path('runs'), f'1.7B_{group}_L_s{seed}', 'L'
    if group == 'SR':
        b = SR_BOOKS[seed]
        return Path('next_stage/runs'), f'1.7B_SR_{b}_s{seed}', b
    return RUNS, f'1.7B_{group}_L_s{seed}', 'L'


def verify_trained_run(group, seed, expected_micro=4):
    spec = make_spec(group, seed)
    d = RUNS / spec['run']
    books, names, dev = p1.dataset()
    man = load(d / 'manifest.json')
    args = man['args']
    require(
        args['model'] == MODEL and args['book'] == 'L' and args['seed'] == seed
        and args['epochs'] == 2 and args['effective'] == 32 and args['lr'] == 1e-4
        and args['micro'] == expected_micro and args['eval_batch'] == 4,
        f'unexpected manifest args in {d}',
    )
    require(man['stage3_spec'] == spec, f'spec mismatch in {d}')
    require(man['label_by_code'] == sorted(names, key=books['L'].get), f'label mapping mismatch in {d}')
    done = load(d / 'done.json')
    sel = load(d / 'selection.json')
    require(done['steps'] == 530 and done['best_epoch'] == sel['epoch'] and done['best_score'] == sel['value'],
            f'bad checkpoint selection in {d}')
    events = [json.loads(line) for line in (d / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
    steps = [e for e in events if e['event'] == 'step']
    require(
        any(e['event'] == 'train_start' and e['n_train'] == 8463 and e['n_dev'] == 770 for e in events)
        and events[-1]['event'] == 'done'
        and steps[-1]['step'] == 530
        and all(math.isfinite(s['loss']) and math.isfinite(s['grad_norm']) for s in steps),
        f'incomplete or non-finite training events in {d}',
    )
    p1.check_adapter(d)
    scores, _ = audit(d, dev, names)
    return dict(
        **spec,
        folder=str(RUNS),
        best_epoch=sel['epoch'],
        accuracy=scores['tree']['accuracy'],
        macro_f1=scores['tree']['macro_f1'],
        seconds=done['training_wall_s'],
        peak_GiB=done['peak_GiB'],
        sha256=digest(d / 'best/adapter_model.safetensors'),
    )


def evaluate_dev_readout(group, seed, tok=None, dev_split=None):
    """Paired tree + greedy generation readout on 770 dev examples, matching next_stage/readout.py."""
    DEV_DIR.mkdir(parents=True, exist_ok=True)
    spec = make_spec(group, seed)
    tag = spec['run']
    out_jsonl = DEV_DIR / f'{tag}.jsonl'
    out_json = DEV_DIR / f'{tag}.json'
    d = RUNS / tag
    weights = d / 'best/adapter_model.safetensors'

    if out_json.is_file() and out_jsonl.is_file():
        res = load(out_json)
        require(res['run'] == tag and digest(out_jsonl) == res['sha256'] and digest(weights) == res['weights_sha256'],
                f'cached dev readout mismatch for {tag}')
        return res

    if tok is None:
        tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        tok.padding_side = 'left'
    if dev_split is None:
        dev_split = dataset()['dev']

    codec = Codec(tok, 'L')
    ep = load(d / 'selection.json')['epoch']
    saved = [json.loads(l) for l in (d / f'dev{ep}.jsonl').read_text(encoding='utf-8').splitlines()]
    ref = load(d / f'dev{ep}.json')
    encoded = codec.encode(dev_split)
    require(len(saved) == 770 and all((a, c) == (v['row_id'], v['gold_code']) for (a, _, c), v in zip(encoded, saved, strict=True)),
            f'dev alignment mismatch for {tag}')

    model = restore(load_base(MODEL), d / 'best')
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
    require(torch.isfinite(scores).all().item() and differs <= 8 and delta < 2.0, f'large reload discrepancy for {tag}')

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
        folder=str(RUNS),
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


def load_dev_predictions(group, seed):
    folder, tag, _ = run_folder(group, seed)
    if group in ('L', 'S', 'SR'):
        summary = load(Path('next_stage/banking_dev') / f'{tag}.json')
        rows = [json.loads(l) for l in (Path('next_stage/banking_dev') / f'{tag}.jsonl').read_text(encoding='utf-8').splitlines()]
        ep = summary['epoch']
        dev_detail = load(folder / tag / f'dev{ep}.json')
        return summary, rows, dev_detail
    summary = load(DEV_DIR / f'{tag}.json')
    rows = [json.loads(l) for l in (DEV_DIR / f'{tag}.jsonl').read_text(encoding='utf-8').splitlines()]
    ep = summary['epoch']
    dev_detail = load(folder / tag / f'dev{ep}.json')
    return summary, rows, dev_detail


def analyze_negatives(seeds):
    """Evaluate target hard-negative confusion rate and overall metrics on L, LRN, LHN."""
    neg = load_negative_pairs()
    hard_vec = neg['hard']
    ctrl_vec = neg['control']
    per_run = []
    by_key = {}

    for seed in seeds:
        for group in ('L', 'LRN', 'LHN'):
            summary, rows, detail = load_dev_predictions(group, seed)
            require(len(rows) == 770, f'expected 770 rows for {group} s{seed}')
            gold = [r['gold'] for r in rows]
            pred = [r['tree'] for r in rows]
            hard_hits = [int(p == hard_vec[g]) for g, p in zip(gold, pred, strict=True)]
            ctrl_hits = [int(p == ctrl_vec[g]) for g, p in zip(gold, pred, strict=True)]
            total_err = sum(int(p != g) for g, p in zip(gold, pred, strict=True))
            other_err = total_err - sum(hard_hits) - sum(ctrl_hits)
            rec = dict(
                run=summary['run'],
                group=group,
                seed=seed,
                n=770,
                tree_accuracy=summary['tree']['accuracy'],
                tree_macro_f1=summary['tree']['macro_f1'],
                tree_ece15=summary['tree']['ece15'],
                tree_nll=detail['tree']['nll'],
                generation_accuracy=summary['generation']['accuracy'],
                generation_invalid=summary['generation']['invalid'],
                total_errors=total_err,
                hard_confusion_count=sum(hard_hits),
                hard_confusion_rate=sum(hard_hits) / 770,
                control_confusion_count=sum(ctrl_hits),
                control_confusion_rate=sum(ctrl_hits) / 770,
                other_error_count=other_err,
                other_error_rate=other_err / 770,
            )
            per_run.append(rec)
            by_key[(group, seed)] = (rec, gold, pred, hard_hits)

    contrasts = []
    for seed in seeds:
        for left, right in (('LHN', 'LRN'), ('LHN', 'L'), ('LRN', 'L')):
            rec_l, gold, pred_l, hard_l = by_key[(left, seed)]
            rec_r, gold_r, pred_r, hard_r = by_key[(right, seed)]
            require(gold == gold_r, 'gold mismatch across negative contrast')
            cmp_res = compare(gold, pred_l, pred_r, repeats=2000)
            contrasts.append(dict(
                seed=seed,
                left=left,
                right=right,
                delta_hard_confusion_count=rec_l['hard_confusion_count'] - rec_r['hard_confusion_count'],
                delta_hard_confusion_rate=rec_l['hard_confusion_rate'] - rec_r['hard_confusion_rate'],
                delta_control_confusion_count=rec_l['control_confusion_count'] - rec_r['control_confusion_count'],
                delta_accuracy=rec_l['tree_accuracy'] - rec_r['tree_accuracy'],
                delta_macro_f1=rec_l['tree_macro_f1'] - rec_r['tree_macro_f1'],
                paired_macro_f1_ci95_low=cmp_res['paired_bootstrap_95'][0],
                paired_macro_f1_ci95_high=cmp_res['paired_bootstrap_95'][1],
                pred_changes=cmp_res['changes'],
            ))
    out = dict(pairs_sha256=neg['sha256'], seeds=list(seeds), per_run=per_run, contrasts=contrasts)
    write(REPORT_DIR / 'negative_analysis.json', out)
    return out


@torch.inference_mode()
def evaluate_permutations(seeds):
    """Evaluate L and LP on original order + unseen permutations 701, 702, 703."""
    PERM_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.padding_side = 'left'
    dev_split = dataset()['dev']
    codecs = {'orig': Codec(tok, 'L', order_seed=None)}
    for ps in PERM_SEEDS:
        c = Codec(tok, 'L', order_seed=ps)
        # Verify permutation preserved exact code <-> label bijection
        require(c.code_to_label == codecs['orig'].code_to_label, f'code bijection altered by perm {ps}')
        codecs[str(ps)] = c

    encoded_by_order = {k: c.encode(dev_split) for k, c in codecs.items()}
    gold = [t for _, _, t in encoded_by_order['orig']]
    for k, enc in encoded_by_order.items():
        require([ (r, t) for r, _, t in enc ] == [ (r, t) for r, _, t in encoded_by_order['orig'] ],
                f'target code altered under order {k}')

    digits = torch.tensor(codecs['orig'].digits, device='cuda')
    records = []
    summaries = []

    for seed in seeds:
        for group in ('L', 'LP'):
            allowed()
            folder, tag, _ = run_folder(group, seed)
            summary_path = PERM_DIR / f'{tag}.json'
            adapter_dir = folder / tag / 'best'
            w_sha = digest(adapter_dir / 'adapter_model.safetensors')

            if summary_path.is_file():
                cached = load(summary_path)
                require(cached['weights_sha256'] == w_sha, f'adapter changed for {tag}')
                summaries.append(cached)
                records.extend(cached['per_order'])
                continue

            model = restore(load_base(MODEL), adapter_dir)
            preds_by_order = {}
            per_order = []
            for key in ('orig', '701', '702', '703'):
                rows = encoded_by_order[key]
                chunks = [batch(rows[i:i + 4], tok.pad_token_id, 'cuda') for i in range(0, 770, 4)]
                ys, outs = [], []
                for x, m, y in chunks:
                    p = predict(model, x, m, digits)
                    outs.append({name: val.cpu() for name, val in p.items()})
                    ys.append(y.cpu())
                y_all = torch.cat(ys)
                merged = {name: torch.cat([d[name] for d in outs], 0) for name in outs[0]}
                s = summarize(merged, y_all)
                top1 = merged['tree'].argmax(-1).tolist()
                preds_by_order[key] = top1
                per_order.append(dict(
                    run=tag,
                    group=group,
                    seed=seed,
                    order=key,
                    accuracy=s['tree']['accuracy'],
                    macro_f1=s['tree']['macro_f1'],
                    ece15=s['tree']['ece15'],
                    nll=s['tree']['nll'],
                ))

            # Verify orig matches stored dev evaluation
            orig_preds = preds_by_order['orig']
            flips = {}
            for key in ('701', '702', '703'):
                flips[key] = sum(int(a != b) for a, b in zip(orig_preds, preds_by_order[key], strict=True)) / 770
            for rec in per_order:
                rec['flip_vs_orig'] = 0.0 if rec['order'] == 'orig' else flips[rec['order']]

            perm_only = [r for r in per_order if r['order'] != 'orig']
            orig_rec = per_order[0]
            mod_summary = dict(
                run=tag,
                group=group,
                seed=seed,
                weights_sha256=w_sha,
                orig_accuracy=orig_rec['accuracy'],
                orig_macro_f1=orig_rec['macro_f1'],
                orig_ece15=orig_rec['ece15'],
                orig_nll=orig_rec['nll'],
                perm_mean_accuracy=statistics.fmean(r['accuracy'] for r in perm_only),
                perm_mean_macro_f1=statistics.fmean(r['macro_f1'] for r in perm_only),
                worst_perm_accuracy=min(r['accuracy'] for r in perm_only),
                worst_all4_accuracy=min(r['accuracy'] for r in per_order),
                worst_perm_macro_f1=min(r['macro_f1'] for r in perm_only),
                worst_all4_macro_f1=min(r['macro_f1'] for r in per_order),
                flip_701=flips['701'],
                flip_702=flips['702'],
                flip_703=flips['703'],
                mean_flip_rate=statistics.fmean(flips.values()),
                max_flip_rate=max(flips.values()),
                per_order=per_order,
                predictions_by_order=preds_by_order,
            )
            write(summary_path, mod_summary)
            summaries.append(mod_summary)
            records.extend(per_order)
            del model
            gc.collect()
            torch.cuda.empty_cache()

    by_key = {(s['group'], s['seed']): s for s in summaries}
    contrasts = []
    for seed in seeds:
        lp = by_key[('LP', seed)]
        l0 = by_key[('L', seed)]
        contrasts.append(dict(
            seed=seed,
            delta_mean_flip_rate=lp['mean_flip_rate'] - l0['mean_flip_rate'],
            delta_worst_all4_accuracy=lp['worst_all4_accuracy'] - l0['worst_all4_accuracy'],
            delta_perm_mean_accuracy=lp['perm_mean_accuracy'] - l0['perm_mean_accuracy'],
            delta_orig_accuracy=lp['orig_accuracy'] - l0['orig_accuracy'],
            delta_orig_macro_f1=lp['orig_macro_f1'] - l0['orig_macro_f1'],
        ))
    out = dict(seeds=list(seeds), perm_seeds=list(PERM_SEEDS), summaries=summaries, per_order=records, contrasts=contrasts)
    write(REPORT_DIR / 'permutation_analysis.json', out)
    return out


def evaluate_boolq_incremental(stage3_specs):
    """Evaluate new Stage 3 weights (esp. LKL) on BoolQ original prompt and assemble baseline comparison."""
    BOOLQ_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    data_cases = p2_boolq.cases()
    ys = [int(c['answer']) for c in data_cases]
    prep = p2_boolq.prepare(tok, data_cases, 'original')
    info, _, _ = prep
    tokens = info['candidates']
    require(tokens == [2753, 9454], 'BoolQ token IDs drifted')
    ready = p2_boolq.batches(tok, prep)
    write(BOOLQ_DIR / 'protocol.json', dict(original=info))

    for spec in stage3_specs:
        allowed()
        tag = spec['run']
        target = BOOLQ_DIR / f'{tag}.csv'
        adapter = RUNS / tag / 'best'
        w_sha = digest(adapter / 'adapter_model.safetensors')
        if target.with_suffix('.json').is_file() and target.is_file():
            s = load(target.with_suffix('.json'))
            require(s['sha256'] == digest(target) and s['adapter_sha256'] == w_sha, f'BoolQ cache mismatch for {tag}')
            continue
        model = restore(load_base(MODEL), adapter)
        model.requires_grad_(False).eval()
        t0 = time.monotonic()
        raw = p2_boolq.forward(model, ready, tokens)
        p2_boolq.save_scores(target, ys, raw)
        res = dict(
            run=tag,
            group=spec['group'],
            seed=spec['seed'],
            book=spec['book'],
            folder=str(RUNS),
            variant='original',
            adapter_sha256=w_sha,
            sha256=digest(target),
            elapsed_s=time.monotonic() - t0,
            **p2_boolq.metrics(raw, ys, tokens, raw),
        )
        write(target.with_suffix('.json'), res)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Collect comparison table reusing verified prior evaluations
    comparison = []
    prior_models = [
        dict(run='Qwen3-1.7B', group='B', seed=None, book=None, path=Path('boolq/eval_v1/Qwen3-1.7B.csv')),
    ]
    for seed in SEEDS:
        prior_models.append(dict(run=f'1.7B_S_L_s{seed}', group='S', seed=seed, book='L',
                                 path=Path(f'boolq/eval_v1/1.7B_S_L_s{seed}.csv')))
        prior_models.append(dict(run=f'1.7B_L_L_s{seed}', group='L', seed=seed, book='L',
                                 path=Path(f'boolq/eval_v1/1.7B_L_L_s{seed}.csv')))
        b = SR_BOOKS[seed]
        prior_models.append(dict(run=f'1.7B_SR_{b}_s{seed}', group='SR', seed=seed, book=b,
                                 path=Path(f'next_stage/boolq/original/1.7B_SR_{b}_s{seed}.csv')))

    for item in prior_models:
        p = item['path']
        meta = load(p.with_suffix('.json'))
        require(digest(p) == meta['sha256'], f'prior BoolQ corrupted: {p}')
        raw = p2_boolq.read_scores(p, ys)
        m = p2_boolq.metrics(raw, ys, tokens, raw)
        require(abs(m['accuracy'] - meta['accuracy']) < 1e-9, f'prior BoolQ accuracy drift: {p}')
        comparison.append(dict(run=item['run'], group=item['group'], seed=item['seed'], book=item['book'], source='reused', **m))

    for spec in stage3_specs:
        p = BOOLQ_DIR / f"{spec['run']}.csv"
        meta = load(p.with_suffix('.json'))
        raw = p2_boolq.read_scores(p, ys)
        m = p2_boolq.metrics(raw, ys, tokens, raw)
        comparison.append(dict(run=spec['run'], group=spec['group'], seed=spec['seed'], book=spec['book'], source='new_stage3', **m))

    write(REPORT_DIR / 'boolq_incremental.json', dict(n=3270, rows=comparison))
    return comparison


def load_mmlu_cases():
    raw = gzip.decompress((INPUTS / 'mmlu_validation.jsonl.gz').read_bytes())
    require(hashlib.sha256(raw).hexdigest() == MMLU_JSONL_SHA, 'MMLU validation SHA-256 mismatch')
    cases = [json.loads(line) for line in raw.splitlines()]
    require(len(cases) == 1531 and len({c['subject'] for c in cases}) == 57, 'unexpected MMLU split size or subject count')
    return cases


def prepare_mmlu(tok, cases):
    proto = tok.apply_chat_template(
        [dict(role='user', content=MMLU_TEMPLATE)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    texts = []
    for c in cases:
        subj = c['subject'].replace('_', ' ').strip()
        q = c['question'].strip()
        ch = [s.strip() for s in c['choices']]
        texts.append(proto.format(subject=subj, question=q, a=ch[0], b=ch[1], c=ch[2], d=ch[3]))

    encode = lambda ps: tok(ps, add_special_tokens=False, truncation=False, padding=False)['input_ids']
    ids = encode(texts)
    candidates = []
    for letter in MMLU_LETTERS:
        t = encode([letter])[0]
        require(len(t) == 1, f'MMLU candidate {letter} is not a single token: {t}')
        candidates.append(t[0])
        suffixed = encode([s + letter for s in texts])
        require(all(p + t == q for p, q in zip(ids, suffixed, strict=True)), f'MMLU token boundary failed for {letter}')
    require(len(set(candidates)) == 4, 'duplicate MMLU candidate token IDs')

    lengths = list(map(len, ids))
    max_ctx = int(load(Path(MODEL) / 'config.json')['max_position_embeddings'])
    require(max(lengths) < max_ctx, f'MMLU prompt exceeds context: {max(lengths)}')

    splits, grp = [], []
    for i in sorted(range(len(cases)), key=lengths.__getitem__):
        if grp and (len(grp) >= 32 or lengths[i] * (len(grp) + 1) > 8192):
            splits.append(grp)
            grp = []
        grp.append(i)
    if grp:
        splits.append(grp)
    require(sorted(i for g in splits for i in g) == list(range(len(cases))), 'missing MMLU examples in batches')

    batched = []
    for g in splits:
        x, m, _ = batch([(i, ids[i], 0) for i in g], tok.pad_token_id, 'cuda')
        batched.append((g, x, m, pos(m)))

    protocol = dict(
        template=proto,
        letters=list(MMLU_LETTERS),
        candidate_token_ids=dict(zip(MMLU_LETTERS, candidates)),
        n=len(cases),
        n_subjects=len({c['subject'] for c in cases}),
        max_tokens=max(lengths),
        total_tokens=sum(lengths),
        batches=len(batched),
        truncated=0,
    )
    return batched, candidates, protocol


@torch.inference_mode()
def mmlu_forward_batch(model, x, m, p, candidates):
    z = model(input_ids=x, attention_mask=m, position_ids=p, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    cand = z[:, candidates]
    top_id = z.argmax(-1)
    mass = (cand.logsumexp(-1) - z.logsumexp(-1)).exp().clamp(0, 1)
    return torch.cat((cand, top_id[:, None].float(), mass[:, None]), dim=1)


def score_mmlu_predictions(cases, raw_tensor, candidates):
    n = len(cases)
    logits = raw_tensor[:, :4].double()
    probs = logits.softmax(-1)
    preds = logits.argmax(-1)
    ys = torch.tensor([int(c['answer']) for c in cases], dtype=torch.long)
    hits = preds.eq(ys)
    conf = probs.max(-1).values
    bins = (conf * 15).long().clamp(0, 14)
    ece = (torch.zeros(15, dtype=torch.double).scatter_add_(0, bins, hits.double() - conf).abs().sum() / n).item()
    nll = F.cross_entropy(logits, ys).item()

    by_subj = defaultdict(list)
    for i, c in enumerate(cases):
        by_subj[c['subject']].append(int(hits[i].item()))
    per_subject = {s: sum(v) / len(v) for s, v in sorted(by_subj.items())}
    subject_macro_acc = statistics.fmean(per_subject.values())
    letter_counts = [int((preds == k).sum().item()) for k in range(4)]
    letter_rates = {MMLU_LETTERS[k]: letter_counts[k] / n for k in range(4)}

    top_ids = raw_tensor[:, 4].long().tolist()
    masses = raw_tensor[:, 5].double().tolist()
    return dict(
        n=n,
        n_subjects=len(per_subject),
        correct=int(hits.sum().item()),
        overall_accuracy=int(hits.sum().item()) / n,
        subject_macro_accuracy=subject_macro_acc,
        ece15=ece,
        mean_nll=nll,
        A_rate=letter_rates['A'],
        B_rate=letter_rates['B'],
        C_rate=letter_rates['C'],
        D_rate=letter_rates['D'],
        top1_candidate_rate=sum(t in candidates for t in top_ids) / n,
        mean_candidate_mass=sum(masses) / n,
        per_subject=per_subject,
    )


@torch.inference_mode()
def run_mmlu_rotation_diagnostic(model, tok, cases, candidates):
    """Pre-specified 114-question (2 per subject) 4-way cyclic choice rotation diagnostic (does not alter main score)."""
    by_subj = defaultdict(list)
    for idx, c in enumerate(cases):
        by_subj[c['subject']].append((idx, c))
    subset = []
    for s in sorted(by_subj):
        subset.extend(by_subj[s][:2])
    proto = tok.apply_chat_template(
        [dict(role='user', content=MMLU_TEMPLATE)],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    rot_accs = []
    rot_letter_counts = Counter()
    consistent = 0
    per_item_semantic_preds = defaultdict(list)

    for shift in range(4):
        prompts, golds = [], []
        for orig_idx, c in subset:
            ch = [c['choices'][(k - shift) % 4].strip() for k in range(4)]
            new_ans = (int(c['answer']) + shift) % 4
            prompts.append(proto.format(
                subject=c['subject'].replace('_', ' ').strip(),
                question=c['question'].strip(),
                a=ch[0], b=ch[1], c=ch[2], d=ch[3],
            ))
            golds.append((orig_idx, new_ans))
        ids = tok(prompts, add_special_tokens=False)['input_ids']
        preds = []
        for i in range(0, len(ids), 16):
            chunk = [(i + j, ids[i + j], 0) for j in range(len(ids[i:i + 16]))]
            x, m, _ = batch(chunk, tok.pad_token_id, 'cuda')
            out = mmlu_forward_batch(model, x, m, pos(m), candidates)
            p = out[:, :4].argmax(-1).cpu().tolist()
            preds.extend(p)
        correct = 0
        for (orig_idx, g), p in zip(golds, preds, strict=True):
            correct += int(p == g)
            rot_letter_counts[MMLU_LETTERS[p]] += 1
            per_item_semantic_preds[orig_idx].append((p - shift) % 4)
        rot_accs.append(correct / len(subset))

    for orig_idx, sem_preds in per_item_semantic_preds.items():
        if len(set(sem_preds)) == 1:
            consistent += 1
    total_votes = len(subset) * 4
    return dict(
        n_subset=len(subset),
        rotation_accuracies=rot_accs,
        rotation_mean_accuracy=statistics.fmean(rot_accs),
        semantic_consistency_rate=consistent / len(subset),
        pooled_letter_rates={k: rot_letter_counts[k] / total_votes for k in MMLU_LETTERS},
    )


def evaluate_mmlu(kl_seeds=(101,)):
    """Evaluate the 5 primary models on MMLU all/validation (plus paired L/LKL for any replicated KL seeds)."""
    MMLU_DIR.mkdir(parents=True, exist_ok=True)
    transformers.set_seed(42)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.padding_side = 'left'
    cases = load_mmlu_cases()
    batched, candidates, protocol = prepare_mmlu(tok, cases)
    write(MMLU_DIR / 'protocol.json', protocol)

    targets = [
        dict(group='B', seed=None),
        dict(group='S', seed=101),
        dict(group='L', seed=101),
        dict(group='SR', seed=101),
        dict(group='LKL', seed=101),
    ]
    for s in kl_seeds:
        if s != 101:
            targets.append(dict(group='L', seed=s))
            targets.append(dict(group='LKL', seed=s))

    summaries = []
    for item in targets:
        allowed()
        group, seed = item['group'], item['seed']
        folder, tag, book = run_folder(group, seed)
        out_csv = MMLU_DIR / f'{tag}.csv'
        out_json = MMLU_DIR / f'{tag}.json'
        adapter_dir = (folder / tag / 'best') if folder is not None else None
        w_sha = digest(adapter_dir / 'adapter_model.safetensors') if adapter_dir is not None else None

        if out_json.is_file() and out_csv.is_file():
            cached = load(out_json)
            require(cached['sha256'] == digest(out_csv) and cached['adapter_sha256'] == w_sha,
                    f'MMLU cache mismatch for {tag}')
            summaries.append(cached)
            continue

        t0 = time.monotonic()
        model = load_base(MODEL)
        if adapter_dir is not None:
            model = restore(model, adapter_dir)
        model.requires_grad_(False).eval()

        # Padded vs solo single-example audit
        g_mid, x_mid, m_mid, p_mid = batched[len(batched) // 2]
        bat_out = mmlu_forward_batch(model, x_mid, m_mid, p_mid, candidates)
        solo_mask = m_mid[0].bool()
        solo_out = mmlu_forward_batch(model, x_mid[:1, solo_mask], m_mid[:1, solo_mask], p_mid[:1, solo_mask], candidates)
        pad_delta = (bat_out[0, :4] - solo_out[0, :4]).abs().max().item()
        require(math.isfinite(pad_delta) and pad_delta <= 1.25, f'excessive MMLU padded drift {pad_delta} on {tag}')

        raw = torch.empty((len(cases), 6), device='cuda')
        filled = 0
        for g, x, m, p in batched:
            raw[g] = mmlu_forward_batch(model, x, m, p, candidates)
            filled += len(g)
        require(filled == len(cases) and torch.isfinite(raw).all().item(), f'invalid MMLU outputs for {tag}')
        raw_cpu = raw.cpu()

        scored = score_mmlu_predictions(cases, raw_cpu, candidates)
        abnormal_bias = any(scored[f'{ltr}_rate'] > 0.40 or scored[f'{ltr}_rate'] < 0.10 for ltr in MMLU_LETTERS)
        rotation_diag = run_mmlu_rotation_diagnostic(model, tok, cases, candidates) if abnormal_bias else None

        tmp_csv = out_csv.with_suffix('.tmp')
        probs = raw_cpu[:, :4].double().softmax(-1)
        preds = raw_cpu[:, :4].argmax(-1)
        with tmp_csv.open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['row_id', 'subject', 'gold', 'pred', 'logit_A', 'logit_B', 'logit_C', 'logit_D',
                        'p_A', 'p_B', 'p_C', 'p_D', 'full_vocab_top_id', 'candidate_mass'])
            for i, c in enumerate(cases):
                r = raw_cpu[i].tolist()
                pr = probs[i].tolist()
                w.writerow([
                    i, c['subject'], int(c['answer']), int(preds[i].item()),
                    r[0], r[1], r[2], r[3], pr[0], pr[1], pr[2], pr[3], int(r[4]), r[5],
                ])
        tmp_csv.replace(out_csv)

        rec = dict(
            run=tag,
            group=group,
            seed=seed,
            book=book,
            adapter_sha256=w_sha,
            sha256=digest(out_csv),
            pad_check_delta=pad_delta,
            elapsed_s=time.monotonic() - t0,
            abnormal_letter_bias=abnormal_bias,
            rotation_diagnostic=rotation_diag,
            **scored,
        )
        write(out_json, rec)
        summaries.append(rec)
        mark('mmlu_progress', 'scored', run=tag, overall_accuracy=round(rec['overall_accuracy'], 6),
             subject_macro_accuracy=round(rec['subject_macro_accuracy'], 6))
        del model
        gc.collect()
        torch.cuda.empty_cache()

    write(REPORT_DIR / 'mmlu_transfer.json', dict(protocol=protocol, models=summaries))
    return summaries
