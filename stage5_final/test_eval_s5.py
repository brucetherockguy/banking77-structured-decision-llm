"""Official BANKING77 3,080-row test-set evaluation: dual readout, pre-locked T* calibration, permutations, and cascade."""
from pathlib import Path
import gc, json, math, os, statistics, time
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import numpy as np
import torch
from transformers import AutoTokenizer

from adapters import restore
from audit import compare, metric
from decision import Codec, batch, generate, metrics as decision_metrics, predict, summarize as decision_summarize
from run import load_base, tick
import autofinish18 as p1
from stage4.calibrate import calibration_metrics_np, log_softmax_np
from stage4.collaborate import TARGET_DEFERRAL_RATES, system_ece15
from stage4.config_s4 import CALIB_DIR as S4_CALIB_DIR, COLLAB_DIR as S4_COLLAB_DIR

from .config_s5 import (
    COLLAB_TEST_DIR, EVAL_BATCH, MAP_NUM, MODEL_17B, PERM_SEEDS, PERM_TEST_DIR,
    REPORT_DIR, RUNS06, SEEDS, TEST_DIR, allowed, digest, frozen_test_roster,
    load, load_official_test, mark, require, write,
)


@torch.inference_mode()
def evaluate_one_test_model(entry, tok_cache, test_rows):
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    tag = entry['run']
    out_jsonl = TEST_DIR / f'{tag}.jsonl'
    out_json = TEST_DIR / f'{tag}.json'
    w_sha = entry['weights_sha256']
    t_star = entry['locked_temperature']

    if out_json.is_file() and out_jsonl.is_file():
        cached = load(out_json)
        require(
            cached['run'] == tag
            and cached['sha256'] == digest(out_jsonl)
            and cached['weights_sha256'] == w_sha
            and abs(cached['locked_temperature'] - t_star) < 1e-11,
            f'cached test readout mismatch for {tag}',
        )
        return cached

    mpath = entry['model']
    if mpath not in tok_cache:
        t = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
        t.padding_side = 'left'
        tok_cache[mpath] = t
    tok = tok_cache[mpath]

    codec = Codec(tok, entry['book'])
    encoded = codec.encode(test_rows)
    require(len(encoded) == 3080, 'expected 3,080 encoded test rows')

    d = Path(entry['folder']) / tag
    base = load_base(mpath)
    model = base if entry.get('is_base') else restore(base, d / 'best')
    model.eval()
    digits = torch.tensor(codec.digits, device='cuda')

    chunks = [batch(encoded[i:i + EVAL_BATCH], tok.pad_token_id, 'cuda') for i in range(0, 3080, EVAL_BATCH)]
    x0, m0, _ = chunks[0]
    predict(model, x0, m0, digits)
    generate(model, x0, m0, tok)

    t0 = tick()
    pred_outs = []
    ys = []
    for x, m, y in chunks:
        p = predict(model, x, m, digits)
        pred_outs.append({k: v.cpu() for k, v in p.items()})
        ys.append(y.cpu())
    tree_wall_s = tick() - t0

    t0 = tick()
    greedy = [v for x, m, _ in chunks for v in generate(model, x, m, tok)]
    gen_wall_s = tick() - t0

    y_tensor = torch.cat(ys, 0)
    merged_preds = {k: torch.cat([o[k] for o in pred_outs], 0) for k in pred_outs[0]}
    struct_summary = decision_summarize(merged_preds, y_tensor)

    tree_logp_np = merged_preds['tree'].numpy().astype(np.float64)
    y_np = y_tensor.numpy().astype(np.int64)

    cal_pre = calibration_metrics_np(tree_logp_np, y_np, temperature=1.0)
    cal_post = calibration_metrics_np(tree_logp_np, y_np, temperature=t_star)
    top1_changed = int((cal_pre['preds'] != cal_post['preds']).sum())
    require(top1_changed == 0, f'Top-1 changed after T* scaling on official test set for {tag}')

    gen_codes = torch.tensor([g[0] for g in greedy], dtype=torch.long)
    gen_confs = torch.tensor([g[2] for g in greedy], dtype=torch.float64)
    gen_summary = decision_metrics(y_tensor, gen_codes, gen_confs)

    paired_diff = compare(y_np.tolist(), cal_pre['preds'].tolist(), gen_codes.tolist())

    # Save full 3,080-row predictions & 77-class tree log-probabilities for downstream bootstrap & case analysis
    tmp = out_jsonl.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for i, (row_id, _, target) in enumerate(encoded):
            rec = dict(
                row_id=row_id,
                gold_code=int(target),
                tree_code=int(cal_pre['preds'][i]),
                tree_conf_uncal=float(cal_pre['confs'][i]),
                tree_conf_cal=float(cal_post['confs'][i]),
                gen_code=int(greedy[i][0]),
                generated_text=greedy[i][1],
                gen_confidence=float(greedy[i][2]),
                tree_logp=[round(float(x), 6) for x in tree_logp_np[i]],
            )
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(out_jsonl)

    res = dict(
        run=tag,
        display_run=entry['display_run'],
        size=entry['size'],
        group=entry['group'],
        seed=entry['seed'],
        book=entry['book'],
        is_base=bool(entry.get('is_base', False)),
        weights_sha256=w_sha,
        sha256=digest(out_jsonl),
        n=3080,
        eval_batch=EVAL_BATCH,
        locked_temperature=t_star,
        top1_changed_after_calib=top1_changed,
        batch8_tree_ms_per_sample=tree_wall_s * 1000.0 / 3080.0,
        batch8_gen_ms_per_sample=gen_wall_s * 1000.0 / 3080.0,
        tree=struct_summary['tree'],
        tree_calibrated=dict(
            temperature=t_star,
            accuracy=cal_post['accuracy'],
            macro_f1=struct_summary['tree']['macro_f1'],
            ece15=cal_post['ece15'],
            mce15=cal_post['mce15'],
            nll=cal_post['nll'],
            brier=cal_post['brier'],
            mean_confidence=cal_post['mean_confidence'],
            overconfidence=cal_post['overconfidence'],
        ),
        tree_uncalibrated_extra=dict(
            mce15=cal_pre['mce15'],
            brier=cal_pre['brier'],
            mean_confidence=cal_pre['mean_confidence'],
            overconfidence=cal_pre['overconfidence'],
        ),
        reliability_bins_uncal=cal_pre['bins'],
        reliability_bins_cal=cal_post['bins'],
        raw2=struct_summary['raw2'],
        corrected=struct_summary['corrected'],
        root_nll=struct_summary['root_nll'],
        units_nll=struct_summary['units_nll'],
        root_acc=struct_summary['root_acc'],
        generation=gen_summary,
        tree_vs_generation=paired_diff,
    )
    write(out_json, res)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


@torch.inference_mode()
def evaluate_test_permutations(test_rows):
    """Evaluate 1.7B_L_L_s101 vs 1.7B_LP_L_s101 across orig + 701/702/703 unseen permutations on 3,080 test items."""
    PERM_TEST_DIR.mkdir(parents=True, exist_ok=True)
    out_file = PERM_TEST_DIR / 'permutation_test_summary.json'
    if out_file.is_file():
        return load(out_file)

    tok = AutoTokenizer.from_pretrained(MODEL_17B, local_files_only=True)
    tok.padding_side = 'left'
    codecs = {'orig': Codec(tok, 'L', order_seed=None)}
    for ps in PERM_SEEDS:
        c = Codec(tok, 'L', order_seed=ps)
        require(c.code_to_label == codecs['orig'].code_to_label, f'code bijection altered by perm {ps}')
        codecs[str(ps)] = c
    encoded_by_order = {k: c.encode(test_rows) for k, c in codecs.items()}
    digits = torch.tensor(codecs['orig'].digits, device='cuda')

    summaries = []
    for group, folder, tag in [
        ('L', Path('runs'), '1.7B_L_L_s101'),
        ('LP', Path('stage3/runs'), '1.7B_LP_L_s101'),
    ]:
        allowed()
        model = restore(load_base(MODEL_17B), folder / tag / 'best')
        model.eval()
        preds_by_order = {}
        per_order = []
        for key in ('orig', '701', '702', '703'):
            rows = encoded_by_order[key]
            chunks = [batch(rows[i:i + EVAL_BATCH], tok.pad_token_id, 'cuda') for i in range(0, 3080, EVAL_BATCH)]
            ys, outs = [], []
            for x, m, y in chunks:
                p = predict(model, x, m, digits)
                outs.append({name: val.cpu() for name, val in p.items()})
                ys.append(y.cpu())
            y_all = torch.cat(ys, 0)
            merged = {name: torch.cat([o[name] for o in outs], 0) for name in outs[0]}
            s = decision_summarize(merged, y_all)
            preds_by_order[key] = merged['tree'].argmax(-1).tolist()
            per_order.append(dict(
                run=tag, group=group, seed=101, order=key,
                accuracy=s['tree']['accuracy'], macro_f1=s['tree']['macro_f1'],
                ece15=s['tree']['ece15'], nll=s['tree']['nll'],
            ))
        orig_p = preds_by_order['orig']
        flips = {
            key: sum(int(a != b) for a, b in zip(orig_p, preds_by_order[key], strict=True)) / 3080.0
            for key in ('701', '702', '703')
        }
        for r in per_order:
            r['flip_vs_orig'] = 0.0 if r['order'] == 'orig' else flips[r['order']]
        perm_only = [r for r in per_order if r['order'] != 'orig']
        summaries.append(dict(
            run=tag, group=group, seed=101,
            orig_accuracy=per_order[0]['accuracy'],
            orig_macro_f1=per_order[0]['macro_f1'],
            perm_mean_accuracy=statistics.fmean(r['accuracy'] for r in perm_only),
            perm_mean_macro_f1=statistics.fmean(r['macro_f1'] for r in perm_only),
            worst_all4_accuracy=min(r['accuracy'] for r in per_order),
            mean_flip_rate=statistics.fmean(flips.values()),
            max_flip_rate=max(flips.values()),
            per_order=per_order,
        ))
        del model
        gc.collect()
        torch.cuda.empty_cache()

    res = dict(n=3080, perm_seeds=list(PERM_SEEDS), summaries=summaries)
    write(out_file, res)
    return res


def evaluate_test_collaboration():
    """Evaluate 0.6B -> 1.7B collaboration on 3,080 test items using strictly pre-locked calib T* and calib quantile thresholds."""
    COLLAB_TEST_DIR.mkdir(parents=True, exist_ok=True)
    books, canonical_labels, _ = p1.dataset()

    def load_canon_test(run_tag, book, t_star):
        book_map = books[book]
        code_to_canon = [None] * 77
        for lname in canonical_labels:
            code_to_canon[int(book_map[lname])] = canonical_labels.index(lname)
        remap = np.array(code_to_canon, dtype=np.int64)

        rows = [json.loads(l) for l in (TEST_DIR / f'{run_tag}.jsonl').read_text(encoding='utf-8').splitlines()]
        logp = np.array([r['tree_logp'] for r in rows], dtype=np.float64)
        y_code = np.array([int(r['gold_code']) for r in rows], dtype=np.int64)
        raw_p = np.exp(log_softmax_np(logp))
        cal_p = np.exp(log_softmax_np(logp / t_star))
        return remap[y_code], remap[raw_p.argmax(-1)], raw_p.max(-1), cal_p.max(-1)

    def load_calib_threshold(small_tag, t_s, q):
        c_rows = [json.loads(l) for l in (S4_CALIB_DIR / f'{small_tag}_calib.jsonl').read_text(encoding='utf-8').splitlines()]
        c_logp = np.array([r['tree'] for r in c_rows], dtype=np.float64)
        c_cal_conf = np.exp(log_softmax_np(c_logp / t_s)).max(-1)
        return float(np.quantile(c_cal_conf, q))

    all_rows = []
    for pair_name, gs, gl in [
        ('SR_0.6B_to_SR_1.7B', 'SR', 'SR'),
        ('L_0.6B_to_L_1.7B', 'L', 'L'),
        ('L_0.6B_to_LKL_1.7B', 'L', 'LKL'),
        ('S_0.6B_to_S_1.7B', 'S', 'S'),
    ]:
        for seed in SEEDS:
            rnum = MAP_NUM[seed]
            bs = f'R{rnum}' if gs == 'SR' else 'L'
            bl = f'R{rnum}' if gl == 'SR' else 'L'
            stag = f'0.6B_{gs}_{bs}_s{seed}'
            ltag = f'1.7B_{gl}_{bl}_s{seed}'
            ts = load(S4_CALIB_DIR / f'{stag}.json')['temperature']
            tl = load(S4_CALIB_DIR / f'{ltag}.json')['temperature']

            ys, ps, cs_raw, cs_cal = load_canon_test(stag, bs, ts)
            yl, pl, cl_raw, cl_cal = load_canon_test(ltag, bl, tl)
            require(np.array_equal(ys, yl), 'canonical gold mismatch on test collaboration')
            y_list = ys.tolist()
            n = len(y_list)
            hit_s = (ps == ys).astype(np.float64)
            hit_l = (pl == ys).astype(np.float64)

            for pol, rate, pr, rc, cc in [
                ('all_small_0.6B', 0.0, ps, cs_raw, cs_cal),
                ('all_large_1.7B', 1.0, pl, cl_raw, cl_cal),
            ]:
                m = metric(y_list, pr.tolist())
                all_rows.append(dict(
                    pair=pair_name, seed=seed, small_run=stag, large_run=ltag,
                    policy=pol, target_deferral=rate, actual_deferral=rate, threshold_cal=None,
                    accuracy=m['accuracy'], macro_f1=m['macro_f1'],
                    random_matched_accuracy=m['accuracy'], gain_over_random_acc=0.0,
                    system_ece15_uncalibrated=system_ece15(ys, pr, rc),
                    system_ece15_calibrated=system_ece15(ys, pr, cc),
                ))

            for q in TARGET_DEFERRAL_RATES:
                tau = load_calib_threshold(stag, ts, q)
                defer = cs_cal < tau
                act_r = float(defer.mean())
                routed_p = np.where(defer, pl, ps)
                routed_rc = np.where(defer, cl_raw, cs_raw)
                routed_cc = np.where(defer, cl_cal, cs_cal)
                m = metric(y_list, routed_p.tolist())
                rand_acc = float((1.0 - act_r) * hit_s.mean() + act_r * hit_l.mean())
                all_rows.append(dict(
                    pair=pair_name, seed=seed, small_run=stag, large_run=ltag,
                    policy='confidence_deferral', target_deferral=q, actual_deferral=act_r, threshold_cal=tau,
                    accuracy=m['accuracy'], macro_f1=m['macro_f1'],
                    random_matched_accuracy=rand_acc, gain_over_random_acc=m['accuracy'] - rand_acc,
                    system_ece15_uncalibrated=system_ece15(ys, routed_p, routed_rc),
                    system_ece15_calibrated=system_ece15(ys, routed_p, routed_cc),
                ))

    grouped = {}
    for r in all_rows:
        grouped.setdefault((r['pair'], r['policy'], r['target_deferral']), []).append(r)
    agg = []
    for (pair_name, pol, t_def), sub in grouped.items():
        agg.append(dict(
            pair=pair_name, policy=pol, target_deferral=t_def, n_seeds=len(sub),
            mean_actual_deferral=statistics.fmean(x['actual_deferral'] for x in sub),
            mean_accuracy=statistics.fmean(x['accuracy'] for x in sub),
            sd_accuracy=statistics.stdev(x['accuracy'] for x in sub) if len(sub) > 1 else 0.0,
            mean_macro_f1=statistics.fmean(x['macro_f1'] for x in sub),
            mean_random_matched_accuracy=statistics.fmean(x['random_matched_accuracy'] for x in sub),
            mean_gain_over_random_acc=statistics.fmean(x['gain_over_random_acc'] for x in sub),
            mean_ece15_uncalibrated=statistics.fmean(x['system_ece15_uncalibrated'] for x in sub),
            mean_ece15_calibrated=statistics.fmean(x['system_ece15_calibrated'] for x in sub),
        ))
    out = dict(n_test=3080, per_seed=all_rows, grouped=agg)
    write(COLLAB_TEST_DIR / 'test_collaboration.json', out)
    return out


def run_test_eval_all():
    test_rows = load_official_test()
    roster = frozen_test_roster()
    tok_cache = {}
    summaries = []

    for idx, entry in enumerate(roster, 1):
        allowed()
        res = evaluate_one_test_model(entry, tok_cache, test_rows)
        summaries.append(res)
        mark('test_progress', 'scored', index=idx, total=len(roster), run=entry['display_run'],
             tree_acc=round(res['tree']['accuracy'], 6),
             tree_f1=round(res['tree']['macro_f1'], 6),
             ece_uncal=round(res['tree']['ece15'], 5),
             ece_cal=round(res['tree_calibrated']['ece15'], 5),
             gen_acc=round(res['generation']['accuracy'], 6),
             gen_inv=res['generation']['invalid'])

    mark('test_progress', 'permutations_test')
    perm_test = evaluate_test_permutations(test_rows)

    mark('test_progress', 'collaboration_test')
    collab_test = evaluate_test_collaboration()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    write(REPORT_DIR / 'official_test_all.json', dict(n_models=len(summaries), models=summaries))
    mark('test_progress', 'complete', n_models=len(summaries))
    return dict(models=summaries, permutations=perm_test, collaboration=collab_test)


if __name__ == '__main__':
    run_test_eval_all()
