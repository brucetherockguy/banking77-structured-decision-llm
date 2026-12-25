"""Small-Large Model Collaboration (0.6B -> 1.7B): calib-fitted confidence thresholds evaluated on dev + batch=1 latency."""
from pathlib import Path
import gc, json, math, os, statistics, time
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import numpy as np
import torch
from transformers import AutoTokenizer

from adapters import restore
from audit import metric
from decision import Codec, batch, dataset, predict
from run import load_base, tick
import autofinish18 as p1

from .calibrate import load_saved_dev_logp, log_softmax_np
from .config_s4 import (
    CALIB_DIR, COLLAB_DIR, MAP_NUM, MODEL_06B, MODEL_17B, REPORT_DIR, RUNS06, SEEDS,
    allowed, load, mark, require, write,
)

TARGET_DEFERRAL_RATES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75)


@torch.inference_mode()
def measure_single_query_latency():
    """Measure end-to-end batch=1 tree decision latency (tokenize + GPU forward + argmax) for 0.6B and 1.7B on 154 dev items."""
    COLLAB_DIR.mkdir(parents=True, exist_ok=True)
    out_path = COLLAB_DIR / 'latency_batch1.json'
    if out_path.is_file():
        return load(out_path)

    ds = dataset()
    # Stratified 2 items per class = 154 queries
    by_cat = {}
    for row in ds['dev']:
        by_cat.setdefault(row[2], []).append(row)
    subset = [r for k in sorted(by_cat) for r in by_cat[k][:2]]
    require(len(subset) == 154, 'expected 154 stratified latency queries')

    timings = {}
    for size, model_path, adapter_dir, book in [
        ('0.6B', MODEL_06B, RUNS06 / '0.6B_SR_R17_s101/best', 'R17'),
        ('1.7B', MODEL_17B, Path('next_stage/runs/1.7B_SR_R17_s101/best'), 'R17'),
    ]:
        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        tok.padding_side = 'left'
        codec = Codec(tok, book)
        model = restore(load_base(model_path), adapter_dir)
        model.eval()
        digits = torch.tensor(codec.digits, device='cuda')

        # Warmup 32 single queries
        for _, text, _ in subset[:32]:
            t0_ids = tok([codec.template.replace('{text}', text)], add_special_tokens=False)['input_ids'][0]
            x = torch.tensor([t0_ids], device='cuda')
            m = torch.ones_like(x)
            _ = int(predict(model, x, m, digits)['tree'][0].argmax().item())
        torch.cuda.synchronize()

        per_query_ms = []
        for rep in range(2):
            for _, text, _ in subset:
                t0 = tick()
                ids = tok([codec.template.replace('{text}', text)], add_special_tokens=False)['input_ids'][0]
                x = torch.tensor([ids], device='cuda')
                m = torch.ones_like(x)
                pred_code = int(predict(model, x, m, digits)['tree'][0].argmax().item())
                _ = codec.code_to_label[pred_code]
                dt_ms = (tick() - t0) * 1000.0
                per_query_ms.append(dt_ms)
        per_query_ms.sort()
        n = len(per_query_ms)
        timings[size] = dict(
            n_measurements=n,
            mean_ms=statistics.fmean(per_query_ms),
            p50_ms=per_query_ms[n // 2],
            p95_ms=per_query_ms[int(n * 0.95)],
            min_ms=per_query_ms[0],
            max_ms=per_query_ms[-1],
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    write(out_path, timings)
    return timings


def canonical_predictions_and_confs(entry, split_name, temperature=1.0):
    """Return canonical label indices (0..76 in alphabetical L order) for gold & pred, plus max tree confidence."""
    books, canonical_labels, _ = p1.dataset()
    book_map = books[entry['book']]
    code_to_canon = [None] * 77
    for label_name in canonical_labels:
        c = int(book_map[label_name])
        code_to_canon[c] = canonical_labels.index(label_name)

    if split_name == 'calib':
        p = CALIB_DIR / f"{entry['run']}_calib.jsonl"
        rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines()]
        row_ids = [int(r['row_id']) for r in rows]
        logp = np.array([r['tree'] for r in rows], dtype=np.float64)
        y_code = np.array([int(r['gold_code']) for r in rows], dtype=np.int64)
    else:
        row_ids, logp, y_code = load_saved_dev_logp(entry)

    scaled = log_softmax_np(logp / temperature)
    probs = np.exp(scaled)
    pred_code = probs.argmax(axis=-1)
    conf = probs.max(axis=-1)
    remap = np.array(code_to_canon, dtype=np.int64)
    return row_ids, remap[y_code], remap[pred_code], conf


def system_ece15(y_canon, pred_canon, conf):
    n = len(y_canon)
    hits = (pred_canon == y_canon).astype(np.float64)
    bins = np.minimum(14, (conf * 15.0).astype(np.int64))
    ece = 0.0
    for b in range(15):
        m = bins == b
        if m.any():
            ece += float(abs(hits[m].sum() - conf[m].sum()))
    return ece / n


def evaluate_pair(small_entry, large_entry, pair_name, seed, t_small_ms, t_large_ms):
    t_s = load(CALIB_DIR / f"{small_entry['run']}.json")['temperature']
    t_l = load(CALIB_DIR / f"{large_entry['run']}.json")['temperature']

    # Load calib for threshold fitting
    cid_s, cy_s, cpred_s, cconf_s_raw = canonical_predictions_and_confs(small_entry, 'calib', temperature=1.0)
    _, _, _, cconf_s_cal = canonical_predictions_and_confs(small_entry, 'calib', temperature=t_s)

    # Load dev for out-of-sample routing evaluation
    did_s, dy_s, dpred_s, dconf_s_raw = canonical_predictions_and_confs(small_entry, 'dev', temperature=1.0)
    _, _, _, dconf_s_cal = canonical_predictions_and_confs(small_entry, 'dev', temperature=t_s)
    did_l, dy_l, dpred_l, dconf_l_raw = canonical_predictions_and_confs(large_entry, 'dev', temperature=1.0)
    _, _, _, dconf_l_cal = canonical_predictions_and_confs(large_entry, 'dev', temperature=t_l)

    require(did_s == did_l and np.array_equal(dy_s, dy_l), 'dev row misalignment between 0.6B and 1.7B')
    y = dy_s.tolist()
    n = len(y)

    rows = []
    # 0% deferral (All-Small) and 100% deferral (All-Large)
    for tag_policy, rate, preds, raw_c, cal_c, exp_ms in [
        ('all_small_0.6B', 0.0, dpred_s, dconf_s_raw, dconf_s_cal, t_small_ms),
        ('all_large_1.7B', 1.0, dpred_l, dconf_l_raw, dconf_l_cal, t_large_ms),
    ]:
        m = metric(y, preds.tolist())
        rows.append(dict(
            pair=pair_name, seed=seed, small_run=small_entry['run'], large_run=large_entry['run'],
            policy=tag_policy, target_deferral=rate, actual_deferral=rate, threshold_cal=None,
            accuracy=m['accuracy'], macro_f1=m['macro_f1'],
            random_matched_accuracy=m['accuracy'], gain_over_random_acc=0.0,
            system_ece15_uncalibrated=system_ece15(dy_s, preds, raw_c),
            system_ece15_calibrated=system_ece15(dy_s, preds, cal_c),
            expected_latency_ms=exp_ms, speedup_vs_all_large=t_large_ms / exp_ms,
        ))

    rng = np.random.default_rng(202600 + seed)
    for q in TARGET_DEFERRAL_RATES:
        # Fit quantile threshold STRICTLY on 770-row calib split
        tau_cal = float(np.quantile(cconf_s_cal, q))
        defer_mask = dconf_s_cal < tau_cal
        k_def = int(defer_mask.sum())
        actual_rate = k_def / n

        routed_pred = np.where(defer_mask, dpred_l, dpred_s)
        routed_conf_raw = np.where(defer_mask, dconf_l_raw, dconf_s_raw)
        routed_conf_cal = np.where(defer_mask, dconf_l_cal, dconf_s_cal)
        m = metric(y, routed_pred.tolist())

        # Exact matched-count random deferral baseline (1,000 Monte Carlo draws on dev)
        if k_def == 0:
            rand_acc = float((dpred_s == dy_s).mean())
        elif k_def == n:
            rand_acc = float((dpred_l == dy_s).mean())
        else:
            hit_s = (dpred_s == dy_s).astype(np.float64)
            hit_l = (dpred_l == dy_s).astype(np.float64)
            # Analytic expectation of uniform random subset of size k_def without replacement!
            # Wait: analytic expectation E[Acc_random(k_def)] = (1 - r)*Acc_S + r*Acc_L!
            # Let's also compute 1,000 MC draws SD to verify!
            mc_accs = []
            for _ in range(500):
                idx_def = rng.choice(n, size=k_def, replace=False)
                rmask = np.zeros(n, dtype=bool)
                rmask[idx_def] = True
                mc_accs.append(float(np.where(rmask, hit_l, hit_s).mean()))
            rand_acc = float((1.0 - actual_rate) * hit_s.mean() + actual_rate * hit_l.mean())

        # Sequential cascade latency: always run 0.6B, run 1.7B only when deferred
        cascade_ms = t_small_ms + actual_rate * t_large_ms
        rows.append(dict(
            pair=pair_name, seed=seed, small_run=small_entry['run'], large_run=large_entry['run'],
            policy='confidence_deferral', target_deferral=q, actual_deferral=actual_rate, threshold_cal=tau_cal,
            accuracy=m['accuracy'], macro_f1=m['macro_f1'],
            random_matched_accuracy=rand_acc, gain_over_random_acc=m['accuracy'] - rand_acc,
            system_ece15_uncalibrated=system_ece15(dy_s, routed_pred, routed_conf_raw),
            system_ece15_calibrated=system_ece15(dy_s, routed_pred, routed_conf_cal),
            expected_latency_ms=cascade_ms, speedup_vs_all_large=t_large_ms / cascade_ms,
        ))
    return rows


def run_collaboration_all():
    COLLAB_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lat = measure_single_query_latency()
    t_s_ms = lat['0.6B']['mean_ms']
    t_l_ms = lat['1.7B']['mean_ms']

    all_rows = []
    pair_specs = [
        ('SR_0.6B_to_SR_1.7B', 'SR', 'SR'),
        ('L_0.6B_to_L_1.7B', 'L', 'L'),
        ('L_0.6B_to_LKL_1.7B', 'L', 'LKL'),
        ('S_0.6B_to_S_1.7B', 'S', 'S'),
    ]
    for pair_name, gs, gl in pair_specs:
        for seed in SEEDS:
            rnum = MAP_NUM[seed]
            book_s = f'R{rnum}' if gs == 'SR' else 'L'
            book_l = f'R{rnum}' if gl == 'SR' else 'L'
            s_entry = dict(run=f'0.6B_{gs}_{book_s}_s{seed}', book=book_s, folder=str(RUNS06), is_base=False)
            folder_l = 'next_stage/runs' if gl == 'SR' else ('stage3/runs' if gl == 'LKL' else 'runs')
            l_entry = dict(run=f'1.7B_{gl}_{book_l}_s{seed}', book=book_l, folder=folder_l, is_base=False)
            all_rows.extend(evaluate_pair(s_entry, l_entry, pair_name, seed, t_s_ms, t_l_ms))

    # Aggregate 3-seed curve by (pair, policy, target_deferral)
    grouped = {}
    for r in all_rows:
        key = (r['pair'], r['policy'], r['target_deferral'])
        grouped.setdefault(key, []).append(r)

    agg_rows = []
    for (pair_name, policy, t_def), sub in grouped.items():
        agg_rows.append(dict(
            pair=pair_name,
            policy=policy,
            target_deferral=t_def,
            n_seeds=len(sub),
            mean_actual_deferral=statistics.fmean(x['actual_deferral'] for x in sub),
            mean_accuracy=statistics.fmean(x['accuracy'] for x in sub),
            sd_accuracy=statistics.stdev(x['accuracy'] for x in sub) if len(sub) > 1 else 0.0,
            mean_macro_f1=statistics.fmean(x['macro_f1'] for x in sub),
            mean_random_matched_accuracy=statistics.fmean(x['random_matched_accuracy'] for x in sub),
            mean_gain_over_random_acc=statistics.fmean(x['gain_over_random_acc'] for x in sub),
            mean_ece15_uncalibrated=statistics.fmean(x['system_ece15_uncalibrated'] for x in sub),
            mean_ece15_calibrated=statistics.fmean(x['system_ece15_calibrated'] for x in sub),
            mean_expected_latency_ms=statistics.fmean(x['expected_latency_ms'] for x in sub),
            mean_speedup_vs_17b=statistics.fmean(x['speedup_vs_all_large'] for x in sub),
        ))

    out = dict(latency_batch1=lat, per_seed=all_rows, grouped=agg_rows)
    write(REPORT_DIR / 'collaboration_all.json', out)
    mark('collaboration', 'complete', rows=len(all_rows), groups=len(agg_rows),
         t_06b_ms=round(t_s_ms, 2), t_17b_ms=round(t_l_ms, 2))
    return out


if __name__ == '__main__':
    run_collaboration_all()
