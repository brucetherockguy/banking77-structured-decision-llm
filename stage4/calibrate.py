"""Temperature scaling on the held-out 770-row calib split and out-of-sample verification on the 770-row dev split."""
from pathlib import Path
import gc, json, math, os, time
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import numpy as np
import torch
from transformers import AutoTokenizer

from adapters import restore
from decision import Codec, batch, dataset, predict
from run import load_base, tick
from .config_s4 import (
    CALIB_DIR, MODEL_06B, MODEL_17B, REPORT_DIR, allowed, calibration_roster, digest, load, mark, require, write,
)


def log_softmax_np(z):
    m = z.max(axis=-1, keepdims=True)
    shifted = z - m
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def calibration_metrics_np(log_probs, y, temperature=1.0):
    """Compute NLL, 15-bin equal-width ECE, Brier, Accuracy, and 15-bin reliability curve in float64."""
    require(temperature > 0 and math.isfinite(temperature), f'invalid temperature {temperature}')
    scaled = log_softmax_np(log_probs / temperature)
    probs = np.exp(scaled)
    n = len(y)
    idx = np.arange(n)
    nll = float(-scaled[idx, y].mean())
    preds = probs.argmax(axis=-1)
    confs = probs.max(axis=-1)
    hits = (preds == y).astype(np.float64)
    acc = float(hits.mean())

    onehot = np.zeros_like(probs)
    onehot[idx, y] = 1.0
    brier = float(((probs - onehot) ** 2).sum(axis=-1).mean())

    bins = np.minimum(14, (confs * 15.0).astype(np.int64))
    bin_rows = []
    ece = 0.0
    mce = 0.0
    for b in range(15):
        mask = bins == b
        cnt = int(mask.sum())
        if cnt > 0:
            b_acc = float(hits[mask].mean())
            b_conf = float(confs[mask].mean())
            gap = abs(b_acc - b_conf)
            ece += (cnt / n) * gap
            mce = max(mce, gap)
        else:
            b_acc, b_conf, gap = None, None, 0.0
        bin_rows.append(dict(bin=b, low=round(b / 15, 4), high=round((b + 1) / 15, 4),
                             count=cnt, accuracy=b_acc, confidence=b_conf, gap=gap))
    return dict(
        temperature=float(temperature),
        n=n,
        accuracy=acc,
        nll=nll,
        ece15=float(ece),
        mce15=float(mce),
        brier=brier,
        mean_confidence=float(confs.mean()),
        overconfidence=float(confs.mean() - acc),
        preds=preds,
        confs=confs,
        probs=probs,
        bins=bin_rows,
    )


def fit_temperature(calib_logp, calib_y, beta_min=0.05, beta_max=20.0):
    """
    Minimize NLL(beta) = -mean log softmax(beta * z)_y for beta = 1 / T in [0.05, 20.0] (T in [0.05, 20.0]).
    NLL(beta) is strictly convex in beta > 0 unless all predictions are degenerate.
    Uses fine log-grid search followed by 80-step golden-section search in float64 (precision < 1e-11).
    """
    z = np.asarray(calib_logp, dtype=np.float64)
    y = np.asarray(calib_y, dtype=np.int64)
    idx = np.arange(len(y))

    def obj(beta):
        lp = log_softmax_np(z * beta)
        return float(-lp[idx, y].mean())

    grid = np.geomspace(beta_min, beta_max, 401)
    vals = [obj(b) for b in grid]
    best_i = int(np.argmin(vals))
    lo = grid[max(0, best_i - 1)]
    hi = grid[min(len(grid) - 1, best_i + 1)]

    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc, fd = obj(c), obj(d)
    for _ in range(80):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = obj(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = obj(d)
    beta_star = 0.5 * (lo + hi)
    t_star = 1.0 / beta_star
    require(0.05 <= t_star <= 20.0 and math.isfinite(t_star), f'fitted T out of bounds: {t_star}')
    return float(t_star), obj(beta_star)


def load_saved_dev_logp(entry):
    d = Path(entry['folder']) / entry['run']
    if entry.get('is_base'):
        jsonl_path = Path(entry['dev_jsonl'])
    else:
        ep = load(d / 'selection.json')['epoch']
        jsonl_path = d / f'dev{ep}.jsonl'
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding='utf-8').splitlines()]
    require(len(rows) == 770, f'expected 770 dev rows in {jsonl_path}')
    logp = np.array([r['tree'] for r in rows], dtype=np.float64)
    y = np.array([int(r['gold_code']) for r in rows], dtype=np.int64)
    row_ids = [int(r['row_id']) for r in rows]
    return row_ids, logp, y


@torch.inference_mode()
def infer_calib_logp(entry, tok_cache, calib_split):
    """Run forward tree distribution on the 770-row calib split (or load verified cached jsonl)."""
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    tag = entry['run']
    out_jsonl = CALIB_DIR / f'{tag}_calib.jsonl'
    d = Path(entry['folder']) / tag
    w_sha = None if entry.get('is_base') else digest(d / 'best/adapter_model.safetensors')

    if out_jsonl.is_file() and (CALIB_DIR / f'{tag}.json').is_file():
        meta = load(CALIB_DIR / f'{tag}.json')
        if meta.get('calib_jsonl_sha256') == digest(out_jsonl) and meta.get('weights_sha256') == w_sha:
            rows = [json.loads(l) for l in out_jsonl.read_text(encoding='utf-8').splitlines()]
            return (
                [int(r['row_id']) for r in rows],
                np.array([r['tree'] for r in rows], dtype=np.float64),
                np.array([int(r['gold_code']) for r in rows], dtype=np.int64),
                w_sha,
            )

    model_path = entry['model']
    if model_path not in tok_cache:
        t = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        t.padding_side = 'left'
        tok_cache[model_path] = t
    tok = tok_cache[model_path]
    codec = Codec(tok, entry['book'])
    encoded = codec.encode(calib_split)
    require(len(encoded) == 770, 'expected 770 calib items')

    base = load_base(model_path)
    model = base if entry.get('is_base') else restore(base, d / 'best')
    model.eval()
    digits = torch.tensor(codec.digits, device='cuda')

    chunks = [batch(encoded[i:i + 4], tok.pad_token_id, 'cuda') for i in range(0, 770, 4)]
    ys, outs = [], []
    for x, m, y in chunks:
        p = predict(model, x, m, digits)
        outs.append(p['tree'].cpu())
        ys.append(y.cpu())
    tree_logp = torch.cat(outs, 0)
    y_all = torch.cat(ys, 0)
    require(torch.isfinite(tree_logp).all().item(), f'non-finite calib logp for {tag}')

    tmp = out_jsonl.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for i, (row_id, _, target) in enumerate(encoded):
            rec = dict(row_id=row_id, gold_code=int(target), tree=tree_logp[i].tolist())
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    tmp.replace(out_jsonl)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return (
        [r[0] for r in encoded],
        tree_logp.numpy().astype(np.float64),
        y_all.numpy().astype(np.int64),
        w_sha,
    )


def run_calibration_all():
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ds = dataset()
    calib_split = ds['calib']
    require(len(calib_split) == 770, 'calib split must have 770 examples')
    tok_cache = {}

    roster = calibration_roster()
    summaries = []

    for idx, entry in enumerate(roster, 1):
        allowed()
        tag = entry['run']
        c_ids, c_logp, c_y, w_sha = infer_calib_logp(entry, tok_cache, calib_split)
        d_ids, d_logp, d_y = load_saved_dev_logp(entry)

        t_star, fitted_nll = fit_temperature(c_logp, c_y)

        c_pre = calibration_metrics_np(c_logp, c_y, temperature=1.0)
        c_post = calibration_metrics_np(c_logp, c_y, temperature=t_star)
        d_pre = calibration_metrics_np(d_logp, d_y, temperature=1.0)
        d_post = calibration_metrics_np(d_logp, d_y, temperature=t_star)

        # Verify strict Top-1 invariance under positive temperature scaling
        c_changed = int((c_pre['preds'] != c_post['preds']).sum())
        d_changed = int((d_pre['preds'] != d_post['preds']).sum())
        require(c_changed == 0 and d_changed == 0, f'Top-1 prediction changed after T-scaling on {tag}')
        require(c_post['nll'] <= c_pre['nll'] + 1e-9, f'calib NLL worsened on fit split for {tag}')

        rec = dict(
            run=tag,
            size=entry['size'],
            group=entry['group'],
            seed=entry['seed'],
            book=entry['book'],
            weights_sha256=w_sha,
            calib_jsonl_sha256=digest(CALIB_DIR / f'{tag}_calib.jsonl'),
            temperature=t_star,
            calib_top1_changed=c_changed,
            dev_top1_changed=d_changed,
            calib_accuracy=c_pre['accuracy'],
            calib_ece15_before=c_pre['ece15'],
            calib_ece15_after=c_post['ece15'],
            calib_delta_ece15=c_post['ece15'] - c_pre['ece15'],
            calib_nll_before=c_pre['nll'],
            calib_nll_after=c_post['nll'],
            calib_delta_nll=c_post['nll'] - c_pre['nll'],
            dev_accuracy=d_pre['accuracy'],
            dev_ece15_before=d_pre['ece15'],
            dev_ece15_after=d_post['ece15'],
            dev_delta_ece15=d_post['ece15'] - d_pre['ece15'],
            dev_nll_before=d_pre['nll'],
            dev_nll_after=d_post['nll'],
            dev_delta_nll=d_post['nll'] - d_pre['nll'],
            dev_brier_before=d_pre['brier'],
            dev_brier_after=d_post['brier'],
            dev_overconf_before=d_pre['overconfidence'],
            dev_overconf_after=d_post['overconfidence'],
            dev_bins_before=d_pre['bins'],
            dev_bins_after=d_post['bins'],
            calib_bins_before=c_pre['bins'],
            calib_bins_after=c_post['bins'],
        )
        write(CALIB_DIR / f'{tag}.json', rec)
        summaries.append(rec)
        if idx % 10 == 0 or idx == len(roster):
            mark('calibration', 'progress', done=idx, total=len(roster), last_run=tag, T=round(t_star, 4),
                 dev_ece_before=round(d_pre['ece15'], 4), dev_ece_after=round(d_post['ece15'], 4))

    write(REPORT_DIR / 'calibration_all.json', dict(n_models=len(summaries), models=summaries))
    mark('calibration', 'complete', n_models=len(summaries))
    return summaries


if __name__ == '__main__':
    run_calibration_all()
