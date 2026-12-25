"""Course-mandated formal batch=1 end-to-end latency benchmark: warmup 32, 4 per class = 308 test items x 3 repeats."""
from pathlib import Path
import gc, json, os, statistics, time
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import torch
from transformers import AutoTokenizer

from adapters import restore
from decision import Codec, generate, predict
from run import load_base, tick

from .config_s5 import (
    LATENCY_DIR, REPORT_DIR, allowed, latency_benchmark_roster, load, load_official_test, mark, require, write,
)


def select_stratified_308(test_rows):
    """Deterministically select the first 4 test items of each of the 77 categories (77 x 4 = 308 items)."""
    by_cat = {}
    for row in test_rows:
        by_cat.setdefault(row[2], []).append(row)
    require(len(by_cat) == 77 and all(len(v) == 40 for v in by_cat.values()), 'bad 77x40 test structure')
    subset = [r for cat in sorted(by_cat) for r in by_cat[cat][:4]]
    require(len(subset) == 308, 'expected 308 stratified test queries')
    return subset


def summarize_ms(samples_ms):
    s = sorted(samples_ms)
    n = len(s)
    return dict(
        n_calls=n,
        mean_ms=statistics.fmean(s),
        sd_ms=statistics.stdev(s) if n > 1 else 0.0,
        p50_ms=s[n // 2],
        p90_ms=s[int(n * 0.90)],
        p95_ms=s[int(n * 0.95)],
        p99_ms=s[int(n * 0.99)],
        min_ms=s[0],
        max_ms=s[-1],
        queries_per_sec=1000.0 / statistics.fmean(s),
    )


@torch.inference_mode()
def benchmark_one_model(spec, subset):
    LATENCY_DIR.mkdir(parents=True, exist_ok=True)
    name = spec['name']
    out_path = LATENCY_DIR / f'{name}.json'
    if out_path.is_file():
        return load(out_path)

    tok = AutoTokenizer.from_pretrained(spec['model'], local_files_only=True)
    tok.padding_side = 'left'
    codec = Codec(tok, spec['book'])
    digits = torch.tensor(codec.digits, device='cuda')

    base = load_base(spec['model'])
    if spec['adapter'] is not None:
        model = restore(base, Path(spec['adapter']))
        if spec.get('merge_lora'):
            model = model.merge_and_unload()
    else:
        model = base
    model.eval()

    def single_tree_call(text):
        prompt_str = codec.template.replace('{text}', text)
        ids = tok.encode(prompt_str, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device='cuda')
        m = torch.ones_like(x)
        logp = predict(model, x, m, digits)['tree'][0]
        code = int(logp.argmax().item())
        return codec.labels[codec.code_to_label[code]]

    def single_gen_call(text):
        prompt_str = codec.template.replace('{text}', text)
        ids = tok.encode(prompt_str, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device='cuda')
        m = torch.ones_like(x)
        code, raw_txt, conf = generate(model, x, m, tok)[0]
        return codec.labels[codec.code_to_label[code]] if code >= 0 else None

    # 1. Structured Tree Decision: 32 warmup + 308 x 3 repeats = 924 timed calls
    for _, text, _ in subset[:32]:
        _ = single_tree_call(text)
    torch.cuda.synchronize()

    tree_times_ms = []
    tree_rep_means = []
    for rep in range(3):
        rep_ms = []
        for _, text, _ in subset:
            t0 = tick()
            _ = single_tree_call(text)
            dt = (tick() - t0) * 1000.0
            rep_ms.append(dt)
        tree_rep_means.append(statistics.fmean(rep_ms))
        tree_times_ms.extend(rep_ms)

    # 2. Free Text Generation: 32 warmup + 308 x 3 repeats = 924 timed calls
    for _, text, _ in subset[:32]:
        _ = single_gen_call(text)
    torch.cuda.synchronize()

    gen_times_ms = []
    gen_rep_means = []
    for rep in range(3):
        rep_ms = []
        for _, text, _ in subset:
            t0 = tick()
            _ = single_gen_call(text)
            dt = (tick() - t0) * 1000.0
            rep_ms.append(dt)
        gen_rep_means.append(statistics.fmean(rep_ms))
        gen_times_ms.extend(rep_ms)

    res = dict(
        name=name,
        size=spec['size'],
        group=spec['group'],
        book=spec['book'],
        adapter=spec['adapter'],
        merged_lora=bool(spec.get('merge_lora', False)),
        protocol=dict(batch_size=1, warmup=32, n_queries=308, per_class=4, repeats=3, total_timed_calls=924,
                      includes=['prompt_format', 'tokenize', 'h2d_tensor', 'gpu_forward', 'answer_parse', 'cuda_sync']),
        tree=dict(**summarize_ms(tree_times_ms), repeat_means_ms=tree_rep_means),
        generation=dict(**summarize_ms(gen_times_ms), repeat_means_ms=gen_rep_means),
        speedup_tree_vs_gen=statistics.fmean(gen_times_ms) / statistics.fmean(tree_times_ms),
    )
    write(out_path, res)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run_latency_all():
    LATENCY_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    test_rows = load_official_test()
    subset = select_stratified_308(test_rows)
    write(LATENCY_DIR / 'subset_308_ids.json', dict(n=len(subset), row_ids=[r[0] for r in subset]))

    roster = latency_benchmark_roster()
    results = []
    for idx, spec in enumerate(roster, 1):
        allowed()
        r = benchmark_one_model(spec, subset)
        results.append(r)
        mark('latency_progress', 'measured', index=idx, total=len(roster), name=spec['name'],
             tree_mean_ms=round(r['tree']['mean_ms'], 2), tree_p95_ms=round(r['tree']['p95_ms'], 2),
             gen_mean_ms=round(r['generation']['mean_ms'], 2), gen_p95_ms=round(r['generation']['p95_ms'], 2))

    write(REPORT_DIR / 'latency_formal_batch1.json', dict(gpu=torch.cuda.get_device_name(), models=results))
    mark('latency_progress', 'complete', models=len(results))
    return results


if __name__ == '__main__':
    run_latency_all()
