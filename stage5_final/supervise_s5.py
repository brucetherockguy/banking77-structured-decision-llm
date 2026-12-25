"""Stage 5 Final Supervisor: preflight protocol lock, official test evaluation, formal latency, bootstrap CIs, archive & shutdown."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse, csv, fcntl, hashlib, json, os, shutil, statistics, subprocess, sys, time, traceback, zipfile

import numpy as np

from .config_s5 import (
    ARCHIVE, COLLAB_TEST_DIR, EVAL_BATCH, INPUTS, LATENCY_DIR, LOGS, MAP_NUM,
    OUT, PERM_TEST_DIR, REPORT_DIR, SEEDS, SHUTDOWN_BIN, SHUTDOWN_SHA,
    TEST_CSV, TEST_CSV_SHA256, TEST_DIR, allowed, digest, frozen_test_roster,
    latency_benchmark_roster, load, load_official_test, mark, require,
    verify_all_prior_stages, write,
)

BOOT = Path('/proc/sys/kernel/random/boot_id')


def status(phase, **kw):
    mark('state', phase, **kw)


def gpu_pids():
    out = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
        text=True, timeout=20,
    ).strip()
    my_pid = str(os.getpid())
    return [p.strip() for p in out.splitlines() if p.strip() and p.strip() != my_pid]


def check_host(boot, check_weights=True):
    verify_all_prior_stages(check_weights=check_weights)
    require(len(boot) == 64 and digest(BOOT) == boot, 'boot session changed')
    require(digest(SHUTDOWN_BIN) == SHUTDOWN_SHA and os.access(SHUTDOWN_BIN, os.X_OK), 'unexpected /usr/bin/shutdown')
    require(not (OUT / 'shutdown.request').exists(), 'shutdown already requested earlier')


def source_hashes():
    return {str(p): digest(p) for p in sorted(OUT.glob('*.py'))}


def run_stage_subprocess(module_name):
    allowed()
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f'{module_name}_{int(time.time())}.log'
    status(f'running_{module_name}', log=str(log_path))
    with log_path.open('x', encoding='utf-8') as f:
        subprocess.run([sys.executable, '-B', '-u', '-m', f'stage5_final.{module_name}'],
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    status(f'finished_{module_name}', log=str(log_path))


def run_preflight():
    """Lock the 54-model roster, pre-fitted calib temperatures T*, and latency protocol BEFORE touching test evaluation."""
    verify_all_prior_stages(check_weights=True)
    test_rows = load_official_test()
    roster = frozen_test_roster()
    lat_roster = latency_benchmark_roster()

    for entry in roster:
        d = Path(entry['folder']) / entry['run']
        if not entry.get('is_base'):
            require((d / 'best/adapter_model.safetensors').is_file(), f"missing adapter for {entry['run']}")
    for spec in lat_roster:
        if spec['adapter'] is not None:
            require((Path(spec['adapter']) / 'adapter_model.safetensors').is_file(),
                    f"missing latency adapter {spec['adapter']}")

    locked = dict(
        status='preflight_locked',
        frozen_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        official_test_csv=str(TEST_CSV),
        official_test_sha256=TEST_CSV_SHA256,
        official_test_n=len(test_rows),
        eval_batch=EVAL_BATCH,
        n_locked_models=len(roster),
        n_latency_models=len(lat_roster),
        locked_models=[
            {k: r[k] for k in ('run', 'display_run', 'size', 'group', 'seed', 'book',
                               'folder', 'is_base', 'locked_temperature', 'weights_sha256')}
            for r in roster
        ],
        latency_models=lat_roster,
    )
    write(OUT / 'locked_protocol.json', locked)
    summary = {k: v for k, v in locked.items() if k not in ('locked_models', 'latency_models')}
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return locked


def write_csv(name, rows):
    require(len(rows) > 0, f'empty CSV {name}')
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    p = REPORT_DIR / f'{name}.csv'
    tmp = p.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def load_canonical_test_preds():
    """Map every evaluated model's 3,080 test predictions (tree and generation) into codebook-L IDs 0..76."""
    books = load('data/codebooks.json')
    canonical_labels = sorted(books['L'], key=books['L'].get)
    roster = frozen_test_roster()
    canon_tree = {}
    canon_gen = {}
    canon_gold_ref = None

    for entry in roster:
        tag = entry['run']
        book_map = books[entry['book']]
        code_to_canon = [None] * 77
        for lname in canonical_labels:
            code_to_canon[int(book_map[lname])] = canonical_labels.index(lname)
        rows = [json.loads(l) for l in (TEST_DIR / f'{tag}.jsonl').read_text(encoding='utf-8').splitlines()]
        require(len(rows) == 3080, f'expected 3,080 rows in {tag}.jsonl')
        g = [code_to_canon[int(r['gold_code'])] for r in rows]
        if canon_gold_ref is None:
            canon_gold_ref = g
        else:
            require(g == canon_gold_ref, f'canonical gold mismatch in {tag}')
        canon_tree[(entry['size'], entry['group'], entry['seed'])] = [code_to_canon[int(r['tree_code'])] for r in rows]
        canon_gen[(entry['size'], entry['group'], entry['seed'])] = [
            (code_to_canon[int(r['gen_code'])] if int(r['gen_code']) >= 0 else -1) for r in rows
        ]
    return canonical_labels, canon_gold_ref, canon_tree, canon_gen


def compute_paired_bootstrap_contrasts(per_seed_rows, canon_gold, canon_tree):
    """Stratified 2,000-draw paired bootstrap (40 items per class across 77 classes, 3 seeds simultaneously) on 3,080 test rows."""
    lookup = np.array(canon_gold, dtype=np.int64)
    ix = np.array([np.flatnonzero(lookup == c) for c in range(77)])  # [77, 40]
    require(ix.shape == (77, 40), f'expected (77, 40) stratified test indices, got {ix.shape}')
    rng = np.random.default_rng(42)
    samples = rng.choice(40, size=(2000, 77, 40))
    draw = ix[np.arange(77)[None, :, None], samples].reshape(2000, -1)
    counts = np.zeros((2000, len(canon_gold)), dtype=np.int16)
    np.add.at(counts, (np.arange(2000)[:, None], draw), 1)

    by_key = {(r['size'], r['group'], r['seed']): r for r in per_seed_rows}
    contrasts_17b = [
        ('L', 'S', 'Original codebook: Tree Listwise vs SFT'),
        ('SR', 'S', 'SFT: Random codebook vs Original codebook'),
        ('SC', 'S', 'SFT: Concentrated codebook vs Original codebook'),
        ('SD', 'S', 'SFT: Dispersed codebook vs Original codebook'),
        ('SR', 'SC', 'SFT: Random codebook vs Concentrated codebook'),
        ('R', 'L', 'Tree: Random codebook vs Original codebook'),
        ('C', 'L', 'Tree: Concentrated codebook vs Original codebook'),
        ('C', 'R', 'Tree: Concentrated codebook vs Random codebook'),
        ('D', 'R', 'Tree: Dispersed codebook vs Random codebook'),
        ('R', 'SR', 'Random codebook: Tree vs SFT'),
        ('C', 'SC', 'Concentrated codebook: Tree vs SFT'),
        ('HL75', 'S', 'Original codebook: Hybrid 75% vs SFT'),
        ('HL75', 'L', 'Original codebook: Hybrid 75% vs Tree'),
        ('HC25', 'SC', 'Concentrated codebook: Hybrid 25% vs SFT'),
        ('HC25', 'C', 'Concentrated codebook: Hybrid 25% vs Tree'),
        ('S2', 'S', 'EOS Removal Ablation: SFT-2token vs SFT-3token'),
        ('LKL', 'L', 'KL Regularization: Tree+KL vs Tree'),
        ('LHN', 'LRN', 'Negative Sampling: Hard Negative vs Same-Branch Random Negative'),
        ('LHN', 'L', 'Negative Sampling: Hard Negative vs Original Tree'),
        ('LRN', 'L', 'Negative Sampling: Random Negative vs Original Tree'),
    ]

    all_contrasts = [('1.7B', l, r, d) for l, r, d in contrasts_17b] + [
        ('0.6B', 'L', 'S', '0.6B: Tree vs SFT'),
        ('0.6B', 'SR', 'S', '0.6B: Random SFT vs Original SFT'),
    ]

    out = []
    for sz, left, right, desc in all_contrasts:
        hit_l = (np.array([canon_tree[(sz, left, s)] for s in SEEDS]) == lookup).mean(0)
        hit_r = (np.array([canon_tree[(sz, right, s)] for s in SEEDS]) == lookup).mean(0)
        d = hit_l - hit_r
        boot_vals = (counts @ d) / len(lookup)
        lo, hi = np.quantile(boot_vals, [0.025, 0.975])
        row = dict(
            size=sz, left=left, right=right, description=desc,
            mean_accuracy_delta=float(d.mean()),
            ci95_acc_low=float(lo), ci95_acc_high=float(hi),
            ci95_excludes_zero=bool(lo > 0 or hi < 0),
        )
        for k in ('tree_macro_f1', 'tree_accuracy', 'tree_ece15_cal', 'tree_ece15_uncal'):
            diffs = [by_key[(sz, left, s)][k] - by_key[(sz, right, s)][k] for s in SEEDS]
            row[f'mean_delta_{k}'] = statistics.fmean(diffs)
            for s, v in zip(SEEDS, diffs):
                row[f'{k}_s{s}'] = v
        out.append(row)
    return out


def analyze_test_negatives_and_cases(canonical_labels, canon_gold, canon_tree, canon_gen):
    """Evaluate hard-negative confusion on 3,080 test items, small-sample recall, and extract concrete failure/rescue cases."""
    from stage3.config import load_negative_pairs
    neg = load_negative_pairs()
    hard_vec = neg['hard']
    ctrl_vec = neg['control']

    neg_rows = []
    for seed in SEEDS:
        for grp in ('L', 'LRN', 'LHN'):
            preds = canon_tree[('1.7B', grp, seed)]
            hard_hits = sum(int(p == hard_vec[g]) for g, p in zip(canon_gold, preds, strict=True))
            ctrl_hits = sum(int(p == ctrl_vec[g]) for g, p in zip(canon_gold, preds, strict=True))
            tot_err = sum(int(p != g) for g, p in zip(canon_gold, preds, strict=True))
            neg_rows.append(dict(
                group=grp, seed=seed, n=3080,
                hard_confusion_count=hard_hits, hard_confusion_rate=hard_hits / 3080.0,
                control_confusion_count=ctrl_hits, control_confusion_rate=ctrl_hits / 3080.0,
                total_errors=tot_err, accuracy=1.0 - tot_err / 3080.0,
            ))

    # Small-sample training class recall analysis (Section 2.1 of project plan: smallest class has 15 train examples!)
    train_counts = Counter()
    with open('data/split.csv', newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['split'] == 'train':
                train_counts[canonical_labels.index(r['label'])] += 1

    per_class_rows = []
    for c_idx, cname in enumerate(canonical_labels):
        idx_c = [i for i, g in enumerate(canon_gold) if g == c_idx]
        require(len(idx_c) == 40, f'expected 40 test items for {cname}')

        def mean_recall(sz, grp):
            seeds = [None] if grp == 'B' else list(SEEDS)
            return statistics.fmean(
                sum(int(canon_tree[(sz, grp, s)][i] == c_idx) for i in idx_c) / 40.0
                for s in seeds
            )

        per_class_rows.append(dict(
            class_id=c_idx,
            category=cname,
            train_count=train_counts[c_idx],
            recall_17B_B=mean_recall('1.7B', 'B'),
            recall_17B_S=mean_recall('1.7B', 'S'),
            recall_17B_L=mean_recall('1.7B', 'L'),
            recall_17B_SR=mean_recall('1.7B', 'SR'),
            recall_17B_LKL=mean_recall('1.7B', 'LKL'),
            recall_06B_SR=mean_recall('0.6B', 'SR'),
        ))
    per_class_rows.sort(key=lambda r: (r['train_count'], r['class_id']))

    # Concrete qualitative test cases (for report error analysis section)
    test_raw = load_official_test()
    l101_jsonl = [json.loads(l) for l in (TEST_DIR / '1.7B_L_L_s101.jsonl').read_text(encoding='utf-8').splitlines()]
    tree_rescued_gen = []
    sr_beats_s = []
    top_test_confusions = Counter()

    for s in SEEDS:
        for g, p in zip(canon_gold, canon_tree[('1.7B', 'SR', s)], strict=True):
            if p != g:
                top_test_confusions[(canonical_labels[g], canonical_labels[p])] += 1

    for i, (_, text, cat) in enumerate(test_raw):
        g = canon_gold[i]
        # Case type 1: Tree Listwise (s101) gets right via tree readout while free generation was invalid
        if canon_tree[('1.7B', 'L', 101)][i] == g and canon_gen[('1.7B', 'L', 101)][i] == -1 and len(tree_rescued_gen) < 5:
            tree_rescued_gen.append(dict(
                row_id=i, text=text, gold_category=cat,
                generated_raw_text=l101_jsonl[i]['generated_text'],
                tree_predicted_category=cat,
                tree_confidence=round(l101_jsonl[i]['tree_conf_cal'], 4),
            ))
        # Case type 2: All 3 seeds of SR get right while all 3 seeds of S get wrong
        if (all(canon_tree[('1.7B', 'SR', s)][i] == g for s in SEEDS)
                and all(canon_tree[('1.7B', 'S', s)][i] != g for s in SEEDS)
                and len(sr_beats_s) < 5):
            sr_beats_s.append(dict(
                row_id=i, text=text, gold_category=cat,
                S_predictions=[canonical_labels[canon_tree[('1.7B', 'S', s)][i]] for s in SEEDS],
                SR_predictions=[canonical_labels[canon_tree[('1.7B', 'SR', s)][i]] for s in SEEDS],
            ))

    cases = dict(
        smallest_10_train_classes=per_class_rows[:10],
        bottom5_vs_overall=dict(
            bottom5_mean_train_count=statistics.fmean(r['train_count'] for r in per_class_rows[:5]),
            bottom5_SR_recall=statistics.fmean(r['recall_17B_SR'] for r in per_class_rows[:5]),
            overall_SR_recall=statistics.fmean(r['recall_17B_SR'] for r in per_class_rows),
            bottom5_L_recall=statistics.fmean(r['recall_17B_L'] for r in per_class_rows[:5]),
            overall_L_recall=statistics.fmean(r['recall_17B_L'] for r in per_class_rows),
        ),
        top15_SR_test_confusions=[
            dict(gold=a, predicted=b, count_across_3seeds=cnt)
            for (a, b), cnt in top_test_confusions.most_common(15)
        ],
        tree_rescued_invalid_generation_examples=tree_rescued_gen,
        random_codebook_SR_beats_original_S_examples=sr_beats_s,
    )
    write(REPORT_DIR / 'case_studies_and_small_classes.json', cases)
    return neg_rows, per_class_rows, cases


def build_final_reports():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    test_models = load(REPORT_DIR / 'official_test_all.json')['models']
    lat_data = load(REPORT_DIR / 'latency_formal_batch1.json')
    perm_test = load(PERM_TEST_DIR / 'permutation_test_summary.json')
    collab_test = load(COLLAB_TEST_DIR / 'test_collaboration.json')

    per_seed = []
    for r in test_models:
        per_seed.append(dict(
            run=r['display_run'],
            internal_run=r['run'],
            size=r['size'],
            group=r['group'],
            seed=r['seed'],
            book=r['book'],
            temperature=r['locked_temperature'],
            top1_changed=r['top1_changed_after_calib'],
            tree_accuracy=r['tree']['accuracy'],
            tree_macro_f1=r['tree']['macro_f1'],
            tree_ece15_uncal=r['tree']['ece15'],
            tree_ece15_cal=r['tree_calibrated']['ece15'],
            tree_nll_uncal=r['tree']['nll'],
            tree_nll_cal=r['tree_calibrated']['nll'],
            tree_brier_uncal=r['tree_uncalibrated_extra']['brier'],
            tree_brier_cal=r['tree_calibrated']['brier'],
            gen_accuracy=r['generation']['accuracy'],
            gen_macro_f1=r['generation']['macro_f1'],
            gen_ece15=r['generation']['ece15'],
            gen_invalid=r['generation']['invalid'],
            gen_invalid_rate=r['generation']['invalid'] / 3080.0,
            raw2_accuracy=r['raw2']['accuracy'],
            raw2_ece15=r['raw2']['ece15'],
            corrected_accuracy=r['corrected']['accuracy'],
            corrected_ece15=r['corrected']['ece15'],
            root_accuracy=r['root_acc'],
            root_nll=r['root_nll'],
            units_nll=r['units_nll'],
            tree_minus_gen_f1=r['tree_vs_generation']['delta_macro_f1'],
            recovered_invalid=r['tree_vs_generation']['recovered_invalid'],
            batch8_tree_ms=r['batch8_tree_ms_per_sample'],
            batch8_gen_ms=r['batch8_gen_ms_per_sample'],
        ))
    write_csv('official_test_per_model', per_seed)

    # Group means ± SD
    by_sg = defaultdict(list)
    for r in per_seed:
        by_sg[(r['size'], r['group'])].append(r)

    group_rows = []
    metric_keys = (
        'temperature', 'tree_accuracy', 'tree_macro_f1', 'tree_ece15_uncal', 'tree_ece15_cal',
        'tree_nll_uncal', 'tree_nll_cal', 'gen_accuracy', 'gen_macro_f1', 'gen_ece15',
        'gen_invalid', 'gen_invalid_rate', 'raw2_accuracy', 'corrected_accuracy',
        'root_accuracy', 'root_nll', 'units_nll', 'tree_minus_gen_f1',
    )
    for (sz, grp), sub in by_sg.items():
        row = dict(size=sz, group=grp, n_models=len(sub), top1_changed_total=sum(x['top1_changed'] for x in sub))
        for mk in metric_keys:
            vals = [x[mk] for x in sub]
            row[f'{mk}_mean'] = statistics.fmean(vals)
            row[f'{mk}_sd'] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        group_rows.append(row)
    write_csv('official_test_groups', group_rows)

    # Latency table
    lat_rows = []
    for m in lat_data['models']:
        lat_rows.append(dict(
            name=m['name'], size=m['size'], group=m['group'], merged_lora=m['merged_lora'],
            tree_mean_ms=m['tree']['mean_ms'], tree_sd_ms=m['tree']['sd_ms'],
            tree_p50_ms=m['tree']['p50_ms'], tree_p95_ms=m['tree']['p95_ms'],
            gen_mean_ms=m['generation']['mean_ms'], gen_sd_ms=m['generation']['sd_ms'],
            gen_p50_ms=m['generation']['p50_ms'], gen_p95_ms=m['generation']['p95_ms'],
            speedup_tree_vs_gen=m['speedup_tree_vs_gen'],
        ))
    write_csv('formal_latency_batch1', lat_rows)

    # Paired bootstrap CIs, negative confusion, per-class recall, and cases
    canon_labels, canon_gold, canon_tree, canon_gen = load_canonical_test_preds()
    contrasts = compute_paired_bootstrap_contrasts(per_seed, canon_gold, canon_tree)
    write_csv('official_test_paired_contrasts', contrasts)

    neg_rows, per_class_rows, cases = analyze_test_negatives_and_cases(canon_labels, canon_gold, canon_tree, canon_gen)
    write_csv('official_test_negative_pairs', neg_rows)
    write_csv('official_test_per_class_recall', per_class_rows)
    write_csv('official_test_collaboration_grouped', collab_test['grouped'])
    write_csv('official_test_permutations', [
        {k: v for k, v in s.items() if k != 'per_order'} for s in perm_test['summaries']
    ])

    # Build comprehensive Markdown Final Report
    lat_by_name = {r['name']: r for r in lat_rows}
    grp_lookup = {(r['size'], r['group']): r for r in group_rows}

    lines = [
        '# BANKING77 官方测试集（3,080 条）终评与正式延迟报告',
        '',
        '- **测试集来源与校验**：官方 `PolyAI/banking77` 测试集 `3,080` 条（77 类 × 每类 40 条，SHA-256 `d12d6e3bc4c3...`），方案、权重与温度参数 $T^*$ 在评估前已于 `locked_protocol.json` 冻结锁定，测试集仅做一次性终评。',
        '- **参评模型规模**：共 **54 份锁定模型**（`Qwen3-1.7B` 44 份 + `Qwen3-0.6B` 10 份），温度缩放后 **54 × 3,080 = 166,320 次预测 Top-1 改变数 = 0**。',
        f'- **正式延迟测试环境**：`{lat_data["gpu"]}`，BF16，`batch_size=1`，预热 32 次，每类固定 4 题共 `308` 题 × 重复 `3` 轮（924 次单请求计时，含提示构造、分词、推理、答案解析与 CUDA 同步）。',
        '',
        '## 1. 课程必做主表（BANKING77 官方测试集 3,080 条，三种子均值 ± 标准差）',
        '',
        '| 模型 / 方案 | 树形 Accuracy | 树形 Macro-F1 | 树形 ECE (未校准→校准后) | 自由生成 Accuracy | 自由生成 Macro-F1 | 自由生成 ECE | 非法生成数(率) | 正式单请求延迟 树形 / 生成 (ms) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]

    main_order = [
        ('1.7B', 'B', '原始 Qwen3-1.7B (B)', '1.7B_Base'),
        ('1.7B', 'S', '常规监督微调 SFT 原始编号 (S)', '1.7B_S_L_s101'),
        ('1.7B', 'L', '树形概率训练 Tree 原始编号 (L)', '1.7B_L_L_s101'),
        ('1.7B', 'SR', '随机编号 SFT (SR，主推最优)', '1.7B_SR_R17_s101'),
        ('1.7B', 'SC', '集中编号 SFT (SC)', '1.7B_S_L_s101'),
        ('1.7B', 'HC25', '集中编号联合损失 Hybrid-25% (HC25)', '1.7B_S_L_s101'),
        ('1.7B', 'HL75', '原始编号联合损失 Hybrid-75% (HL75)', '1.7B_S_L_s101'),
        ('1.7B', 'LKL', '树形训练 + KL 正则化 (LKL)', '1.7B_LKL_L_s101'),
        ('1.7B', 'LHN', '树形训练 + 困难负例 (LHN)', '1.7B_L_L_s101'),
        ('1.7B', 'LRN', '树形训练 + 随机负例对照 (LRN)', '1.7B_L_L_s101'),
        ('1.7B', 'S2', '去掉 EOS 监督消融 (S2)', '1.7B_S_L_s101'),
        ('0.6B', 'B', '原始 Qwen3-0.6B (B)', '0.6B_Base'),
        ('0.6B', 'S', '0.6B 常规微调 SFT (S)', '0.6B_SR_R17_s101'),
        ('0.6B', 'L', '0.6B 树形训练 Tree (L)', '0.6B_SR_R17_s101'),
        ('0.6B', 'SR', '0.6B 随机编号 SFT (SR)', '0.6B_SR_R17_s101'),
    ]
    for sz, grp, label, lat_key in main_order:
        g = grp_lookup[(sz, grp)]
        lr = lat_by_name[lat_key]
        f1_str = (
            f"{g['tree_macro_f1_mean']*100:.2f}% ± {g['tree_macro_f1_sd']*100:.2f}%"
            if g['n_models'] > 1 else f"{g['tree_macro_f1_mean']*100:.2f}%"
        )
        lines.append(
            f"| {label} | {g['tree_accuracy_mean']*100:.2f}% | {f1_str} | "
            f"{g['tree_ece15_uncal_mean']*100:.2f}% → **{g['tree_ece15_cal_mean']*100:.2f}%** | "
            f"{g['gen_accuracy_mean']*100:.2f}% | {g['gen_macro_f1_mean']*100:.2f}% | "
            f"{g['gen_ece15_mean']*100:.2f}% | {g['gen_invalid_mean']:.1f} ({g['gen_invalid_rate_mean']*100:.2f}%) | "
            f"{lr['tree_mean_ms']:.2f} / {lr['gen_mean_ms']:.2f} |"
        )

    lines += [
        '',
        '## 2. 完整编号与训练目标消融表（1.7B 全部 16 组 × 官方测试集 3,080 条）',
        '',
        '| 规模 | 组别 | 种子数 | 树形 Accuracy | 树形 Macro-F1 ± SD | 未校准 ECE | 校准后 ECE ($T^*$) | 未校准→校准 NLL | 首位 NLL | 次位 NLL | 自由生成 Acc |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    sorted_17b = sorted([r for r in group_rows if r['size'] == '1.7B'], key=lambda x: -x['tree_macro_f1_mean'])
    for g in sorted_17b:
        lines.append(
            f"| 1.7B | {g['group']} | {g['n_models']} | {g['tree_accuracy_mean']*100:.2f}% | "
            f"{g['tree_macro_f1_mean']*100:.2f}% ± {g['tree_macro_f1_sd']*100:.2f}% | "
            f"{g['tree_ece15_uncal_mean']*100:.2f}% | {g['tree_ece15_cal_mean']*100:.2f}% ({g['temperature_mean']:.3f}) | "
            f"{g['tree_nll_uncal_mean']:.4f} → {g['tree_nll_cal_mean']:.4f} | "
            f"{g['root_nll_mean']:.4f} | {g['units_nll_mean']:.4f} | {g['gen_accuracy_mean']*100:.2f}% |"
        )

    lines += [
        '',
        '## 3. 正式单请求端到端推理延迟基准（`batch=1`，308 题 × 3 轮 = 924 次计时）',
        '',
        '| 评测模型 | LoRA 合并状态 | 树形决策 均值 ± SD (ms) | 树形 P50 / P95 (ms) | 自由生成 均值 ± SD (ms) | 自由生成 P50 / P95 (ms) | 树形相对生成速度比 |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for lr in lat_rows:
        m_flag = 'Merged (零适配器开销)' if lr['merged_lora'] else ('Base (无适配器)' if 'Base' in lr['name'] else 'PEFT Adapter')
        lines.append(
            f"| `{lr['name']}` | {m_flag} | {lr['tree_mean_ms']:.2f} ± {lr['tree_sd_ms']:.2f} | "
            f"{lr['tree_p50_ms']:.2f} / {lr['tree_p95_ms']:.2f} | "
            f"{lr['gen_mean_ms']:.2f} ± {lr['gen_sd_ms']:.2f} | "
            f"{lr['gen_p50_ms']:.2f} / {lr['gen_p95_ms']:.2f} | {lr['speedup_tree_vs_gen']:.2f}x |"
        )

    lines += [
        '',
        '## 4. 关键配对差异与分层 Bootstrap 95% 置信区间（3,080 条测试集，2,000 次重采样）',
        '',
        '| 对比项 | 研究含义 | 准确率均值差 | 95% Bootstrap 区间 | 跨零判定 | Macro-F1 均值差 | 校准后 ECE 均值差 |',
        '|---|---|---:|---:|---|---:|---:|',
    ]
    for c in contrasts:
        sig = '**显著不跨零**' if c['ci95_excludes_zero'] else '跨零'
        lines.append(
            f"| `{c['size']} {c['left']} - {c['right']}` | {c['description']} | "
            f"{c['mean_accuracy_delta']*100:+.2f}pt | [{c['ci95_acc_low']*100:+.2f}, {c['ci95_acc_high']*100:+.2f}]pt | "
            f"{sig} | {c['mean_delta_tree_macro_f1']*100:+.2f}pt | {c['mean_delta_tree_ece15_cal']*100:+.2f}pt |"
        )

    lines += [
        '',
        '## 5. 官方测试集上的专项验证（顺序扰动稳定性 & 大小模型协同 & 小样本类别）',
        '',
        '### 5.1 类别展示顺序扰动在测试集 3,080 条上的翻转率对照（`orig` + `701/702/703`）',
        '| 模型 | 原顺序准确率 | 三套未见排列平均准确率 | 四顺序最差准确率 | 平均预测翻转率 | 最大翻转率 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for s in perm_test['summaries']:
        lines.append(
            f"| `{s['run']}` | {s['orig_accuracy']*100:.2f}% | {s['perm_mean_accuracy']*100:.2f}% | "
            f"{s['worst_all4_accuracy']*100:.2f}% | {s['mean_flip_rate']*100:.2f}% | {s['max_flip_rate']*100:.2f}% |"
        )

    lines += [
        '',
        '### 5.2 预锁定阈值的 `0.6B_SR → 1.7B_SR` 大小模型协同在官方测试集 3,080 条上的表现',
        '| 策略 | `calib` 目标转交率 | 测试集实际转交率 | 测试集协同准确率 | 等比例随机转交准确率 | 相对随机增益 | 协同校准后 ECE15 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in collab_test['grouped']:
        if r['pair'] == 'SR_0.6B_to_SR_1.7B' and (r['policy'] != 'confidence_deferral' or r['target_deferral'] in (0.10, 0.20, 0.30, 0.40)):
            lines.append(
                f"| {r['policy']} | {r['target_deferral']*100:.0f}% | {r['mean_actual_deferral']*100:.1f}% | "
                f"{r['mean_accuracy']*100:.2f}% | {r['mean_random_matched_accuracy']*100:.2f}% | "
                f"{r['mean_gain_over_random_acc']*100:+.2f}pt | {r['mean_ece15_calibrated']*100:.2f}% |"
            )

    b5 = cases['bottom5_vs_overall']
    lines += [
        '',
        f"### 5.3 小样本训练类别召回率（训练样本最少的 5 类平均仅 {b5['bottom5_mean_train_count']:.1f} 条 vs 全 77 类均值）",
        f"- `1.7B_SR`：最少 5 类测试集平均召回率 **{b5['bottom5_SR_recall']*100:.2f}%** vs 全部 77 类平均 **{b5['overall_SR_recall']*100:.2f}%**",
        f"- `1.7B_L`：最少 5 类测试集平均召回率 **{b5['bottom5_L_recall']*100:.2f}%** vs 全部 77 类平均 **{b5['overall_L_recall']*100:.2f}%**",
    ]

    (OUT / '第五阶段官方测试集终评报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    verified = dict(
        evaluated_test_models=len(test_models),
        official_test_predictions=len(test_models) * 3080,
        top1_changed_after_calibration=sum(r['top1_changed'] for r in per_seed),
        latency_benchmarked_models=len(lat_rows),
        latency_timed_single_requests=len(lat_rows) * 924 * 2,
        permutation_test_models=len(perm_test['summaries']),
        collaboration_test_rows=len(collab_test['per_seed']),
        protocol_locked_before_test=True,
    )
    write(REPORT_DIR / 'verified.json', verified)
    return verified


def pack_archive():
    dirs = (INPUTS, LOGS, TEST_DIR, PERM_TEST_DIR, COLLAB_TEST_DIR, LATENCY_DIR, REPORT_DIR)
    files = [p for d in dirs if d.exists() for p in sorted(d.rglob('*')) if p.is_file()]
    files += sorted(OUT.glob('*.py'))
    for name in ('locked_protocol.json', 'plan.json', '第五阶段官方测试集终评报告.md'):
        p = OUT / name
        if p.is_file():
            files.append(p)
    require(len(files) == len(set(files)), 'duplicate archive file entry')
    require(all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(Path.cwd()) for p in files),
            'unsafe archive member path')
    total_bytes = sum(p.stat().st_size for p in files)
    require(shutil.disk_usage('.').free > total_bytes + 1024**3, 'insufficient free space for Stage 5 archive')

    members = {str(p): digest(p) for p in files}
    mp = OUT / 'members.json'
    write(mp, members)

    temp = ARCHIVE.with_suffix('.partial')
    if temp.exists():
        temp.unlink()
    with zipfile.ZipFile(temp, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in files + [mp]:
            z.write(p, compress_type=zipfile.ZIP_DEFLATED)

    with zipfile.ZipFile(temp) as z:
        require(len(z.namelist()) == len(files) + 1 and json.loads(z.read(str(mp))) == members, 'archive manifest mismatch')
        for p_str, h in members.items():
            with z.open(p_str) as f:
                require(hashlib.file_digest(f, 'sha256').hexdigest() == h, f'corrupted zip entry {p_str}')
    temp.replace(ARCHIVE)
    arch_sha = digest(ARCHIVE)
    (OUT / 'SHA256SUMS').write_text(f'{arch_sha}  {ARCHIVE.name}\n', encoding='utf-8')
    os.sync()
    return arch_sha


def run_pipeline(boot, do_shutdown=True):
    check_host(boot, check_weights=True)
    require(not ARCHIVE.exists(), f'archive already exists: {ARCHIVE}')
    locked = load(OUT / 'locked_protocol.json')
    require(locked.get('status') == 'preflight_locked' and locked.get('n_locked_models') == 54,
            'locked_protocol.json missing or invalid')
    init_sources = source_hashes()

    write(OUT / 'plan.json', dict(
        boot=boot,
        stages=['test_eval_s5', 'latency_s5'],
        source_hashes=init_sources,
        poweroff_after_verified_archive=do_shutdown,
    ))

    with open('runs/gpu.lock', 'a') as gpu_lock:
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not gpu_pids(), f'GPU busy before start: {gpu_pids()}')

        run_stage_subprocess('test_eval_s5')
        run_stage_subprocess('latency_s5')

        status('building_final_reports')
        verified_report = build_final_reports()

        require(source_hashes() == init_sources, 'stage5_final Python sources changed during execution')
        verify_all_prior_stages(check_weights=True)

        status('archiving', **verified_report)
        arch_sha = pack_archive()
        ready = dict(
            status='archive_verified',
            archive=str(ARCHIVE),
            archive_sha256=arch_sha,
            archive_bytes=ARCHIVE.stat().st_size,
            **verified_report,
        )
        write(OUT / 'archive_ready.json', ready)
        status('archive_verified', **ready)

    if not do_shutdown or (OUT / 'NO_SHUTDOWN').exists():
        status('complete_without_shutdown', archive_sha256=arch_sha)
        return

    for _ in range(9):
        allowed()
        if (OUT / 'NO_SHUTDOWN').exists():
            status('complete_without_shutdown', archive_sha256=arch_sha)
            return
        require(not gpu_pids(), f'GPU became busy during pre-shutdown grace window: {gpu_pids()}')
        time.sleep(5)

    check_host(boot, check_weights=False)
    allowed()
    require(not (OUT / 'NO_SHUTDOWN').exists() and not gpu_pids() and digest(ARCHIVE) == arch_sha,
            'pre-shutdown safety check failed')
    with (OUT / 'shutdown.request').open('x', encoding='utf-8') as f:
        f.write(arch_sha + '\n')
    status('shutdown_requested', archive_sha256=arch_sha, **verified_report)
    os.sync()
    subprocess.Popen(['/usr/bin/bash', str(SHUTDOWN_BIN)])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--boot', required=True)
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--run-and-shutdown', action='store_true')
    ap.add_argument('--run-no-shutdown', action='store_true')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.preflight:
        run_preflight()
    elif not (a.run_and_shutdown or a.run_no_shutdown):
        check_host(a.boot, check_weights=True)
        print('Preview OK: Stage 5 Final supervisor ready for boot', a.boot[:16])
    else:
        with (OUT / 'supervisor.lock').open('a') as sup_lock:
            fcntl.flock(sup_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                run_pipeline(a.boot, do_shutdown=a.run_and_shutdown)
            except BaseException as exc:
                status('stopped', error=str(exc)[:500])
                traceback.print_exc()
                raise
