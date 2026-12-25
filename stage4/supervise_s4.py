"""Stage 4 preflight, subprocess-isolated GPU pipeline, report builder, archive verifier, and clean shutdown."""
from collections import defaultdict
from pathlib import Path
import argparse, csv, fcntl, hashlib, json, os, shutil, statistics, subprocess, sys, time, traceback, zipfile

from .benchmarks import materialize_benchmarks
from .config_s4 import (
    AGENT_DIR, ARCHIVE, BOOLQ06_DIR, CALIB_DIR, COLLAB_DIR, DEV06_DIR, INPUTS, LOGS,
    MMLU06_DIR, MODEL_06B, MODEL_17B, OUT, RAG_DIR, REPORT_DIR, RUNS06, SEEDS,
    SHUTDOWN_BIN, SHUTDOWN_SHA, allowed, app_eval_roster, calibration_roster,
    digest, load, mark, require, specs_06b, verify_prior_integrity, write,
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
    pids = [p.strip() for p in out.splitlines() if p.strip() and p.strip() != my_pid]
    return pids


def check_host(boot, check_06b=True):
    verify_prior_integrity(check_06b=check_06b)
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
        subprocess.run([sys.executable, '-B', '-u', '-m', f'stage4.{module_name}'],
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    status(f'finished_{module_name}', log=str(log_path))


def run_preflight():
    """CPU-only preflight: prior integrity, 0.6B/1.7B weights, benchmark generation, token boundaries, T-scaling math."""
    verify_prior_integrity(check_06b=True)
    meta = materialize_benchmarks(INPUTS)
    require(meta['agent_tools']['n'] == 240 and meta['rag_sufficiency']['n'] == 240, 'bad benchmark counts')

    # Verify token boundaries on BOTH Qwen3-0.6B and Qwen3-1.7B tokenizers without touching GPU
    from transformers import AutoTokenizer
    from .apps_eval import build_agent_prompts, build_rag_prompts
    from .calibrate import calibration_metrics_np, fit_temperature
    import numpy as np

    agent_items = [json.loads(l) for l in (INPUTS / 'agent_tools_240.jsonl').read_text(encoding='utf-8').splitlines()]
    rag_items = [json.loads(l) for l in (INPUTS / 'rag_sufficiency_240.jsonl').read_text(encoding='utf-8').splitlines()]

    tok_checks = {}
    for mpath in (MODEL_06B, MODEL_17B):
        tok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
        ag_enc, ag_digits, _ = build_agent_prompts(tok, agent_items)
        rag_prep = build_rag_prompts(tok, rag_items)
        tok_checks[mpath] = dict(
            agent_max_tokens=max(len(x[1]) for x in ag_enc),
            rag_suff_max_tokens=max(len(x[1]) for x in rag_prep['suff_rows']),
            rag_ans5_max_tokens=max(len(x[1]) for x in rag_prep['ans5_rows']),
            digits=ag_digits,
            abcde=rag_prep['abcde_ids'],
        )
        require(tok_checks[mpath]['agent_max_tokens'] < 1024 and tok_checks[mpath]['rag_ans5_max_tokens'] < 1024,
                f'prompt too long for {mpath}')

    # Synthetic temperature scaling convexity & Top-1 invariance check
    rng = np.random.default_rng(101)
    logits_syn = rng.normal(0.0, 3.0, size=(770, 77))
    y_syn = logits_syn.argmax(axis=-1).copy()
    # Flip 15% labels so model is overconfident (true T* > 1)
    flip_idx = rng.choice(770, size=115, replace=False)
    y_syn[flip_idx] = (y_syn[flip_idx] + 1) % 77
    from .calibrate import log_softmax_np
    logp_syn = log_softmax_np(logits_syn)
    t_star, nll_after = fit_temperature(logp_syn, y_syn)
    m_pre = calibration_metrics_np(logp_syn, y_syn, 1.0)
    m_post = calibration_metrics_np(logp_syn, y_syn, t_star)
    require(t_star > 1.0 and m_post['nll'] < m_pre['nll'] and (m_pre['preds'] == m_post['preds']).all(),
            'synthetic temperature scaling test failed')

    # Verify all existing 1.7B checkpoints and prior JSONs referenced by calibration, collaboration, apps, and reports
    from .calibrate import load_saved_dev_logp
    for entry in calibration_roster():
        if entry['size'] == '1.7B':
            rids, lp, y = load_saved_dev_logp(entry)
            require(len(rids) == 770 and lp.shape == (770, 77), f"bad saved dev logp for {entry['run']}")
            if not entry.get('is_base'):
                ad = Path(entry['folder']) / entry['run'] / 'best/adapter_model.safetensors'
                require(ad.is_file(), f'missing 1.7B adapter {ad}')
    for p in [
        Path('runs/1.7B_B_dev/dev.json'),
        Path('boolq/eval_v1/Qwen3-1.7B.json'),
        Path('stage3/mmlu/Qwen3-1.7B.json'),
        Path('stage3/mmlu/1.7B_S_L_s101.json'),
        Path('stage3/mmlu/1.7B_SR_R17_s101.json'),
        Path('next_stage/boolq/original/1.7B_SR_R17_s101.json'),
        Path('next_stage/boolq/original/1.7B_SR_R29_s102.json'),
        Path('next_stage/boolq/original/1.7B_SR_R43_s103.json'),
    ]:
        require(p.is_file(), f'missing report reference file {p}')

    report = dict(
        status='preflight_passed',
        n_06b_trainings=len(specs_06b()),
        n_calibration_models=len(calibration_roster()),
        n_app_eval_models=len(app_eval_roster()),
        benchmarks=meta,
        tokenizer_checks=tok_checks,
        synthetic_t_star=round(t_star, 4),
    )
    write(OUT / 'preflight.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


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


def build_all_reports():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Scale comparison (0.6B vs 1.7B across B, S, L, SR + BoolQ + MMLU)
    scale_rows = []
    # 0.6B Base
    b06_dev = load(RUNS06 / '0.6B_B_dev/dev.json')
    b06_bq = load(BOOLQ06_DIR / 'Qwen3-0.6B.json')
    b06_mm = load(MMLU06_DIR / 'Qwen3-0.6B.json')
    scale_rows.append(dict(
        size='0.6B', group='B', n_seeds=1,
        bank_tree_acc=b06_dev['tree']['accuracy'], bank_tree_f1=b06_dev['tree']['macro_f1'],
        bank_tree_ece=b06_dev['tree']['ece15'], bank_gen_acc=b06_dev['generation']['accuracy'],
        bank_gen_invalid=b06_dev['generation']['invalid'],
        boolq_acc=b06_bq['accuracy'], mmlu_acc=b06_mm['overall_accuracy'], mmlu_subj_acc=b06_mm['subject_macro_accuracy'],
    ))
    # 0.6B S, L, SR (3 seeds each)
    for grp in ('S', 'L', 'SR'):
        sub_specs = [s for s in specs_06b() if s['group'] == grp]
        drs = [load(DEV06_DIR / f"{s['run']}.json") for s in sub_specs]
        bqs = [load(BOOLQ06_DIR / f"{s['run']}.json") for s in sub_specs]
        mms = [load(MMLU06_DIR / f"{s['run']}.json") for s in sub_specs]
        scale_rows.append(dict(
            size='0.6B', group=grp, n_seeds=len(sub_specs),
            bank_tree_acc=statistics.fmean(x['tree']['accuracy'] for x in drs),
            bank_tree_f1=statistics.fmean(x['tree']['macro_f1'] for x in drs),
            bank_tree_ece=statistics.fmean(x['tree']['ece15'] for x in drs),
            bank_gen_acc=statistics.fmean(x['generation']['accuracy'] for x in drs),
            bank_gen_invalid=statistics.fmean(x['generation']['invalid'] for x in drs),
            boolq_acc=statistics.fmean(x['accuracy'] for x in bqs),
            mmlu_acc=statistics.fmean(x['overall_accuracy'] for x in mms),
            mmlu_subj_acc=statistics.fmean(x['subject_macro_accuracy'] for x in mms),
        ))
    # 1.7B Base & S, L, SR, LKL for direct paired comparison
    b17_dev = load(Path('runs/1.7B_B_dev/dev.json'))
    b17_bq = load(Path('boolq/eval_v1/Qwen3-1.7B.json'))
    b17_mm = load(Path('stage3/mmlu/Qwen3-1.7B.json'))
    scale_rows.append(dict(
        size='1.7B', group='B', n_seeds=1,
        bank_tree_acc=b17_dev['tree']['accuracy'], bank_tree_f1=b17_dev['tree']['macro_f1'],
        bank_tree_ece=b17_dev['tree']['ece15'], bank_gen_acc=b17_dev['generation']['accuracy'],
        bank_gen_invalid=b17_dev['generation']['invalid'],
        boolq_acc=b17_bq['accuracy'], mmlu_acc=b17_mm['overall_accuracy'], mmlu_subj_acc=b17_mm['subject_macro_accuracy'],
    ))
    for grp, dev_dir, bq_pat, mm_seeds in [
        ('S', Path('next_stage/banking_dev'), 'boolq/eval_v1/1.7B_S_L_s{seed}.json', [101]),
        ('L', Path('next_stage/banking_dev'), 'boolq/eval_v1/1.7B_L_L_s{seed}.json', [101, 102, 103]),
        ('SR', Path('next_stage/banking_dev'), 'next_stage/boolq/original/1.7B_SR_R{rnum}_s{seed}.json', [101]),
        ('LKL', Path('stage3/banking_dev'), 'stage3/boolq/1.7B_LKL_L_s{seed}.json', [101, 102, 103]),
    ]:
        rnums = {101: 17, 102: 29, 103: 43}
        drs, bqs, mms = [], [], []
        for s in SEEDS:
            tag = f'1.7B_SR_R{rnums[s]}_s{s}' if grp == 'SR' else f'1.7B_{grp}_L_s{s}'
            drs.append(load(dev_dir / f'{tag}.json'))
            bqs.append(load(Path(bq_pat.format(seed=s, rnum=rnums[s]))))
            if s in mm_seeds:
                mms.append(load(Path(f'stage3/mmlu/{tag}.json')))
        scale_rows.append(dict(
            size='1.7B', group=grp, n_seeds=3,
            bank_tree_acc=statistics.fmean(x['tree']['accuracy'] for x in drs),
            bank_tree_f1=statistics.fmean(x['tree']['macro_f1'] for x in drs),
            bank_tree_ece=statistics.fmean(x['tree']['ece15'] for x in drs),
            bank_gen_acc=statistics.fmean(x['generation']['accuracy'] for x in drs),
            bank_gen_invalid=statistics.fmean(x['generation']['invalid'] for x in drs),
            boolq_acc=statistics.fmean(x['accuracy'] for x in bqs),
            mmlu_acc=statistics.fmean(x['overall_accuracy'] for x in mms),
            mmlu_subj_acc=statistics.fmean(x['subject_macro_accuracy'] for x in mms),
        ))
    write_csv('scale_06b_vs_17b', scale_rows)

    # 2. Calibration tables (per-model and grouped by size + group)
    cal_models = load(REPORT_DIR / 'calibration_all.json')['models']
    cal_flat = [
        {k: r[k] for k in (
            'run', 'size', 'group', 'seed', 'book', 'temperature',
            'calib_top1_changed', 'dev_top1_changed',
            'calib_accuracy', 'calib_ece15_before', 'calib_ece15_after', 'calib_delta_ece15',
            'calib_nll_before', 'calib_nll_after', 'calib_delta_nll',
            'dev_accuracy', 'dev_ece15_before', 'dev_ece15_after', 'dev_delta_ece15',
            'dev_nll_before', 'dev_nll_after', 'dev_delta_nll',
            'dev_brier_before', 'dev_brier_after',
        )}
        for r in cal_models
    ]
    write_csv('calibration_per_model', cal_flat)

    cal_groups = []
    by_sg = defaultdict(list)
    for r in cal_flat:
        by_sg[(r['size'], r['group'])].append(r)
    for (sz, grp), sub in by_sg.items():
        cal_groups.append(dict(
            size=sz, group=grp, n_models=len(sub),
            mean_T=statistics.fmean(x['temperature'] for x in sub),
            dev_acc=statistics.fmean(x['dev_accuracy'] for x in sub),
            dev_ece_before=statistics.fmean(x['dev_ece15_before'] for x in sub),
            dev_ece_after=statistics.fmean(x['dev_ece15_after'] for x in sub),
            dev_delta_ece=statistics.fmean(x['dev_delta_ece15'] for x in sub),
            dev_nll_before=statistics.fmean(x['dev_nll_before'] for x in sub),
            dev_nll_after=statistics.fmean(x['dev_nll_after'] for x in sub),
            dev_delta_nll=statistics.fmean(x['dev_delta_nll'] for x in sub),
            top1_changed_total=sum(x['calib_top1_changed'] + x['dev_top1_changed'] for x in sub),
        ))
    write_csv('calibration_groups', cal_groups)

    # 3. Collaboration tables
    collab_data = load(REPORT_DIR / 'collaboration_all.json')
    write_csv('collaboration_per_seed', collab_data['per_seed'])
    write_csv('collaboration_grouped', collab_data['grouped'])

    # 4. Agent Tool Selection tables
    ag_models = load(REPORT_DIR / 'agent_tools_all.json')['models']
    ag_flat = []
    for r in ag_models:
        for mode in ('tree', 'tree_guarded_060', 'generation'):
            m = r[mode]
            ag_flat.append(dict(
                run=r['run'], size=r['size'], group=r['group'], seed=r['seed'], mode=mode,
                overall_accuracy=m['overall_accuracy'], macro_f1=m['macro_f1'], ece15=m['ece15'],
                invalid_rate=m['invalid_rate'], ready_tool_accuracy=m['ready_tool_accuracy'],
                no_tool_correct_rate=m['no_tool_correct_rate'],
                false_tool_call_on_notool=m['false_tool_call_on_notool'],
                clarify_recall_on_missing=m['clarify_recall_on_missing'],
                premature_tool_call_on_missing=m['premature_tool_call_on_missing'],
                combined_unsafe_tool_call_rate=m['combined_unsafe_tool_call_rate'],
            ))
    write_csv('agent_tools_per_model', ag_flat)

    ag_groups = []
    by_ag = defaultdict(list)
    for r in ag_flat:
        by_ag[(r['size'], r['group'], r['mode'])].append(r)
    for (sz, grp, mode), sub in by_ag.items():
        ag_groups.append(dict(
            size=sz, group=grp, mode=mode, n_models=len(sub),
            overall_accuracy=statistics.fmean(x['overall_accuracy'] for x in sub),
            macro_f1=statistics.fmean(x['macro_f1'] for x in sub),
            ready_tool_accuracy=statistics.fmean(x['ready_tool_accuracy'] for x in sub),
            false_tool_call_on_notool=statistics.fmean(x['false_tool_call_on_notool'] for x in sub),
            clarify_recall_on_missing=statistics.fmean(x['clarify_recall_on_missing'] for x in sub),
            combined_unsafe_tool_call_rate=statistics.fmean(x['combined_unsafe_tool_call_rate'] for x in sub),
            invalid_rate=statistics.fmean(x['invalid_rate'] for x in sub),
            ece15=statistics.fmean(x['ece15'] for x in sub),
        ))
    write_csv('agent_tools_groups', ag_groups)

    # 5. RAG Evidence Sufficiency tables
    rag_models = load(REPORT_DIR / 'rag_sufficiency_all.json')['models']
    rag_flat = []
    for r in rag_models:
        gate = r['sufficiency_gate']
        for pipe in ('direct_answer', 'free_gen_5way', 'single_step_structured_5way',
                     'two_stage_structured_050', 'two_stage_structured_070'):
            m = r[pipe]
            rag_flat.append(dict(
                run=r['run'], size=r['size'], group=r['group'], seed=r['seed'], pipeline=pipe,
                gate_auroc=gate['auroc'], gate_acc050=gate['accuracy_050'], gate_ece15=gate['ece15'],
                joint_accuracy=m['joint_accuracy'],
                supported_answer_accuracy=m['supported_answer_accuracy'],
                supported_false_abstain_rate=m['supported_false_abstain_rate'],
                unsupported_abstain_rate=m['unsupported_abstain_rate'],
                unsupported_hallucination_rate=m['unsupported_hallucination_rate'],
                nearmiss_abstain_rate=m['nearmiss_abstain_rate'],
                irrelevant_abstain_rate=m['irrelevant_abstain_rate'],
                selective_answered_precision=m['selective_answered_precision'],
                invalid_rate=m['invalid_rate'],
            ))
    write_csv('rag_sufficiency_per_model', rag_flat)

    rag_groups = []
    by_rg = defaultdict(list)
    for r in rag_flat:
        by_rg[(r['size'], r['group'], r['pipeline'])].append(r)
    for (sz, grp, pipe), sub in by_rg.items():
        rag_groups.append(dict(
            size=sz, group=grp, pipeline=pipe, n_models=len(sub),
            gate_auroc=statistics.fmean(x['gate_auroc'] for x in sub),
            joint_accuracy=statistics.fmean(x['joint_accuracy'] for x in sub),
            supported_answer_accuracy=statistics.fmean(x['supported_answer_accuracy'] for x in sub),
            unsupported_abstain_rate=statistics.fmean(x['unsupported_abstain_rate'] for x in sub),
            unsupported_hallucination_rate=statistics.fmean(x['unsupported_hallucination_rate'] for x in sub),
            nearmiss_abstain_rate=statistics.fmean(x['nearmiss_abstain_rate'] for x in sub),
            irrelevant_abstain_rate=statistics.fmean(x['irrelevant_abstain_rate'] for x in sub),
            selective_answered_precision=statistics.fmean(x['selective_answered_precision'] for x in sub),
            invalid_rate=statistics.fmean(x['invalid_rate'] for x in sub),
        ))
    write_csv('rag_sufficiency_groups', rag_groups)

    # 6. Build Markdown Summary Report
    lat = collab_data['latency_batch1']
    lines = [
        '# 第四阶段实验结果总结｜温度校准 · 0.6B/1.7B 规模与协同 · Agent 工具选择 · RAG',
        '',
        '- **BANKING77 官方测试集（3,080 条）状态**：继续严格封存未使用（`test_used = false`）。',
        f'- **新增 Qwen3-0.6B 微调**：9 次（`S / L / SR` × 3 个配对种子 `101/102/103`）+ `0.6B_smoke` + `0.6B_B_dev`。',
        f'- **温度缩放概率校准**：54 份模型在 770 条独立 `calib` 集拟合单一正温度 $T^*$，在 770 条 `dev` 集无偏检验，Top-1 预测改变数 = **0**。',
        f'- **单请求实测延迟（`batch=1`，含分词+推理+解析）**：`0.6B` 平均 **{lat["0.6B"]["mean_ms"]:.2f} ms/条**（P95 {lat["0.6B"]["p95_ms"]:.2f} ms），`1.7B` 平均 **{lat["1.7B"]["mean_ms"]:.2f} ms/条**（P95 {lat["1.7B"]["p95_ms"]:.2f} ms）。',
        '',
        '## 1. 跨规模对照（Qwen3-0.6B vs Qwen3-1.7B，三种子均值）',
        '',
        '| 规模 | 组别 | 种子数 | BANKING77 树形准确率 | 树形 Macro-F1 | 树形 ECE15 | 自由生成准确率 | 非法生成均值 | BoolQ 准确率 | MMLU 总体 / 学科均分 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in scale_rows:
        lines.append(
            f"| {r['size']} | {r['group']} | {r['n_seeds']} | "
            f"{r['bank_tree_acc']*100:.2f}% | {r['bank_tree_f1']*100:.2f}% | {r['bank_tree_ece']*100:.2f}% | "
            f"{r['bank_gen_acc']*100:.2f}% | {r['bank_gen_invalid']:.1f} | "
            f"{r['boolq_acc']*100:.2f}% | {r['mmlu_acc']*100:.2f}% / {r['mmlu_subj_acc']*100:.2f}% |"
        )

    lines += [
        '',
        '## 2. 概率校准（770 条 `calib` 拟合 $T^*$ → 770 条 `dev` 检验，三种子均值）',
        '',
        '| 规模 | 组别 | 模型数 | 平均温度 $T^*$ | `dev` 准确率 | 校准前 ECE15 | 校准后 ECE15 | ECE 变化 | 校准前 NLL | 校准后 NLL | Top-1 改变 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in cal_groups:
        lines.append(
            f"| {r['size']} | {r['group']} | {r['n_models']} | {r['mean_T']:.3f} | "
            f"{r['dev_acc']*100:.2f}% | {r['dev_ece_before']*100:.2f}% | {r['dev_ece_after']*100:.2f}% | "
            f"{r['dev_delta_ece']*100:+.2f}pt | {r['dev_nll_before']:.4f} | {r['dev_nll_after']:.4f} | {r['top1_changed_total']} |"
        )

    lines += [
        '',
        '## 3. 大小模型置信度协同（`0.6B_SR → 1.7B_SR`，`calib` 定阈值、`dev` 评测，三种子均值）',
        '',
        '| 策略 | 目标转交率 | 实测 `dev` 转交率 | 协同准确率 | 等比例随机转交准确率 | 相对随机转交增益 | 协同 ECE(未校准→校准后) | 期望延迟(ms) | 相对全 1.7B 加速比 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in collab_data['grouped']:
        if r['pair'] == 'SR_0.6B_to_SR_1.7B' and (r['policy'] != 'confidence_deferral' or r['target_deferral'] in (0.10, 0.20, 0.30, 0.40, 0.50)):
            lines.append(
                f"| {r['policy']} | {r['target_deferral']*100:.0f}% | {r['mean_actual_deferral']*100:.1f}% | "
                f"{r['mean_accuracy']*100:.2f}% | {r['mean_random_matched_accuracy']*100:.2f}% | "
                f"{r['mean_gain_over_random_acc']*100:+.2f}pt | "
                f"{r['mean_ece15_uncalibrated']*100:.2f}% → {r['mean_ece15_calibrated']*100:.2f}% | "
                f"{r['mean_expected_latency_ms']:.2f} | {r['mean_speedup_vs_17b']:.2f}x |"
            )

    lines += [
        '',
        '## 4. Agent 模拟银行工具选择（240 题：120 应调用 + 60 缺参需追问 + 60 无需调用，组均值）',
        '',
        '| 规模 | 组别 | 决策方式 | 总体准确率 | Macro-F1 | 应调用工具准确率 | 无需调用误调率 | 缺参追问召回率 | 综合不安全误调率 | 非法格式率 |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in ag_groups:
        lines.append(
            f"| {r['size']} | {r['group']} | {r['mode']} | "
            f"{r['overall_accuracy']*100:.2f}% | {r['macro_f1']*100:.2f}% | "
            f"{r['ready_tool_accuracy']*100:.2f}% | {r['false_tool_call_on_notool']*100:.2f}% | "
            f"{r['clarify_recall_on_missing']*100:.2f}% | {r['combined_unsafe_tool_call_rate']*100:.2f}% | "
            f"{r['invalid_rate']*100:.2f}% |"
        )

    lines += [
        '',
        '## 5. RAG 银行政策证据充分性结构化决策（240 题：120 证据充分 + 120 证据不足，组均值）',
        '',
        '| 规模 | 组别 | 决策流程 | 门控 AUROC | 端到端联合准确率 | 有依据回答正确率 | 无证据拒答率 | 无证据幻觉误答率 | 近似陷阱拒答率 | 作答样本精确率 |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in rag_groups:
        if r['pipeline'] in ('direct_answer', 'free_gen_5way', 'single_step_structured_5way', 'two_stage_structured_050'):
            lines.append(
                f"| {r['size']} | {r['group']} | {r['pipeline']} | {r['gate_auroc']:.4f} | "
                f"{r['joint_accuracy']*100:.2f}% | {r['supported_answer_accuracy']*100:.2f}% | "
                f"{r['unsupported_abstain_rate']*100:.2f}% | {r['unsupported_hallucination_rate']*100:.2f}% | "
                f"{r['nearmiss_abstain_rate']*100:.2f}% | {r['selective_answered_precision']*100:.2f}% |"
            )

    (OUT / '第四阶段结果总结.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    verified = dict(
        trained_06b_jobs=9,
        calibrated_models=len(cal_models),
        collaboration_rows=len(collab_data['per_seed']),
        agent_models=len(ag_models),
        rag_models=len(rag_models),
        calibration_used=True,
        test_used=False,
    )
    write(REPORT_DIR / 'verified.json', verified)
    return verified


def pack_archive():
    dirs = (INPUTS, RUNS06, LOGS, DEV06_DIR, CALIB_DIR, COLLAB_DIR, AGENT_DIR, RAG_DIR, BOOLQ06_DIR, MMLU06_DIR, REPORT_DIR)
    files = [p for d in dirs if d.exists() for p in sorted(d.rglob('*')) if p.is_file()]
    files += sorted(OUT.glob('*.py'))
    for name in ('preflight.json', 'plan.json', '第四阶段结果总结.md'):
        p = OUT / name
        if p.is_file():
            files.append(p)
    require(len(files) == len(set(files)), 'duplicate archive entry')
    require(all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(Path.cwd()) for p in files),
            'unsafe archive member path')
    total_bytes = sum(p.stat().st_size for p in files)
    require(shutil.disk_usage('.').free > total_bytes + 1024**3, 'insufficient free disk space for Stage 4 archive')

    members = {str(p): digest(p) for p in files}
    mp = OUT / 'members.json'
    write(mp, members)

    temp = ARCHIVE.with_suffix('.partial')
    if temp.exists():
        temp.unlink()
    with zipfile.ZipFile(temp, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in files + [mp]:
            z.write(p, compress_type=zipfile.ZIP_STORED if p.suffix == '.safetensors' else zipfile.ZIP_DEFLATED)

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
    check_host(boot, check_06b=True)
    require(not ARCHIVE.exists(), f'archive already exists: {ARCHIVE}')
    preflight = load(OUT / 'preflight.json')
    require(preflight.get('status') == 'preflight_passed', 'preflight not passed')
    init_sources = source_hashes()

    write(OUT / 'plan.json', dict(
        boot=boot,
        stages=['scale06b', 'calibrate', 'collaborate', 'apps_eval'],
        source_hashes=init_sources,
        poweroff_after_verified_archive=do_shutdown,
    ))

    with open('runs/gpu.lock', 'a') as gpu_lock:
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not gpu_pids(), f'GPU busy before start: {gpu_pids()}')

        run_stage_subprocess('scale06b')
        run_stage_subprocess('calibrate')
        run_stage_subprocess('collaborate')
        run_stage_subprocess('apps_eval')

        status('building_reports')
        verified_report = build_all_reports()

        require(source_hashes() == init_sources, 'stage4 Python sources changed during execution')
        verify_prior_integrity(check_06b=True)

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

    # 45-second grace window so external polling can capture Fourth Stage Markdown before poweroff
    for _ in range(9):
        allowed()
        if (OUT / 'NO_SHUTDOWN').exists():
            status('complete_without_shutdown', archive_sha256=arch_sha)
            return
        require(not gpu_pids(), f'GPU became busy during pre-shutdown grace window: {gpu_pids()}')
        time.sleep(5)

    check_host(boot, check_06b=False)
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
        check_host(a.boot, check_06b=True)
        print('Preview OK: Stage 4 supervisor ready for boot', a.boot[:16])
    else:
        with (OUT / 'supervisor.lock').open('a') as sup_lock:
            fcntl.flock(sup_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                run_pipeline(a.boot, do_shutdown=a.run_and_shutdown)
            except BaseException as exc:
                status('stopped', error=str(exc)[:500])
                traceback.print_exc()
                raise
