"""Stage 3 report builder and fail-closed AutoDL supervisor (seed 101 -> auto-replication -> archive -> shutdown)."""
from pathlib import Path
import argparse, csv, fcntl, json, os, shutil, statistics, subprocess, sys, time, traceback, zipfile

from .config import (
    ARCHIVE, BOOLQ_DIR, DEV_DIR, INPUTS, LOGS, MACRO_F1_MAX_DROP, MMLU_DIR,
    OUT, PERM_DIR, REPORT_DIR, ROOT, RUNS, SEEDS, SHUTDOWN_BIN, SHUTDOWN_SHA,
    allowed, digest, load, make_spec, mark, require, seed101_specs,
    verify_prior_integrity, write,
)
from .eval_s3 import (
    analyze_negatives, evaluate_boolq_incremental, evaluate_dev_readout,
    evaluate_mmlu, evaluate_permutations, verify_trained_run,
)

BOOT = Path('/proc/sys/kernel/random/boot_id')


def status(phase, **kw):
    mark('state', phase, **kw)


def gpu_pids():
    return subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
        text=True, timeout=20,
    ).strip()


def check_host(boot):
    verify_prior_integrity()
    require(len(boot) == 64 and digest(BOOT) == boot, 'boot session changed')
    require(digest(SHUTDOWN_BIN) == SHUTDOWN_SHA and os.access(SHUTDOWN_BIN, os.X_OK), 'unexpected /usr/bin/shutdown')
    require(not (OUT / 'shutdown.request').exists(), 'shutdown already requested earlier')


def source_hashes():
    return {str(p): digest(p) for p in sorted(OUT.glob('*.py'))}


def run_subprocess(args, log_path):
    LOGS.mkdir(parents=True, exist_ok=True)
    with Path(log_path).open('x', encoding='utf-8') as f:
        subprocess.run([sys.executable, '-B', '-u', *args], stdout=f, stderr=subprocess.STDOUT, check=True)


def write_csv(name, rows):
    require(len(rows) > 0, f'empty table {name}')
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    p = REPORT_DIR / f'{name}.csv'
    tmp = p.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def train_and_verify(group, seed, micro):
    allowed()
    spec = make_spec(group, seed)
    tag = spec['run']
    d = RUNS / tag
    if not (d / 'done.json').is_file():
        require(not d.exists(), f'incomplete run directory exists: {d}')
        status('training', run=tag, group=group, seed=seed, micro=micro)
        run_subprocess(
            ['-m', 'stage3.train_s3', '--group', group, '--seed', str(seed), '--micro', str(micro)],
            LOGS / f'{tag}.log',
        )
    verified = verify_trained_run(group, seed, expected_micro=micro)
    dev_res = evaluate_dev_readout(group, seed)
    status('verified_run', run=tag, tree_acc=round(dev_res['tree']['accuracy'], 6),
           tree_macro_f1=round(dev_res['tree']['macro_f1'], 6),
           gen_acc=round(dev_res['generation']['accuracy'], 6))
    return verified, dev_res


def decide_replications(neg_s101, perm_s101, boolq_rows, mmlu_rows):
    """
    Pre-registered replication decision rules on seed 101 vs baseline 1.7B_L_L_s101:
      - Guardrail for any direction: BANKING77 dev tree Macro-F1 drop <= 0.5 percentage points (0.005).
      - Hard Negative (LHN + LRN): LHN hard_confusion_rate < LRN hard_confusion_rate
        AND LHN hard_confusion_rate <= L hard_confusion_rate.
      - Order Perturbation (LP): LP mean_flip_rate < L mean_flip_rate.
      - KL Regularization (LKL): LKL improves MMLU overall_accuracy OR BoolQ accuracy over L_s101.
    """
    neg_by = {r['group']: r for r in neg_s101['per_run'] if r['seed'] == 101}
    l_f1 = neg_by['L']['tree_macro_f1']
    min_f1 = l_f1 - MACRO_F1_MAX_DROP

    lhn_ok = (
        neg_by['LHN']['hard_confusion_rate'] < neg_by['LRN']['hard_confusion_rate']
        and neg_by['LHN']['hard_confusion_rate'] <= neg_by['L']['hard_confusion_rate']
        and neg_by['LHN']['tree_macro_f1'] >= min_f1
    )

    perm_by = {s['group']: s for s in perm_s101['summaries'] if s['seed'] == 101}
    lp_ok = (
        perm_by['LP']['mean_flip_rate'] < perm_by['L']['mean_flip_rate']
        and perm_by['LP']['orig_macro_f1'] >= min_f1
    )

    bq_by = {(r['group'], r['seed']): r for r in boolq_rows}
    mm_by = {(r['group'], r['seed']): r for r in mmlu_rows}
    lkl_dev = load(DEV_DIR / '1.7B_LKL_L_s101.json')
    lkl_f1 = lkl_dev['tree']['macro_f1']
    lkl_ok = (
        (mm_by[('LKL', 101)]['overall_accuracy'] > mm_by[('L', 101)]['overall_accuracy']
         or bq_by[('LKL', 101)]['accuracy'] > bq_by[('L', 101)]['accuracy'])
        and lkl_f1 >= min_f1
    )

    replicate_groups = []
    if lhn_ok:
        replicate_groups.extend(['LRN', 'LHN'])
    if lp_ok:
        replicate_groups.append('LP')
    if lkl_ok:
        replicate_groups.append('LKL')

    decision = dict(
        baseline_L_s101_macro_f1=l_f1,
        min_allowed_macro_f1=min_f1,
        hard_negative=dict(
            qualifies=lhn_ok,
            L_hard_conf_count=neg_by['L']['hard_confusion_count'],
            LRN_hard_conf_count=neg_by['LRN']['hard_confusion_count'],
            LHN_hard_conf_count=neg_by['LHN']['hard_confusion_count'],
            LHN_macro_f1=neg_by['LHN']['tree_macro_f1'],
            LRN_macro_f1=neg_by['LRN']['tree_macro_f1'],
        ),
        order_perturbation=dict(
            qualifies=lp_ok,
            L_mean_flip_rate=perm_by['L']['mean_flip_rate'],
            LP_mean_flip_rate=perm_by['LP']['mean_flip_rate'],
            LP_orig_macro_f1=perm_by['LP']['orig_macro_f1'],
        ),
        kl_regularization=dict(
            qualifies=lkl_ok,
            L_mmlu_acc=mm_by[('L', 101)]['overall_accuracy'],
            LKL_mmlu_acc=mm_by[('LKL', 101)]['overall_accuracy'],
            L_boolq_acc=bq_by[('L', 101)]['accuracy'],
            LKL_boolq_acc=bq_by[('LKL', 101)]['accuracy'],
            LKL_macro_f1=lkl_f1,
        ),
        replicate_groups=replicate_groups,
        extra_training_runs=[make_spec(g, s)['run'] for s in (102, 103) for g in replicate_groups],
    )
    write(OUT / 'replication_decision.json', decision)
    return decision


def build_reports(trained_specs, neg_res, perm_res, boolq_rows, mmlu_rows, decision):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. BANKING77 dev table for all Stage 3 trained checkpoints + matched L baselines
    dev_table = []
    trained_seeds = sorted({s['seed'] for s in trained_specs})
    for seed in trained_seeds:
        l_sum = load(Path(f'next_stage/banking_dev/1.7B_L_L_s{seed}.json'))
        l_ep = l_sum['epoch']
        l_det = load(Path(f'runs/1.7B_L_L_s{seed}/dev{l_ep}.json'))
        l_done = load(Path(f'runs/1.7B_L_L_s{seed}/done.json'))
        dev_table.append(dict(
            run=l_sum['run'], group='L', seed=seed, epoch=l_ep,
            tree_accuracy=l_sum['tree']['accuracy'], tree_macro_f1=l_sum['tree']['macro_f1'],
            tree_ece15=l_sum['tree']['ece15'], tree_nll=l_det['tree']['nll'],
            root_nll=l_sum['root_nll'], units_nll=l_sum['units_nll'],
            gen_accuracy=l_sum['generation']['accuracy'], gen_macro_f1=l_sum['generation']['macro_f1'],
            gen_invalid=l_sum['generation']['invalid'], training_wall_s=l_done['training_wall_s'],
        ))
    for spec in trained_specs:
        s = load(DEV_DIR / f"{spec['run']}.json")
        done = load(RUNS / spec['run'] / 'done.json')
        dev_table.append(dict(
            run=s['run'], group=s['group'], seed=s['seed'], epoch=s['epoch'],
            tree_accuracy=s['tree']['accuracy'], tree_macro_f1=s['tree']['macro_f1'],
            tree_ece15=s['tree']['ece15'], tree_nll=s['tree_nll'],
            root_nll=s['root_nll'], units_nll=s['units_nll'],
            gen_accuracy=s['generation']['accuracy'], gen_macro_f1=s['generation']['macro_f1'],
            gen_invalid=s['generation']['invalid'], training_wall_s=done['training_wall_s'],
        ))
    write_csv('banking_dev_stage3', dev_table)
    write_csv('negative_pairs_eval', neg_res['per_run'])
    write_csv('negative_pairs_contrasts', neg_res['contrasts'])
    write_csv('permutation_eval', [
        {k: v for k, v in s.items() if k not in ('per_order', 'predictions_by_order')}
        for s in perm_res['summaries']
    ])
    write_csv('permutation_per_order', perm_res['per_order'])
    write_csv('boolq_stage3', [
        {k: r[k] for k in ('run', 'group', 'seed', 'book', 'source', 'accuracy', 'macro_f1',
                           'yes_rate', 'yes_recall', 'no_recall', 'ece15', 'mean_nll')}
        for r in boolq_rows
    ])
    write_csv('mmlu_overall', [
        {k: r[k] for k in ('run', 'group', 'seed', 'book', 'n', 'correct', 'overall_accuracy',
                           'subject_macro_accuracy', 'ece15', 'mean_nll',
                           'A_rate', 'B_rate', 'C_rate', 'D_rate',
                           'top1_candidate_rate', 'mean_candidate_mass',
                           'abnormal_letter_bias', 'pad_check_delta', 'elapsed_s')}
        for r in mmlu_rows
    ])
    subj_rows = []
    for r in mmlu_rows:
        for subj, acc in r['per_subject'].items():
            subj_rows.append(dict(run=r['run'], group=r['group'], seed=r['seed'], subject=subj, accuracy=acc))
    write_csv('mmlu_by_subject', subj_rows)

    # Build concise Markdown summary on AutoDL data disk
    lines = [
        '# 第三阶段实验结果总结｜Qwen3-1.7B',
        '',
        f'- 新增微调次数：**{len(trained_specs)} 次**（首轮 4 次 `seed=101`，达标自动复验 {len(trained_specs) - 4} 次）',
        f'- 自动复验判定：`replicate_groups = {decision["replicate_groups"]}`',
        '- 预留校准集（770 条）与 BANKING77 官方测试集（3,080 条）保持封存未使用。',
        '',
        '## 1. BANKING77 开发集（原展示顺序，770 条）',
        '',
        '| 运行名 | 组别 | 种子 | 最优轮次 | 树形准确率 | 树形 Macro-F1 | 树形 ECE15 | 树形 NLL | 自由生成准确率 | 非法输出数 | 训练耗时(s) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in dev_table:
        lines.append(
            f"| `{r['run']}` | {r['group']} | {r['seed']} | {r['epoch']} | "
            f"{r['tree_accuracy']*100:.2f}% | {r['tree_macro_f1']*100:.2f}% | "
            f"{r['tree_ece15']*100:.2f}% | {r['tree_nll']:.4f} | "
            f"{r['gen_accuracy']*100:.2f}% | {r['gen_invalid']} | {r['training_wall_s']:.1f} |"
        )

    lines += [
        '',
        '## 2. 困难负例 vs 随机负例对照（开发集目标混淆率）',
        '',
        '| 运行名 | 组别 | 种子 | 落入困难负类数 / 占比 | 落入对照负类数 / 占比 | 总错分数 | 树形准确率 | 树形 Macro-F1 |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in neg_res['per_run']:
        lines.append(
            f"| `{r['run']}` | {r['group']} | {r['seed']} | "
            f"{r['hard_confusion_count']} ({r['hard_confusion_rate']*100:.2f}%) | "
            f"{r['control_confusion_count']} ({r['control_confusion_rate']*100:.2f}%) | "
            f"{r['total_errors']} | {r['tree_accuracy']*100:.2f}% | {r['tree_macro_f1']*100:.2f}% |"
        )

    lines += [
        '',
        '## 3. 类别顺序扰动稳定性（原顺序 + 701/702/703 三套未见排列）',
        '',
        '| 运行名 | 组别 | 种子 | 原顺序准确率 | 三套重排平均准确率 | 四顺序最差准确率 | 平均预测翻转率 | 最大翻转率 |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for s in perm_res['summaries']:
        lines.append(
            f"| `{s['run']}` | {s['group']} | {s['seed']} | "
            f"{s['orig_accuracy']*100:.2f}% | {s['perm_mean_accuracy']*100:.2f}% | "
            f"{s['worst_all4_accuracy']*100:.2f}% | {s['mean_flip_rate']*100:.2f}% | {s['max_flip_rate']*100:.2f}% |"
        )

    lines += [
        '',
        '## 4. MMLU 零样本验证集迁移（`all/validation` 1,531 题，57 学科）',
        '',
        '| 运行名 | 组别 | 种子 | 总体准确率 | 57 学科平均准确率 | ECE15 | NLL | A / B / C / D 选择比例 |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in mmlu_rows:
        sd = '-' if r['seed'] is None else str(r['seed'])
        rates = f"{r['A_rate']*100:.1f}/{r['B_rate']*100:.1f}/{r['C_rate']*100:.1f}/{r['D_rate']*100:.1f}%"
        lines.append(
            f"| `{r['run']}` | {r['group']} | {sd} | "
            f"{r['overall_accuracy']*100:.2f}% | {r['subject_macro_accuracy']*100:.2f}% | "
            f"{r['ece15']*100:.2f}% | {r['mean_nll']:.4f} | {rates} |"
        )

    lines += [
        '',
        '## 5. BoolQ 原提示迁移对照（3,270 题）',
        '',
        '| 运行名 | 组别 | 种子 | 来源 | 准确率 | Macro-F1 | Yes 召回率 | No 召回率 | ECE15 |',
        '|---|---|---:|---|---:|---:|---:|---:|---:|',
    ]
    for r in boolq_rows:
        if r['seed'] in (None, 101) or r['group'] in ('L', 'LKL'):
            sd = '-' if r['seed'] is None else str(r['seed'])
            lines.append(
                f"| `{r['run']}` | {r['group']} | {sd} | {r['source']} | "
                f"{r['accuracy']*100:.2f}% | {r['macro_f1']*100:.2f}% | "
                f"{r['yes_recall']*100:.2f}% | {r['no_recall']*100:.2f}% | {r['ece15']*100:.2f}% |"
            )

    md_text = '\n'.join(lines) + '\n'
    (OUT / '第三阶段结果总结.md').write_text(md_text, encoding='utf-8')

    digest_obj = dict(
        n_new_trainings=len(trained_specs),
        trained_runs=[s['run'] for s in trained_specs],
        replication_decision=decision,
        banking_dev=dev_table,
        negative_contrasts=neg_res['contrasts'],
        permutation_summaries=[
            {k: v for k, v in s.items() if k not in ('per_order', 'predictions_by_order')}
            for s in perm_res['summaries']
        ],
        permutation_contrasts=perm_res['contrasts'],
        mmlu=[
            {k: r[k] for k in ('run', 'group', 'seed', 'overall_accuracy', 'subject_macro_accuracy',
                               'ece15', 'mean_nll', 'A_rate', 'B_rate', 'C_rate', 'D_rate',
                               'abnormal_letter_bias', 'rotation_diagnostic')}
            for r in mmlu_rows
        ],
        boolq_new=[
            {k: r[k] for k in ('run', 'group', 'seed', 'accuracy', 'macro_f1', 'yes_recall', 'no_recall', 'ece15')}
            for r in boolq_rows if r['source'] == 'new_stage3' or (r['group'] in ('B', 'S', 'L', 'SR') and r['seed'] in (None, 101))
        ],
        test_used=False,
        calibration_used=False,
    )
    write(REPORT_DIR / 'summary_digest.json', digest_obj)
    verified = dict(
        training_jobs=len(trained_specs),
        dev_readout_rows=len(trained_specs) * 770,
        permutation_models=len(perm_res['summaries']),
        new_boolq_models=len(trained_specs),
        mmlu_models=len(mmlu_rows),
        mmlu_predictions=len(mmlu_rows) * 1531,
        test_used=False,
        calibration_used=False,
    )
    write(REPORT_DIR / 'verified.json', verified)
    return verified


def pack_archive():
    files = [
        p for d in (INPUTS, RUNS, LOGS, DEV_DIR, PERM_DIR, BOOLQ_DIR, MMLU_DIR, REPORT_DIR)
        if d.exists() for p in sorted(d.rglob('*')) if p.is_file()
    ]
    files += sorted(OUT.glob('*.py'))
    for name in ('preflight.json', 'plan.json', 'verified_train.json', 'replication_decision.json', '第三阶段结果总结.md'):
        p = OUT / name
        if p.is_file():
            files.append(p)
    require(len(files) == len(set(files)), 'duplicate archive file entry')
    require(all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(Path.cwd()) for p in files),
            'unsafe archive path')
    total_bytes = sum(p.stat().st_size for p in files)
    require(shutil.disk_usage('.').free > total_bytes + 1024**3, 'insufficient free space for zip archive')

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
                import hashlib
                require(hashlib.file_digest(f, 'sha256').hexdigest() == h, f'corrupted member in zip: {p_str}')
    temp.replace(ARCHIVE)
    arch_sha = digest(ARCHIVE)
    (OUT / 'SHA256SUMS').write_text(f'{arch_sha}  {ARCHIVE.name}\n', encoding='utf-8')
    os.sync()
    return arch_sha


def run_pipeline(boot, do_shutdown=True):
    check_host(boot)
    require(not ARCHIVE.exists(), f'archive already exists: {ARCHIVE}')
    preflight = load(OUT / 'preflight.json')
    require(preflight.get('status') == 'preflight_passed', 'preflight.json missing or not passed')
    micro = int(preflight['recommended_micro'])
    init_sources = source_hashes()

    plan_info = dict(
        boot=boot,
        micro=micro,
        seed101_runs=[s['run'] for s in seed101_specs()],
        auto_replicate_seeds=[102, 103],
        source_hashes=init_sources,
        poweroff_after_verified_archive=do_shutdown,
    )
    write(OUT / 'plan.json', plan_info)

    with open('runs/gpu.lock', 'a') as gpu_lock:
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not gpu_pids(), 'GPU has active compute processes before start')

        trained_specs = []
        verified_runs = []

        # Phase 1: Seed 101 (4 trainings)
        for spec in seed101_specs():
            v, _ = train_and_verify(spec['group'], 101, micro)
            trained_specs.append(spec)
            verified_runs.append(v)
            write(OUT / 'verified_train.json', verified_runs)

        # Phase 2: Seed 101 specialized diagnostics & transfer evaluations
        status('evaluating_seed101')
        neg_s101 = analyze_negatives([101])
        perm_s101 = evaluate_permutations([101])
        boolq_s101 = evaluate_boolq_incremental(trained_specs)
        mmlu_s101 = evaluate_mmlu(kl_seeds=[101])

        # Phase 3: Pre-registered automatic replication on seeds 102, 103
        decision = decide_replications(neg_s101, perm_s101, boolq_s101, mmlu_s101)
        status('replication_decided', replicate_groups=decision['replicate_groups'],
               extra_runs=len(decision['extra_training_runs']))

        rep_groups = decision['replicate_groups']
        if rep_groups:
            for seed in (102, 103):
                for grp in rep_groups:
                    spec = make_spec(grp, seed)
                    v, _ = train_and_verify(grp, seed, micro)
                    trained_specs.append(spec)
                    verified_runs.append(v)
                    write(OUT / 'verified_train.json', verified_runs)

        # Re-run full paired analyses across all completed seeds
        neg_seeds = [101, 102, 103] if 'LHN' in rep_groups else [101]
        perm_seeds = [101, 102, 103] if 'LP' in rep_groups else [101]
        kl_seeds = [101, 102, 103] if 'LKL' in rep_groups else [101]

        status('finalizing_evaluations', neg_seeds=neg_seeds, perm_seeds=perm_seeds, kl_seeds=kl_seeds)
        neg_final = analyze_negatives(neg_seeds)
        perm_final = evaluate_permutations(perm_seeds)
        boolq_final = evaluate_boolq_incremental(trained_specs)
        mmlu_final = evaluate_mmlu(kl_seeds=kl_seeds)

        verified_report = build_reports(trained_specs, neg_final, perm_final, boolq_final, mmlu_final, decision)

        # Final integrity verification before archiving
        require(source_hashes() == init_sources, 'stage3 Python sources modified during run')
        rechecked = [verify_trained_run(s['group'], s['seed'], expected_micro=micro) for s in trained_specs]
        require(rechecked == load(OUT / 'verified_train.json'), 'final adapter audit mismatch')
        verify_prior_integrity()

        status('archiving', **verified_report)
        arch_sha = pack_archive()
        ready_info = dict(
            status='archive_verified',
            archive=str(ARCHIVE),
            archive_sha256=arch_sha,
            archive_bytes=ARCHIVE.stat().st_size,
            **verified_report,
        )
        write(OUT / 'archive_ready.json', ready_info)
        status('archive_verified', **ready_info)

    # Release gpu.lock and wait grace window (45s) so external watcher can capture summary cleanly before poweroff
    if not do_shutdown or (OUT / 'NO_SHUTDOWN').exists():
        status('complete_without_shutdown', archive_sha256=arch_sha)
        return

    for _ in range(9):
        allowed()
        if (OUT / 'NO_SHUTDOWN').exists():
            status('complete_without_shutdown', archive_sha256=arch_sha)
            return
        require(not gpu_pids(), 'GPU became busy during pre-shutdown grace window')
        time.sleep(5)

    check_host(boot)
    allowed()
    require(not (OUT / 'NO_SHUTDOWN').exists() and not gpu_pids() and digest(ARCHIVE) == arch_sha,
            'pre-shutdown safety check failed')
    with (OUT / 'shutdown.request').open('x', encoding='utf-8') as f:
        f.write(arch_sha + '\n')
    status('shutdown_requested', archive_sha256=arch_sha, **verified_report)
    os.sync()
    subprocess.run(['/usr/bin/bash', str(SHUTDOWN_BIN)], check=True)
    status('shutdown_command_returned', archive_sha256=arch_sha)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--boot', required=True)
    ap.add_argument('--run-and-shutdown', action='store_true')
    ap.add_argument('--run-no-shutdown', action='store_true')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not (a.run_and_shutdown or a.run_no_shutdown):
        check_host(a.boot)
        print('Preview OK: Stage 3 supervisor ready for boot', a.boot[:16])
    else:
        with (OUT / 'supervisor.lock').open('a') as sup_lock:
            fcntl.flock(sup_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                run_pipeline(a.boot, do_shutdown=a.run_and_shutdown)
            except BaseException as exc:
                status('stopped', error=str(exc)[:500])
                traceback.print_exc()
                raise
