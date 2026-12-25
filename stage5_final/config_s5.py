"""Frozen protocol, locked checkpoint & temperature registry, and prior-stage integrity check for Stage 5 Final."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import csv, hashlib, json, os, shutil

from stage4.config_s4 import (
    CALIB_DIR as S4_CALIB_DIR,
    MAP_NUM,
    MODEL_06B,
    MODEL_17B,
    PHASE1_MEMBERS_SHA,
    RUNS06,
    SEEDS,
    SHUTDOWN_BIN,
    SHUTDOWN_SHA,
    STAGE3_ARCHIVE_SHA,
    calibration_roster,
)

ROOT = Path('/root/autodl-tmp/banking77')
OUT = Path('stage5_final')
INPUTS = OUT / 'inputs'
LOGS = OUT / 'logs'
TEST_DIR = OUT / 'banking_test'
PERM_TEST_DIR = OUT / 'permutations_test'
COLLAB_TEST_DIR = OUT / 'collaboration_test'
LATENCY_DIR = OUT / 'latency_batch1'
REPORT_DIR = OUT / 'report'
ARCHIVE = OUT / 'BANKING77-Stage5-OfficialTest-Final.zip'

TEST_CSV = INPUTS / 'test.csv'
TEST_CSV_SHA256 = 'd12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d'
STAGE4_ARCHIVE_SHA = 'cfb1d6bde8121cf6545a7f9570352ee979f03f26b2305a913efb439f5ee55469'
EVAL_BATCH = 8
PERM_SEEDS = (701, 702, 703)


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)


def mark(tag, phase, **extra):
    row = dict(
        time=datetime.now().astimezone().isoformat(timespec='seconds'),
        pid=os.getpid(),
        phase=phase,
        **extra,
    )
    write(OUT / f'{tag}.json', row)
    with (OUT / 'history.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


def allowed():
    require(not any(p.exists() for p in (Path('PAUSE'), OUT / 'STOP')), 'paused by PAUSE or stage5_final/STOP')


def load_official_test():
    """Load and cryptographically verify the 3,080-row official BANKING77 test split."""
    require(TEST_CSV.is_file() and digest(TEST_CSV) == TEST_CSV_SHA256, 'official test.csv missing or SHA256 mismatch')
    labels_l = set(load('data/codebooks.json')['L'].keys())
    rows = []
    with TEST_CSV.open(newline='', encoding='utf-8') as f:
        for i, r in enumerate(csv.DictReader(f)):
            rows.append((i, r['text'], r['category']))
    counts = Counter(c for _, _, c in rows)
    require(len(rows) == 3080 and set(counts.keys()) == labels_l and set(counts.values()) == {40},
            'unexpected official BANKING77 test split counts')
    return rows


def frozen_test_roster():
    """
    Build the locked 54-model evaluation roster (44 x 1.7B + 10 x 0.6B), attaching each model's
    pre-fitted calib temperature T* from stage4/calibration/<run>.json BEFORE any test evaluation.
    """
    base_roster = calibration_roster()
    locked = []
    for entry in base_roster:
        tag = entry['run']
        cal_json = S4_CALIB_DIR / f'{tag}.json'
        require(cal_json.is_file(), f'missing pre-fitted calibration record {cal_json}')
        cal_meta = load(cal_json)
        t_star = float(cal_meta['temperature'])
        require(0.05 <= t_star <= 20.0, f'invalid pre-fitted temperature {t_star} for {tag}')

        d = Path(entry['folder']) / tag
        w_sha = None if entry.get('is_base') else digest(d / 'best/adapter_model.safetensors')
        require(w_sha == cal_meta['weights_sha256'], f'adapter hash changed since calibration for {tag}')

        display_run = (
            'Qwen3-1.7B' if tag == '1.7B_B_dev' else
            ('Qwen3-0.6B' if tag == '0.6B_B_dev' else tag)
        )
        locked.append(dict(
            **entry,
            display_run=display_run,
            locked_temperature=t_star,
            weights_sha256=w_sha,
        ))
    require(len(locked) == 54, f'expected 54 locked models, got {len(locked)}')
    return locked


def latency_benchmark_roster():
    """Representative models for the formal batch=1 (308 queries x 3 repeats, warmup 32) latency benchmark."""
    return [
        dict(name='1.7B_Base', size='1.7B', model=MODEL_17B, group='B', book='L', adapter=None, merge_lora=False),
        dict(name='1.7B_S_L_s101', size='1.7B', model=MODEL_17B, group='S', book='L',
             adapter='runs/1.7B_S_L_s101/best', merge_lora=False),
        dict(name='1.7B_L_L_s101', size='1.7B', model=MODEL_17B, group='L', book='L',
             adapter='runs/1.7B_L_L_s101/best', merge_lora=False),
        dict(name='1.7B_SR_R17_s101', size='1.7B', model=MODEL_17B, group='SR', book='R17',
             adapter='next_stage/runs/1.7B_SR_R17_s101/best', merge_lora=False),
        dict(name='1.7B_SR_R17_s101_merged', size='1.7B', model=MODEL_17B, group='SR_merged', book='R17',
             adapter='next_stage/runs/1.7B_SR_R17_s101/best', merge_lora=True),
        dict(name='1.7B_LKL_L_s101', size='1.7B', model=MODEL_17B, group='LKL', book='L',
             adapter='stage3/runs/1.7B_LKL_L_s101/best', merge_lora=False),
        dict(name='0.6B_Base', size='0.6B', model=MODEL_06B, group='B06', book='L', adapter=None, merge_lora=False),
        dict(name='0.6B_SR_R17_s101', size='0.6B', model=MODEL_06B, group='SR06', book='R17',
             adapter=str(RUNS06 / '0.6B_SR_R17_s101/best'), merge_lora=False),
        dict(name='0.6B_SR_R17_s101_merged', size='0.6B', model=MODEL_06B, group='SR06_merged', book='R17',
             adapter=str(RUNS06 / '0.6B_SR_R17_s101/best'), merge_lora=True),
    ]


def verify_all_prior_stages(check_weights=True):
    allowed()
    require(Path.cwd() == ROOT, f'must execute from {ROOT}')
    require(digest('results18/members.json') == PHASE1_MEMBERS_SHA, 'Phase 1 members.json modified')
    p1 = load('results18/members.json')
    for item in (
        'run.py', 'decision.py', 'adapters.py', 'audit.py', 'dev_generation.py',
        'data/train.csv', 'data/split.csv', 'data/summary.json', 'data/codebooks.json', 'data/pilot.json',
    ):
        require(digest(item) == p1[item], f'Phase 1 protected file modified: {item}')
    p2 = load('next_stage/members.json')
    for item in ('next_stage/verified_train.json', 'next_stage/report/verified.json'):
        require(digest(item) == p2[item], f'Phase 2 protected file modified: {item}')
    s3 = load('stage3/members.json')
    for item in ('stage3/verified_train.json', 'stage3/report/verified.json'):
        require(digest(item) == s3[item], f'Stage 3 protected file modified: {item}')
    s4 = load('stage4/members.json')
    for item in ('stage4/report/verified.json', 'stage4/report/calibration_all.json'):
        require(digest(item) == s4[item], f'Stage 4 protected file modified: {item}')
    require(not Path('data/test.csv').exists(), 'data/test.csv must remain absent from protected data/ directory')
    load_official_test()
    if check_weights:
        import launch
        launch.event = lambda *a, **kw: None
        launch.verify(Path(MODEL_06B))
        launch.verify(Path(MODEL_17B))
    require(shutil.disk_usage('.').free > 10 * 1024**3, 'less than 10 GiB free space on data disk')
