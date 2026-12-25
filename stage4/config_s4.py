"""Configuration, checkpoint registry, and prior-stage integrity verification for Stage 4."""
from datetime import datetime
from pathlib import Path
import hashlib, json, os, shutil

ROOT = Path('/root/autodl-tmp/banking77')
OUT = Path('stage4')
INPUTS = OUT / 'inputs'
RUNS06 = OUT / 'runs_06b'
LOGS = OUT / 'logs'
DEV06_DIR = OUT / 'banking_dev_06b'
CALIB_DIR = OUT / 'calibration'
COLLAB_DIR = OUT / 'collaboration'
AGENT_DIR = OUT / 'agent_tools'
RAG_DIR = OUT / 'rag_sufficiency'
BOOLQ06_DIR = OUT / 'boolq_06b'
MMLU06_DIR = OUT / 'mmlu_06b'
REPORT_DIR = OUT / 'report'
ARCHIVE = OUT / 'BANKING77-Stage4-Scale-Calib-Apps.zip'

MODEL_17B = 'models/Qwen3-1.7B'
MODEL_06B = 'models/Qwen3-0.6B'
SEEDS = (101, 102, 103)
MAP_NUM = {101: 17, 102: 29, 103: 43}

PHASE1_MEMBERS_SHA = '9d1f70547ef0ccd58e8fd349808652ad71c60c1f6de14843761562d20f8a2b9f'
STAGE3_ARCHIVE_SHA = '8e527bd84bb55918e63feb07b3bdc6e9f69039fb7ff58d0bcbf7bb49c9a0a76d'
SHUTDOWN_BIN = Path('/usr/bin/shutdown')
SHUTDOWN_SHA = '0358e83eeeaf542aa98f64ba9e339c91df46f1e025892d52dba159f4fb1cf027'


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
    require(not any(p.exists() for p in (Path('PAUSE'), OUT / 'STOP')), 'paused by PAUSE or stage4/STOP')


def specs_06b():
    """Nine paired Qwen3-0.6B training runs (S, L, SR x seeds 101, 102, 103)."""
    rows = []
    for seed in SEEDS:
        rnum = MAP_NUM[seed]
        rows.append(dict(run=f'0.6B_S_L_s{seed}', size='0.6B', model=MODEL_06B, group='S',
                         seed=seed, book='L', objective='SFT', folder=str(RUNS06)))
        rows.append(dict(run=f'0.6B_L_L_s{seed}', size='0.6B', model=MODEL_06B, group='L',
                         seed=seed, book='L', objective='Tree', folder=str(RUNS06)))
        rows.append(dict(run=f'0.6B_SR_R{rnum}_s{seed}', size='0.6B', model=MODEL_06B, group='SR',
                         seed=seed, book=f'R{rnum}', objective='SFT', folder=str(RUNS06)))
    return rows


def calibration_roster():
    """All core 1.7B and 0.6B models to fit temperature scaling on the 770-example calib split."""
    roster = [
        dict(run='1.7B_B_dev', size='1.7B', model=MODEL_17B, group='B', seed=None, book='L',
             folder='runs', is_base=True, dev_jsonl='runs/1.7B_B_dev/dev.jsonl'),
    ]
    # Phase 1 groups (runs/)
    for g, b_prefix in [('S', 'L'), ('L', 'L'), ('R', 'R'), ('C', 'C'), ('D', 'D'), ('SC', 'C')]:
        for seed in SEEDS:
            book = 'L' if b_prefix == 'L' else f'{b_prefix}{MAP_NUM[seed]}'
            tag = f'1.7B_{g}_{book}_s{seed}'
            roster.append(dict(run=tag, size='1.7B', model=MODEL_17B, group=g, seed=seed, book=book,
                               folder='runs', is_base=False))
    # Phase 2 core groups (next_stage/runs/)
    for g, b_prefix in [('SR', 'R'), ('SD', 'D'), ('HL75', 'L'), ('HC25', 'C'), ('S2', 'L')]:
        for seed in SEEDS:
            book = 'L' if b_prefix == 'L' else f'{b_prefix}{MAP_NUM[seed]}'
            tag = f'1.7B_{g}_{book}_s{seed}'
            roster.append(dict(run=tag, size='1.7B', model=MODEL_17B, group=g, seed=seed, book=book,
                               folder='next_stage/runs', is_base=False))
    # Phase 3 groups (stage3/runs/)
    for g in ('LKL', 'LHN', 'LRN'):
        for seed in SEEDS:
            tag = f'1.7B_{g}_L_s{seed}'
            roster.append(dict(run=tag, size='1.7B', model=MODEL_17B, group=g, seed=seed, book='L',
                               folder='stage3/runs', is_base=False))
    roster.append(dict(run='1.7B_LP_L_s101', size='1.7B', model=MODEL_17B, group='LP', seed=101, book='L',
                       folder='stage3/runs', is_base=False))

    # Stage 4 0.6B models
    roster.append(dict(run='0.6B_B_dev', size='0.6B', model=MODEL_06B, group='B', seed=None, book='L',
                       folder=str(RUNS06), is_base=True, dev_jsonl=str(RUNS06 / '0.6B_B_dev/dev.jsonl')))
    for r in specs_06b():
        roster.append(dict(**r, is_base=False))
    return roster


def app_eval_roster():
    """Models evaluated on Agent Tool Selection and RAG Evidence Sufficiency (13 x 1.7B + 4 x 0.6B = 17 models)."""
    roster = [
        dict(run='Qwen3-1.7B', size='1.7B', model=MODEL_17B, group='B', seed=None, book=None, adapter=None),
    ]
    for seed in SEEDS:
        rnum = MAP_NUM[seed]
        roster.append(dict(run=f'1.7B_S_L_s{seed}', size='1.7B', model=MODEL_17B, group='S', seed=seed, book='L',
                           adapter=f'runs/1.7B_S_L_s{seed}/best'))
        roster.append(dict(run=f'1.7B_L_L_s{seed}', size='1.7B', model=MODEL_17B, group='L', seed=seed, book='L',
                           adapter=f'runs/1.7B_L_L_s{seed}/best'))
        roster.append(dict(run=f'1.7B_SR_R{rnum}_s{seed}', size='1.7B', model=MODEL_17B, group='SR', seed=seed, book=f'R{rnum}',
                           adapter=f'next_stage/runs/1.7B_SR_R{rnum}_s{seed}/best'))
        roster.append(dict(run=f'1.7B_LKL_L_s{seed}', size='1.7B', model=MODEL_17B, group='LKL', seed=seed, book='L',
                           adapter=f'stage3/runs/1.7B_LKL_L_s{seed}/best'))
    roster.append(dict(run='Qwen3-0.6B', size='0.6B', model=MODEL_06B, group='B06', seed=None, book=None, adapter=None))
    for seed in SEEDS:
        rnum = MAP_NUM[seed]
        roster.append(dict(run=f'0.6B_SR_R{rnum}_s{seed}', size='0.6B', model=MODEL_06B, group='SR06', seed=seed, book=f'R{rnum}',
                           adapter=str(RUNS06 / f'0.6B_SR_R{rnum}_s{seed}/best')))
    return roster


def verify_prior_integrity(check_06b=True):
    allowed()
    require(Path.cwd() == ROOT, f'must run from {ROOT}')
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
    require(not Path('data/test.csv').exists(), 'official BANKING77 test.csv must remain sealed')
    if check_06b:
        import launch
        launch.event = lambda *a, **kw: None
        launch.verify(Path(MODEL_06B))
        launch.verify(Path(MODEL_17B))
    require(shutil.disk_usage('.').free > 10 * 1024**3, 'less than 10 GiB free disk space')
