"""Configuration, integrity checks, and experiment specifications for Stage 3 (Qwen3-1.7B)."""
from pathlib import Path
from datetime import datetime
import csv, hashlib, json, os, shutil

ROOT = Path('/root/autodl-tmp/banking77')
OUT = Path('stage3')
INPUTS = OUT / 'inputs'
RUNS = OUT / 'runs'
LOGS = OUT / 'logs'
DEV_DIR = OUT / 'banking_dev'
PERM_DIR = OUT / 'permutations'
BOOLQ_DIR = OUT / 'boolq'
MMLU_DIR = OUT / 'mmlu'
REPORT_DIR = OUT / 'report'
ARCHIVE = OUT / 'BANKING77-Stage3-1.7B.zip'

MODEL = 'models/Qwen3-1.7B'
SEEDS = (101, 102, 103)
PERM_SEEDS = (701, 702, 703)
NEG_WEIGHT = 0.2
KL_WEIGHT = 0.1
MACRO_F1_MAX_DROP = 0.005  # 0.5 percentage points

PHASE1_MEMBERS_SHA = '9d1f70547ef0ccd58e8fd349808652ad71c60c1f6de14843761562d20f8a2b9f'
MMLU_JSONL_SHA = '6b16bb40f891984040514cfed326624283c4549609fbe5dd20bab2b8fc2eaf0d'
MMLU_PARQUET_SHA = '66cdf0b090ccb657d18d13cd81e31fdc55c3467da9642ffb178653268a97c8ef'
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
    require(not any(p.exists() for p in (Path('PAUSE'), OUT / 'STOP')), 'paused by PAUSE or stage3/STOP')


def make_spec(group, seed):
    require(seed in SEEDS, f'unexpected seed {seed}')
    specs = {
        'LP': dict(
            run=f'1.7B_LP_L_s{seed}',
            group='LP',
            seed=seed,
            book='L',
            objective='TreeOrderPerturb',
            order_perturb=True,
            neg_kind=None,
            neg_weight=0.0,
            kl_weight=0.0,
        ),
        'LRN': dict(
            run=f'1.7B_LRN_L_s{seed}',
            group='LRN',
            seed=seed,
            book='L',
            objective='TreeRandomNeg',
            order_perturb=False,
            neg_kind='control',
            neg_weight=NEG_WEIGHT,
            kl_weight=0.0,
        ),
        'LHN': dict(
            run=f'1.7B_LHN_L_s{seed}',
            group='LHN',
            seed=seed,
            book='L',
            objective='TreeHardNeg',
            order_perturb=False,
            neg_kind='hard',
            neg_weight=NEG_WEIGHT,
            kl_weight=0.0,
        ),
        'LKL': dict(
            run=f'1.7B_LKL_L_s{seed}',
            group='LKL',
            seed=seed,
            book='L',
            objective='TreeKL',
            order_perturb=False,
            neg_kind=None,
            neg_weight=0.0,
            kl_weight=KL_WEIGHT,
        ),
    }
    require(group in specs, f'unknown group {group}')
    return specs[group]


def seed101_specs():
    return [make_spec(g, 101) for g in ('LP', 'LRN', 'LHN', 'LKL')]


def load_negative_pairs(codebooks_path=Path('data/codebooks.json'), pairs_path=INPUTS / 'negative_pairs.csv'):
    book_l = load(codebooks_path)['L']
    require(len(book_l) == 77, 'expected 77 classes in codebook L')
    hard_by_code = {}
    ctrl_by_code = {}
    rows = []
    with Path(pairs_path).open(newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            gc_str = r['gold_code'].strip()
            hc_str = r['hard_code'].strip()
            cc_str = r['control_code'].strip()
            require(len(gc_str) == 2 and len(hc_str) == 2 and len(cc_str) == 2, f'non-2-digit code in {r}')
            gl, hl, cl = r['gold_label'].strip(), r['hard_label'].strip(), r['control_label'].strip()
            require(book_l.get(gl) == gc_str, f'gold code mismatch for {gl}')
            require(book_l.get(hl) == hc_str, f'hard code mismatch for {hl}')
            require(book_l.get(cl) == cc_str, f'control code mismatch for {cl}')
            gc, hc, cc = int(gc_str), int(hc_str), int(cc_str)
            require(len({gc, hc, cc}) == 3, f'duplicate positive/negative code in {r}')
            require(hc // 10 == cc // 10, f'hard and control negative must share tens branch in {r}')
            require(gc not in hard_by_code, f'duplicate gold_code {gc_str}')
            hard_by_code[gc] = hc
            ctrl_by_code[gc] = cc
            rows.append(dict(gold_code=gc, gold_label=gl, hard_code=hc, hard_label=hl, control_code=cc, control_label=cl))
    require(sorted(hard_by_code) == list(range(77)), 'negative_pairs.csv must cover all 77 codes 00..76')
    hard_vec = [hard_by_code[i] for i in range(77)]
    ctrl_vec = [ctrl_by_code[i] for i in range(77)]
    return dict(hard=hard_vec, control=ctrl_vec, rows=rows, sha256=digest(pairs_path))


def verify_prior_integrity():
    allowed()
    require(Path.cwd() == ROOT, f'must run from {ROOT}, got {Path.cwd()}')
    require(digest('results18/members.json') == PHASE1_MEMBERS_SHA, 'results18/members.json hash changed')
    p1 = load('results18/members.json')
    for item in (
        'run.py', 'decision.py', 'adapters.py', 'audit.py', 'dev_generation.py',
        'data/train.csv', 'data/split.csv', 'data/summary.json', 'data/codebooks.json', 'data/pilot.json',
    ):
        require(digest(item) == p1[item], f'Phase 1 protected file changed: {item}')
    p2_mp = Path('next_stage/members.json')
    require(p2_mp.is_file(), 'missing next_stage/members.json')
    p2 = load(p2_mp)
    for item in (
        'next_stage/verified_train.json',
        'next_stage/report/verified.json',
        'next_stage/boolq/protocol.json',
    ):
        require(digest(item) == p2[item], f'Phase 2 protected file changed: {item}')
    for seed in SEEDS:
        for p in (
            Path(f'runs/1.7B_L_L_s{seed}/best/adapter_model.safetensors'),
            Path(f'runs/1.7B_S_L_s{seed}/best/adapter_model.safetensors'),
            Path(f'next_stage/runs/1.7B_SR_R{ {101:17,102:29,103:43}[seed] }_s{seed}/best/adapter_model.safetensors'),
        ):
            require(p.is_file() and p.stat().st_size > 0, f'missing baseline adapter {p}')
    # Verify MMLU inputs
    mmlu_meta = load(INPUTS / 'mmlu_source.json')
    require(mmlu_meta['parquet_sha256'] == MMLU_PARQUET_SHA and mmlu_meta['jsonl_sha256'] == MMLU_JSONL_SHA, 'MMLU metadata mismatch')
    import gzip
    raw_mmlu = gzip.decompress((INPUTS / 'mmlu_validation.jsonl.gz').read_bytes())
    require(hashlib.sha256(raw_mmlu).hexdigest() == MMLU_JSONL_SHA, 'MMLU jsonl.gz content corrupted')
    load_negative_pairs()
    # Confirm no test split file exists or is touched
    require(not Path('data/test.csv').exists(), 'test.csv should remain sealed')
    require(shutil.disk_usage('.').free > 10 * 1024**3, 'less than 10 GiB free on data disk')
