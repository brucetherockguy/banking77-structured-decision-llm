"""One-time continuation of the same checked finalizer, after the FP32 review."""
import time, json, csv, traceback
from pathlib import Path
import finalize as f
import verify as v
if __name__=='__main__':
    f.bound()
    for path,h in {'sensitivity.py':'97288946691bb70945a2e7353463e29b5daa37638f51d877c0be05e15f786614',
                   'finalize.py':'fe800a076739a9085427ef5e42ca037c088b9a3200b31bc7d61aff561d9ef2c9',
                   'diagnostic.py':'0ec9adfa9f50c9f9067481236fe3565a31da7ee6292f5dc758a266fdb8153e7f',
                   'resume_batch.py':'2be6f8d9878c9b19619fd25bec167b3506e49100d7ca9c6ca2a61c1d59a7b493'}.items():
        v.req(v.sha(v.HERE/path)==h,'wrong script version')
    v.req(not v.ARCHIVE.exists() and not (v.HERE/'shutdown.request').exists(),'already archived')
    if __import__('sys').argv[1:]==['preview']:
        print('Preflight OK. Wait for 19 numerical checks, independent validation, archive, then original AutoDL idle shutdown procedure.')
        print(v.read(f.FLAG))
        print('Progress:',(v.REPORT/'fp32_checks.csv').read_text().splitlines()[-2:])
    elif __import__('sys').argv[1:]==['continue']:
        with (v.HERE/'after_probe.lock').open('x') as lock:
            try:
                while v.read(f.FLAG)['stage']=='numerical_audit':
                    v.req(time.time()-(v.HERE/'sensitivity.log').stat().st_mtime<600,'stalled FP32 run')
                    time.sleep(3)
                v.req(v.read(f.FLAG)['stage']=='numerics_verified','no completed diagnostic')
                with (v.REPORT/'fp32_checks.csv').open(encoding='utf-8-sig') as h:
                    rows=list(csv.DictReader(h))
                v.req(len(rows)==19 and [r['run'] for r in rows]==[t['run'] for t in v.read(v.D/'manifest.json')['runs']],'wrong sensitivity checks')
                v.req((v.REPORT/'精度复核.md').is_file() and v.read(v.D/'state.json')['phase']=='predictions_complete','incomplete results')
                f.finalize()
            except BaseException as e:
                f.log('stopped',reason=str(e)[:260])
                traceback.print_exc()
                raise
