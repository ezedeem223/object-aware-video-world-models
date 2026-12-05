"""Existing finite Windows supervisor, one separately granted retained C0."""
import argparse
import csv
import hashlib
import inspect
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pollux.quality_recovery.exploratory import c0_main_common as c
from pollux.quality_recovery.exploratory.c0_contracts import require


def recorded_updates():
    maximum=0
    for stage in ('train_first','train_second'):
        path=c.STUDY/(stage+'_TRACE.csv')
        if path.exists():
            with path.open(encoding='utf-8',newline='') as f:
                for r in csv.DictReader(f):
                    try:maximum=max(maximum,int(r['update']))
                    except (ValueError,TypeError):pass
    return maximum


def worker(stage):
    p=c.grant()
    from pollux.quality_recovery.r1_main40_cold_v13_runtime import observer
    token=os.environ.get('POLLUX_STAGE1_TOKEN','');a=c.read(c.STUDY/(stage+'_ADMISSION.json'))
    require(token and hashlib.sha256(token.encode()).hexdigest()==a['token_sha'],'Authenticated exact retained C0 worker')
    c.output(c.STUDY/(stage+'_IDENTITY.json'),dict(pid=os.getpid(),creation=observer.creation(),stage=stage,token_sha=a['token_sha']))
    c.io_guard(p,stage)
    try:
        start=c.read(c.STUDY/'GLOBAL_START.json')['monotonic']
        if stage=='reference':
            from pollux.quality_recovery.exploratory.c0_main_reference import run
            run(p,start)
        elif stage.startswith('train_'):
            from pollux.quality_recovery.exploratory.c0_main_train import run
            run(p,start,stage)
        elif stage=='evaluate':
            from pollux.quality_recovery.exploratory.c0_main_evaluate import evaluate
            evaluate(p,start)
        else:
            from pollux.quality_recovery.exploratory.c0_main_verify import verify
            verify(p,start)
    except BaseException as error:
        c.output(c.STUDY/(stage+'_FAILURE.json'),dict(exception=repr(error),traceback=traceback.format_exc()));raise


def compiled_controller():
    import run_stage1_representation_preflight as frozen
    source=inspect.getsource(frozen.execute)
    replacements={"'owner_decisions/EX_B1_P.json'":"'owner_decisions/EX_C_E.json'",
        "for stage in ('audit','fitpilot','verify'):":"for stage in ('reference','train_first','train_second','evaluate','verify'):",
        "'PREFLIGHT_DECISION.json'":"'C0_DECISION.json'",
        'retained_representation_updates=0,new_C0_C1_updates=0':'retained_representation_updates=0,new_C0_C1_updates=recorded_updates(),retained_update_count_is_persisted_lower_bound=(status==\'ABORT_INTEGRITY_OR_CAP\')'}
    for old,new in replacements.items():require(source.count(old)==1,'Exact existing controller adapter '+old);source=source.replace(old,new)
    namespace={**frozen.__dict__,'ROOT':ROOT,'PREP':c.PREP,'STUDY':c.STUDY,'grant':c.grant,'read':c.read,'output':c.output,'fp':c.fp,
        'recorded_updates':recorded_updates,'__file__':__file__}
    exec(compile(source,__file__+'::existing_controller','exec'),namespace,namespace)
    return namespace['execute']


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');parser.add_argument('--worker',choices=['reference','train_first','train_second','evaluate','verify']);a=parser.parse_args()
    if a.worker:worker(a.worker)
    elif a.execute:compiled_controller()()
    else:parser.error('Exact EX-C/E grant required; EX-B2 did not authorize retained updates')
