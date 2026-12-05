"""New public code/security checks only; no rerun of closed source admission.

This script does not import Torch, decode arrays, start processes, call a
provider, create private transport or authorize the prepared C4 main route.
"""
import ast
from datetime import datetime,timezone
import importlib.util
import io
from pathlib import Path
import sys
import time
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from pollux.quality_recovery.c3.contract import fp,read,write
from scripts.c3_freeze import source_closure


def code_files():
    seeds=list((ROOT/'pollux/quality_recovery/c4').glob('*.py'))
    seeds+=list((ROOT/'scripts').glob('c4_*.py'))
    seeds+=list((ROOT/'tests').glob('test_c4_*.py'))
    return source_closure(seeds)


def run():
    started=time.monotonic()
    prep=ROOT/'.cache/quality_recovery/c4_20261203_r1/preparation'
    old=list(prep.glob('PUBLIC_COMPLETE_ROUTE_SOFTWARE_*.json'))
    target=prep/f'PUBLIC_COMPLETE_ROUTE_SOFTWARE_{len(old)+1:02d}.json'
    def no_private_or_runtime(event,values):
        if event=='import' and values[0].split('.')[0] in ('torch','kaggle','requests'):
            raise PermissionError('Public software preparation cannot import neural/provider runtime')
        if event in ('socket.connect','socket.getaddrinfo','subprocess.Popen'):
            raise PermissionError('Public software fixture has no network or child execution')
        if event=='open' and values and not isinstance(values[0],int):
            name=str(values[0]).lower()
            if name.endswith(('.npy','.npz','.pt','.pth')):
                raise PermissionError('Public software fixture never opens source arrays or weights')
    sys.addaudithook(no_private_or_runtime)
    files=code_files()
    for p in files:
        compile(p.read_text('utf-8-sig'),p.as_posix(),'exec',dont_inherit=True)
    spec=importlib.util.spec_from_file_location('c4_main_route_public',ROOT/'tests/test_c4_main_route.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(module))
    receipt=dict(status='C4_COMPLETE_NON_NEURAL_SOFTWARE_CHECKS_PASS' if result.wasSuccessful() else 'FAIL',
        UTC=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-started,
        actual_new_public_tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        compiled_source_files=len(files),checked_file_identities={p.relative_to(ROOT).as_posix():fp(p) for p in files},
        new_model_calls=0,source_array_reads=0,weight_loads=0,autograd_calls=0,
        GPU_starts=0,provider_calls=0,numerical_torch_validation='NOT_RUN_REQUIRES_MAIN_RESOURCE_GRANT',
        unchanged_source_55_tests='Earlier measured receipt reused; not rerun',
        test_output=stream.getvalue())
    write(target,receipt)
    print(stream.getvalue())
    print(receipt['status'],target.relative_to(ROOT),receipt['seconds'])
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':raise SystemExit(run())
