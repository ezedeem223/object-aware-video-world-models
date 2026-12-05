"""Allowlisted help only, with no neural/runtime/provider imports or calls."""
from pathlib import Path
import argparse
import runpy
import sys

ROOT=Path(__file__).resolve().parents[1]
ALLOWED={'scripts/c4_worker.py','scripts/c4_gpu.py','scripts/run_c0_training_evaluation.py'}


def guard(event,args):
    if event=='import' and args[0].split('.')[0] in {
        'torch','numpy','ale_py','gymnasium','kaggle','requests','urllib3'}:
        raise PermissionError('Help must stop before runtime/data imports')
    if event.startswith('socket.') or event in ('subprocess.Popen','os.system'):
        raise PermissionError('Help has no network or spawned commands')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('entry',choices=sorted(ALLOWED))
    a=p.parse_args()
    sys.addaudithook(guard)
    sys.argv=[str(ROOT/a.entry),'--help']
    runpy.run_path(str(ROOT/a.entry),run_name='__main__')
