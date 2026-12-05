"""Run only inside the one owner-manual C4 head/tail notebook."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--packet',required=True);p.add_argument('--grant',required=True)
    p.add_argument('--phase',choices=['head','tail'],required=True)
    p.add_argument('--start',type=float,required=True);p.add_argument('--notebook-pid',type=int,required=True)
    a=p.parse_args()
    from pollux.quality_recovery.c4.controller import run
    result=run(a.packet,a.grant,a.phase,started=a.start,notebook_pid=a.notebook_pid)
    print(json.dumps(result,ensure_ascii=True),flush=True)
    raise SystemExit(1 if result['error'] else 0)
