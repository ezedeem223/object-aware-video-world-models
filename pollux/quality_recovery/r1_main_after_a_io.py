"""Additive post-A preparation IO. Importing this module performs no experiment."""
from __future__ import annotations
import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.cache/quality_recovery/r1_main_after_a_20261122_v34_pregrant'
PILOT=ROOT/'.cache/quality_recovery/r1_main_20261122_a_pilot01'
OLDPREP=ROOT/'.cache/quality_recovery/r1_main_20261122_a_pilot01_preparation'
V32=ROOT/'.cache/quality_recovery/r1_main_20261122_v32_pregrant/prepared'
INPUT=ROOT/'docs/reference/Pollux_R1_POST_REGIME_A_COMPLETE_R1_EXECUTION_OUTLINE_v3.4_INDEPENDENT_SCIENTIFIC_FINAL.md'
INPUT_SHA='281615d72f30daebda277a958d5d693d5198c8ee0b83a0ec4998e77230240fe2'
MEMORY=2*1024**3
PREP_DISK=512*1024**2
PREP_SECONDS=900

def require(ok,why):
    if not ok:raise ValueError('Post-A R1: '+why)
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def fp(path):
    with Path(path).open('rb') as f:return {'sha256':hashlib.file_digest(f,'sha256').hexdigest(),'bytes':os.fstat(f.fileno()).st_size}
def record(path):return {'path':Path(path).resolve().relative_to(ROOT).as_posix(),**fp(path)}
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def sha(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def write(path,value):
    path=Path(path);require(path.resolve().is_relative_to(BASE.resolve()),'Additive preparation namespace only')
    payload=(value if isinstance(value,str) else json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    require(not path.exists(),'Preserve existing '+str(path))
    require(sum(p.stat().st_size for p in BASE.rglob('*') if p.is_file())+len(payload)<=PREP_DISK,'Preparation private output ceiling')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
def csvwrite(path,rows):
    import csv,io
    require(bool(rows),'Nonempty CSV')
    stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    write(path,stream.getvalue())

def pregrant_guard(*,diagnostic=False):
    """ROM/ML always denied; diagnostic permits only the four exposed TRAIN NPZs."""
    allowed={str((ROOT/r['arrays']['path']).resolve()) for r in read(PILOT/'CAPTURE_RESULT.json')['sources']} if diagnostic else set()
    blocked={'ale_py','torch','tensorflow','jax','cupy','kaggle','ocatari','atariari','requests','urllib3'}
    require(not blocked.intersection(sys.modules),'Forbidden modules already imported')
    class Deny(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            if fullname.split('.')[0] in blocked:raise PermissionError('Pregrant import forbidden '+fullname)
    sys.meta_path.insert(0,Deny())
    def hook(event,args):
        if event in {'socket.connect','socket.connect_ex','socket.getaddrinfo','subprocess.Popen','os.system'}:raise PermissionError('No worker network or subprocess')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2] if len(args)>2 else 0
            changing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
            if changing:require(p.is_relative_to(BASE.resolve()),'No mutation of closed/source directories');return
            require(p.suffix.lower() not in {'.bin','.rom','.a26','.pt','.pth'},'Protected ROM/checkpoints not opened in preparation')
            require(not p.name.lower().startswith('.env') and not {s.lower() for s in p.parts}&{'.aws','.codex','.agents'},'Secrets outside scope')
            if p.suffix.lower() in {'.npz','.npy'}:require(str(p) in allowed or p.is_relative_to(BASE.resolve()),'Only declared exposed pilot TRAIN numeric arrays')
    sys.addaudithook(hook)

class Deadline:
    def __init__(self,seconds):self.start=time.monotonic();self.end=self.start+seconds;self.polled=0
    def __call__(self):
        require(time.monotonic()<self.end,'Preparation stage elapsed ceiling')
        if time.monotonic()-self.polled>1:
            self.polled=time.monotonic()
            from .r1o_io import memory
            require(memory()['private_commit_bytes']<MEMORY,'2GiB preparation RAM')

