"""Additive terminal-resource correction; old scientific modules stay immutable."""
from __future__ import annotations
import importlib.abc
import sys
import time
from . import r1_main40_saved_exact_recovery_common as old
from .r1_main40_saved_exact_recovery_common import *

ROOT=old.ROOT
PREVIOUS_PREP=old.PREP
PREP=ROOT/'.cache/quality_recovery/r1_main40_saved_v12_20261124_pregrant'
ORIGINAL=old.ORIGINAL
OLDPREP=old.OLDPREP
RUN=ROOT/'.cache/quality_recovery/r1_main40_saved_review_20261124_r1'
RESERVE=64*1024**2
LOG_RESERVE=3*1024**2  # three parent-owned logs, each hard-bounded to1MiB
FIELDS=old.FIELDS
require=old.require
canonical=old.canonical
sha=old.sha
read=old.read
bound_json=old.bound_json
bound_jsonl=old.bound_jsonl
fingerprint=old.fingerprint
record=old.record
verify_atomic=old.verify_atomic
approve=old.approve
virtual_address_probe=old.virtual_address_probe


def allocation_ceiling(total,*,terminal=False,reserve=RESERVE,log_reserve=LOG_RESERVE):
    require(total>reserve+log_reserve>=0 and reserve>=0 and log_reserve>=0,'Finite separate terminal/log pools inside total quota')
    return total if terminal else total-reserve-log_reserve


def atomic(path,value,*,base,ceiling=12*1024**3,terminal=False,reserve=RESERVE,log_reserve=LOG_RESERVE,fault=None):
    if terminal:
        encoded=value if isinstance(value,bytes) else (value if isinstance(value,str) else canonical(value)+'\n').encode('utf-8')
        require(len(encoded)<=1024**2,'Terminal receipt bounded to1MiB')
    return old.atomic(path,value,base=base,ceiling=allocation_ceiling(ceiling,terminal=terminal,reserve=reserve,log_reserve=log_reserve),fault=fault)


def atomic_stream(path,chunks,*,base,ceiling=12*1024**3,reserve=RESERVE,log_reserve=LOG_RESERVE,check=lambda:None,fault=None):
    return old.atomic_stream(path,chunks,base=base,ceiling=allocation_ceiling(ceiling,reserve=reserve,log_reserve=log_reserve),check=check,fault=fault)


class Budget(old.Budget):
    def check(self):
        deadline=getattr(self,'global_monotonic_deadline',None)
        if deadline is not None:require(time.monotonic()<deadline,'One monotonic whole-study ceiling')
        require(not hasattr(self,'global_deadline'),'Adjustable epoch deadline is not permitted in replacement')
        super().check()


def guard(base,*,raw_allowlist=(),cold=False,budget=None,reader=None):
    producer={'r1_main40_saved_exact_recovery_v12_primary'}
    if cold:
        require(not producer.intersection(n.rsplit('.',1)[-1] for n in sys.modules),'Independent checker cannot import replacement producer')
        class Deny(importlib.abc.MetaPathFinder):
            def find_spec(self,fullname,path=None,target=None):
                if fullname.rsplit('.',1)[-1] in producer:raise PermissionError('Replacement cold producer import blocked')
        sys.meta_path.insert(0,Deny())
    old.guard(base,raw_allowlist=raw_allowlist,cold=cold,budget=budget,reader=reader)


def dump_geometry(local,path,*,base,ceiling):
    import io
    import numpy as np
    records=[]
    for length in (21,64):
        selected=[w for w in local['windows'] if len(w['coordinates'])==length]
        values=np.stack([w['coordinates'] for w in selected]) if selected else np.empty((0,length,12),np.int16)
        buffer=io.BytesIO();np.save(buffer,values,allow_pickle=False)
        identity=atomic(path/f'coordinates{length}.npy',buffer.getvalue(),base=base,ceiling=ceiling)
        records.append({'length':length,'array':identity,'rows':[{k:v for k,v in w.items() if k!='coordinates'} for w in selected]})
    return records
