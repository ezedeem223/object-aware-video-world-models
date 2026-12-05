"""P-S7 saved-only scope constants and exclusive evidence IO; no science on import."""
from pathlib import Path
import csv
import hashlib
import io
import json
import os

ROOT=Path(__file__).resolve().parents[2]
PREP=ROOT/'.cache/quality_recovery/r1_v21_20261122_r1_preparation'
RUN=ROOT/'.cache/quality_recovery/ps7_20261122_r1'
OLD=ROOT/'.cache/quality_recovery/pq1_e1v2_20261122_r2'
ARMS=('UP','DOWN','NOOP')
PAIRS=(('UP','DOWN'),('UP','NOOP'),('DOWN','NOOP'))
MEMORY_CAP=2*1024**3
DISK_CAP=256*1024**2
WALL_CAP=240
PROPOSAL=PREP/'PS7_EXECUTABLE_OWNER_PROPOSAL.json'
GRANT=PREP/'PS7_RESOURCE_AUTHORIZATION.json'


def require(ok,reason):
    if not ok:raise ValueError('P-S7: '+reason)


def fp(path):
    with Path(path).open('rb') as handle:return {'sha256':hashlib.file_digest(handle,'sha256').hexdigest(),'bytes':os.fstat(handle.fileno()).st_size}


def record(path):return {'path':Path(path).resolve().relative_to(ROOT).as_posix(),**fp(path)}
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def sha_json(value):return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()
def array_sha(value):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def bytes_used():return sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file()) if RUN.exists() else 0


def write_text(path,value):
    path=Path(path);resolved=path.resolve()
    require(resolved.is_relative_to(PREP.resolve()) or resolved.is_relative_to(RUN.resolve()),'Write outside additive stage prefixes')
    payload=value.encode('utf-8')
    if path.exists():require(path.read_bytes()==payload,'Never overwrite completed evidence: '+path.name);return
    if resolved.is_relative_to(RUN.resolve()):require(bytes_used()+len(payload)<=DISK_CAP,'256MiB private output cap')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as handle:handle.write(payload)


def write(path,value):write_text(path,json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def write_lines(path,values):write_text(path,''.join(canonical(row)+'\n' for row in values))


def write_csv(path,rows,columns):
    out=io.StringIO(newline='');writer=csv.DictWriter(out,fieldnames=columns,extrasaction='raise');writer.writeheader()
    for row in rows:
        writer.writerow({k:canonical(row[k]) if isinstance(row.get(k),(dict,list,tuple)) else
            'NOT_MEASURED' if row.get(k) is None else row.get(k,'NOT_RECORDED') for k in columns})
    write_text(path,out.getvalue())


def table(headers,rows):
    def cell(v):return str(v).replace('|','/').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(cell(v) for v in row)+' |' for row in rows])+'\n'


def granted():
    if not GRANT.exists() or not PROPOSAL.exists() or (RUN/'PS7_FINAL_SEAL.json').exists() or (PREP/'PS7_RESOURCE_AUTHORITY_CLOSED.json').exists():return False
    g=read(GRANT)
    return (g.get('status')=='AUTHORIZED_ONE_PS7_SAVED_ONLY_CAMPAIGN' and g.get('proposal')==record(PROPOSAL) and
        g.get('CPU_active_cumulative_seconds')==WALL_CAP and g.get('CPU_logical_affinity')==1 and
        g.get('process_memory_bytes')==MEMORY_CAP and g.get('private_output_bytes')==DISK_CAP and
        g.get('technical_retries')==0 and g.get('native_ROM_model_codec_GPU_DEV_FINAL_calls')==0 and
        bool(g.get('owner_answer')) and hashlib.sha256(g['owner_answer'].encode('utf-8')).hexdigest()==g.get('owner_answer_UTF8_SHA256'))


def require_grant():require(granted(),'Fresh exact P-S7 grant absent/closed; prior112s and all native grants are closed')


