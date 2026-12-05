"""R0 saved-evidence diagnosis. Importing this package constructs no ML runtime."""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = 'r0_20261121_r1'
PUBLIC = ROOT/'results/quality_recovery'/RUN_ID
PRIVATE = ROOT/'.cache/quality_recovery'/RUN_ID
REPORTS = ROOT/'reports/quality_recovery'


def require(ok, message):
    if not ok: raise ValueError('R0: '+message)


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def fp(path): return {'sha256':sha(path),'bytes':Path(path).stat().st_size}
def rel(path): return Path(path).resolve().relative_to(ROOT).as_posix()
def record(path): return {'path':rel(path),**fp(path)}
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def write_once(path,value):
    path=Path(path)
    if path.exists():require(read(path)==value,'Changed completed evidence: '+rel(path));return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('xb') as stream:
        stream.write((json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8'))
        stream.flush();os.fsync(stream.fileno())
    tmp.rename(path)


def text_once(path,value):
    path=Path(path);payload=value.encode('utf-8')
    if path.exists():require(path.read_bytes()==payload,'Changed completed text: '+rel(path));return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())


def check_protected():
    baseline=read(PRIVATE/'protected_baseline.json')
    for name,expected in baseline['files'].items():require(fp(ROOT/name)==expected,'Historical/local file changed: '+name)
    for name,expected in baseline['sealed_private'].items():require(fp(ROOT/name)==expected,'Historical private evidence changed: '+name)
    return {'public_and_source_files':len(baseline['files']),'sealed_private_files':len(baseline['sealed_private'])}


def deny_native_imports():
    import importlib.abc,sys
    banned={'torch','ale_py','gymnasium','kaggle','ocatari','atariari'}
    require(not banned.intersection(sys.modules),'Native runtime already imported before R0 guard')
    class SavedEvidenceOnly(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            if fullname.split('.')[0] in banned:raise PermissionError('R0 saved-evidence work forbids native imports: '+fullname)
    sys.meta_path.insert(0,SavedEvidenceOnly())
