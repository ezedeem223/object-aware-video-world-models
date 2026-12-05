"""Eight clear immutable code cells, one owner-manual head or conditional tail."""
import json


def make(resources,phase,files):
    if phase not in ('head','tail'):raise ValueError('Two registered roles only')
    md=lambda text:dict(cell_type='markdown',metadata={},source=text)
    code=lambda text:dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text)
    start=f'''import os,sys,time,json,hashlib,zipfile,stat,subprocess,signal,threading,queue
from pathlib import Path,PurePosixPath
C4_STARTED=time.monotonic()
C4_NOTEBOOK_PID=os.getpid()
PHASE={phase!r}
CORES=sorted(os.sched_getaffinity(0))[:2]
if len(CORES)!=2:raise RuntimeError('Two actual CPU cores required')
os.sched_setaffinity(0,set(CORES))
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
WORK=Path('/kaggle/working/pollux_c4_20261203_r1_'+PHASE)
if WORK.exists():raise PermissionError('One fresh owner-manual activation; do not rerun cells')
WORK.mkdir()
print('C4',PHASE,'— full architecture,FP32,two T4s; no automatic retry.')
'''
    metadata=f'''def identity(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):digest.update(block)
    return dict(bytes=path.stat().st_size,sha256=digest.hexdigest())
def locate(name):
    found=list(Path('/kaggle/input').rglob(name))
    if len(found)!=1:raise PermissionError('One exact private input: '+name)
    return found[0]
def exact_json(name,want):
    path=locate(name)
    if identity(path)!=want:raise PermissionError('Private metadata identity: '+name)
    return json.loads(path.read_text('utf-8-sig'))
RESOURCE=exact_json('C4_RESOURCE.json',{files['C4_RESOURCE.json']!r})
GRANT=exact_json('C4_OWNER_GRANT.json',{files['C4_OWNER_GRANT.json']!r})
MANIFEST=exact_json('C4_MANIFEST.json',{files['C4_MANIFEST.json']!r})
if GRANT.get('status')!='GRANTED' or GRANT.get('scope')!='C4_V12_ONE_COMPLETE_HEAD_TAIL_AND_CLOSURE' or GRANT.get('packet_identity')!={files['C4_RESOURCE.json']!r}:
    raise PermissionError('Exact new C4 grant required; closed R02 authority is insufficient')
DEADLINE=C4_STARTED+RESOURCE['worker_seconds'][PHASE]
CODE=locate('C4_CODE.bin')
if identity(CODE)!={files['C4_CODE.bin']!r}:raise PermissionError('Exact frozen C4 code archive')
print('Exact packet,grant and source transport verified. No Torch or weights loaded.')
print('Native worker limit:',RESOURCE['worker_seconds'][PHASE],'seconds; notebook reservation:',RESOURCE['notebook_seconds'][PHASE],'seconds.')
print('C4_PROGRESS every15seconds shows both committed rank updates, cursor and loss. A live process alone is not training progress.')
print('A fit with no committed advance on both ranks for180seconds stops technically and is not automatically retried.')
'''
    source='''with zipfile.ZipFile(CODE) as archive:
    expected=MANIFEST['code_members'];members=archive.infolist()
    if len(members)!=len(expected) or {m.filename for m in members}!=set(expected):raise PermissionError('Exact source member set')
    for member in members:
        p=PurePosixPath(member.filename);want=expected[member.filename]
        if p.is_absolute() or '..' in p.parts or ':' in member.filename or '\\\\' in member.filename or p.as_posix()!=member.filename or member.is_dir() or stat.S_ISLNK(member.external_attr>>16) or p.name in ('.env','kaggle.json') or member.file_size!=want['bytes']:
            raise PermissionError('Only declared regular source files')
        target=WORK/Path(*p.parts)
        if target.exists() or not target.resolve().is_relative_to(WORK.resolve()):raise PermissionError('Exclusive safe source destination')
        target.parent.mkdir(parents=True,exist_ok=True)
        with archive.open(member) as src,target.open('xb') as dst:
            for block in iter(lambda:src.read(1048576),b''):
                if time.monotonic()>=DEADLINE:raise TimeoutError('Same source admission clock')
                dst.write(block)
        if identity(target)!=want:raise PermissionError('Extracted source changed')
sys.path[:0]=[str(WORK),str(WORK/'scripts')]
os.chdir(WORK)
from pollux.quality_recovery.r02.packaging import extract_exact
print('Bound code admitted; no model execution.')
'''
    inputs='''train=locate('APPROVED_TRAIN_INPUTS.bin')
if identity(train)!=RESOURCE['train_transport_identity']:raise PermissionError('Exact original approved TRAIN input version')
aux=locate('C4_INPUTS.bin')
if identity(aux)!=MANIFEST['auxiliary_archive_identity']:raise PermissionError('Exact R4/cache/source-bridge transport')
extract_exact(train,WORK,MANIFEST['train_members'],DEADLINE)
extract_exact(aux,WORK,MANIFEST['auxiliary_members'],DEADLINE)
for source,name in [('C4_RESOURCE.json',RESOURCE['packet_path']),('C4_OWNER_GRANT.json',RESOURCE['grant_path'])]:
    target=WORK/name;target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as stream:stream.write(locate(source).read_bytes())
if PHASE=='tail':
    from pollux.quality_recovery.c4.delivery import admit_head_dependency
    admit_head_dependency(RESOURCE,locate('C4_ACCEPTED_HEAD.bin'),locate('C4_HEAD_ACCEPTANCE.json'),WORK,DEADLINE)
print('Exact original TRAIN and fixed R4 admitted. Conditional head dependency:',PHASE=='tail')
'''
    execution='''command=[sys.executable,'-B','-X','utf8','-u',str(WORK/'scripts/c4_gpu.py'),
    '--packet',str(WORK/RESOURCE['packet_path']),'--grant',str(WORK/RESOURCE['grant_path']),
    '--phase',PHASE,'--start',str(C4_STARTED),'--notebook-pid',str(C4_NOTEBOOK_PID)]
process=subprocess.Popen(command,cwd=WORK,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
messages=queue.Queue(maxsize=256)
def reader():
    for line in process.stdout:messages.put(line)
    messages.put(None)
threading.Thread(target=reader,daemon=True).start()
while True:
    if time.monotonic()>=DEADLINE:
        if process.poll() is None:os.killpg(process.pid,signal.SIGKILL)
        raise TimeoutError('Complete owner-manual phase cap; parent-death guards terminate its ranks; no automatic retry')
    try:line=messages.get(timeout=.2)
    except queue.Empty:
        if process.poll() is not None:break
        continue
    if line is None:break
    print(line.rstrip(),flush=True)
return_code=process.wait()
print('Native phase exit:',return_code,';total seconds:',round(time.monotonic()-C4_STARTED,3))
'''
    outcome='''ROOT_RESULT=WORK/RESOURCE['output_root']
receipt=WORK/('C4_'+PHASE.upper()+'_EXPORT_RECEIPT.json')
if receipt.is_file():
    actual=json.loads(receipt.read_text('utf-8'));print('Actual outcome:',actual['status'])
    print('Whole worker seconds:',actual['whole_worker_seconds'],'/',actual['cap'])
else:print('No complete export receipt; preserve actual output and do not restart.')
if PHASE=='head':
    print('Tail remains conditional on sealed4096 head,real provider/source readback and owner-side acceptance.')
else:
    decision=ROOT_RESULT/'C4_scored/C4_SCIENTIFIC_QUALIFICATION.json'
    if decision.is_file():
        value=json.loads(decision.read_text('utf-8'));print('Original A8 tier:',value['original_A8_tier'])
        print('Predictive:',value['original_predictive_pass'],';action:',value['original_action_pass'])
        print('Presentation default:',value['default_presentation_model'])
    print('Independent saved verification,actual image review and final local delivery still pending.')
'''
    evidence='''print('R4 remains frozen and qualified. C4 starts from exact C3 final weights with new empty AdamW,8192 fixed updates and unchanged R4.')
print('Only exposed TRAIN feasibility. No DEV/FINAL,ROM,new source,further candidate or publication.')
print('No saved playback is described as human interactive play. The sole final demo exercises the actual scripted step/reset API.')
print('Both T4 allocations count during single-device evaluation as well as two-rank training.')
'''
    exported='''from IPython.display import FileLink,display
for suffix in ('OUTPUT_BUNDLE.zip','EXPORT_RECEIPT.json'):
    path=WORK/('C4_'+PHASE.upper()+'_'+suffix)
    if path.is_file():display(FileLink(str(path)))
print('Preserve these private actual artifacts. Do not repeat Save & Run All or launch the other role without its verified dependency.')
'''
    blocks=[('1. Begin the one approved '+phase+' activation',start),
        ('2. Verify exact authority and private identities',metadata),
        ('3. Verify and extract the frozen source',source),
        ('4. Admit unchanged TRAIN,R4 and the conditional head',inputs),
        ('5. Execute the bounded native '+phase+' route',execution),
        ('6. Inspect actual terminal and scientific status',outcome),
        ('7. Keep the evidence and interpretation boundaries',evidence),
        ('8. Retrieve the sealed private output',exported)]
    cells=[md('# Pollux C4 — '+phase+'\n\nSelect **GPU T4 ×2**,Internet **OFF**,then **Save & Run All once** when this exact role is enabled. Full FP32 architecture and original A8 thresholds. The tail is a conditional scheduled continuation of the head,not a retry.\n')]
    for title,text in blocks:
        compile(text,'C4 '+title,'exec',dont_inherit=True)
        cells.extend([md('## '+title+'\n'),code(text)])
    return dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'),
        language_info=dict(name='python')),cells=cells)

