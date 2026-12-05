"""Additive saved-only recovery IO; importing performs no real-source access."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import hashlib
import importlib.abc
import json
import os
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / '.cache/quality_recovery/r1_main40_saved_exact_20261123_pregrant'
ORIGINAL = ROOT / '.cache/quality_recovery/r1_main_after_a_20261123_main01'
OLDPREP = ROOT / '.cache/quality_recovery/r1_main_after_a_20261122_v34_pregrant'
RUN = ROOT / '.cache/quality_recovery/r1_main40_saved_review_20261123_r1'
FIELDS = ('native_rgb', 'frames', 'ram', 'actions', 'rewards', 'terminated', 'truncated',
          'clock', 'ALE_frame_number', 'ALE_episode_frame_number')


def require(ok, message):
    if not ok:
        raise ValueError('MAIN40 saved exact recovery: ' + message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def sha(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def bound_json(path, identity):
    content=Path(path).read_bytes()
    require(len(content)==identity['bytes'] and hashlib.sha256(content).hexdigest()==identity['sha256'], 'Bound receipt bytes before parsing')
    return json.loads(content)


def bound_jsonl(path, identity):
    """Stream a hash-bound ledger; exhaustion is required to certify its hash."""
    digest=hashlib.sha256();size=0
    with Path(path).open('rb') as stream:
        for line in stream:
            digest.update(line);size+=len(line)
            if line.strip():yield json.loads(line)
    require(size==identity['bytes'] and digest.hexdigest()==identity['sha256'], 'Complete original ledger byte identity')


def fingerprint(path):
    path = Path(path)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'sha256': digest, 'bytes': path.stat().st_size}


def record(path):
    return {'path': Path(path).resolve().relative_to(ROOT).as_posix(), **fingerprint(path)}


def atomic(path, value, *, base, ceiling=2 * 1024**3, fault=None):
    """Exclusive new destination, same-volume temp, FlushFileBuffers via fsync.

    Tested process interruption is not a claim of certified power-loss durability.
    """
    path, base = Path(path).resolve(), Path(base).resolve()
    require(path.is_relative_to(base) and not path.exists(), 'Exclusive additive output only')
    payload = value if isinstance(value, bytes) else (value if isinstance(value, str) else canonical(value) + '\n').encode('utf-8')
    used = sum(p.stat().st_size for p in base.rglob('*') if p.is_file()) if base.exists() else 0
    require(used + len(payload) + 4096 <= ceiling, 'Private output byte cap including identity/temp metadata before write')
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending')
    with pending.open('xb') as stream:
        stream.write(payload)
        if fault == 'before_flush':
            os._exit(71)
        stream.flush()
        os.fsync(stream.fileno())
    if fault == 'after_flush':
        os._exit(72)
    # Destination absence is rechecked; the process owns an exclusive run namespace.
    require(not path.exists(), 'Do not replace an earlier scientific artifact')
    os.replace(pending, path)
    if fault == 'after_replace':
        os._exit(73)
    require(path.read_bytes() == payload, 'Atomic committed bytes readback')
    identity = record(path)
    manifest = path.with_name(path.name + '.identity.json')
    with manifest.open('x', encoding='utf-8') as stream:
        stream.write(canonical(identity) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    require(read(manifest) == identity, 'Artifact identity manifest readback')
    return identity


def verify_atomic(path):
    path = Path(path)
    return path.exists() and path.with_name(path.name + '.identity.json').exists() and record(path) == read(path.with_name(path.name + '.identity.json'))


def atomic_stream(path,chunks,*,base,ceiling=8*1024**3,check=lambda:None,fault=None):
    """Same commit protocol as atomic(), without retaining a large file in RAM."""
    path,base=Path(path).resolve(),Path(base).resolve()
    require(path.is_relative_to(base) and not path.exists(),'Exclusive streamed output')
    baseline=sum(p.stat().st_size for p in base.rglob('*') if p.is_file()) if base.exists() else 0
    path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_name(path.name+'.'+uuid.uuid4().hex+'.pending');size=0
    with pending.open('xb') as stream:
        for i,chunk in enumerate(chunks):
            if i%256==0:check()
            value=chunk.encode('utf-8') if isinstance(chunk,str) else chunk
            require(baseline+size+len(value)+4096<=ceiling,'Streamed output cap before write')
            stream.write(value);size+=len(value)
        if fault=='before_flush':os._exit(71)
        stream.flush();os.fsync(stream.fileno())
    if fault=='after_flush':os._exit(72)
    require(not path.exists(),'Stream destination still exclusive')
    os.replace(pending,path)
    if fault=='after_replace':os._exit(73)
    identity=record(path)
    require(identity['bytes']==size,'Stream committed byte count')
    marker=path.with_name(path.name+'.identity.json')
    with marker.open('x',encoding='utf-8') as stream:
        stream.write(canonical(identity)+'\n');stream.flush();os.fsync(stream.fileno())
    require(verify_atomic(path),'Stream hash/manifest readback')
    return identity


class Budget:
    """Every category rejects before exceeding its ceiling; no free failed calls."""
    def __init__(self, caps, *, seconds=3600, directory=None, disk=2*1024**3):
        self.caps = dict(caps)
        self.counts = Counter()
        self.started = time.monotonic()
        self.deadline = self.started + seconds
        self.directory, self.disk = directory, disk
        self.last = 0.0
        self.last_disk = 0.0
        self.last_virtual = 0.0
        self.peak = {}

    def reserve(self, category, number=1):
        self.check()
        require(number >= 0 and category in self.caps, 'Unknown resource category ' + category)
        require(self.counts[category] + number <= self.caps[category], 'Resource cap ' + category)
        self.counts[category] += number

    def check(self):
        require(time.monotonic() < self.deadline, 'Elapsed phase wall ceiling')
        if hasattr(self,'global_deadline'):
            require(time.time() < self.global_deadline, 'Whole new study wall ceiling')
        if time.monotonic() - self.last > 0.25:
            self.last = time.monotonic()
            from .r1o_io import memory
            m = memory()
            self.peak.update({k: max(self.peak.get(k, 0), v) for k, v in m.items()})
            require(m['private_commit_bytes'] < 2*1024**3 and m['peak_working_set_bytes'] < 2*1024**3, '2GiB process commit/RSS bound')
        if time.monotonic()-self.last_virtual>10:
            self.last_virtual=time.monotonic();v=virtual_address_probe()
            self.peak['virtual_address_nonfree_bytes']=max(self.peak.get('virtual_address_nonfree_bytes',0),v['nonfree_bytes'])
            require(v['nonfree_bytes']<64*1024**3,'Finite64GiB reserved/committed virtual-address sentry, separate from2GiB RAM')
        # Atomic writers enforce their byte reservation before each write.
        # A full tree scan per250ms would itself become a dense-loop bottleneck.
        if self.directory and time.monotonic()-self.last_disk>10:
            self.last_disk=time.monotonic()
            require(sum(p.stat().st_size for p in Path(self.directory).rglob('*') if p.is_file()) <= self.disk, 'Private output cap')

    def receipt(self):
        return {'counts': dict(self.counts), 'caps': self.caps, 'wall_seconds': time.monotonic()-self.started,
                'peak_process_memory': self.peak, 'CPU_seconds': time.process_time()}


def virtual_address_probe():
    """Current-process address metadata only; no reads of memory or source data."""
    import ctypes
    from ctypes import wintypes
    class Region(ctypes.Structure):
        _fields_=[('BaseAddress',ctypes.c_void_p),('AllocationBase',ctypes.c_void_p),('AllocationProtect',wintypes.DWORD),
                  ('PartitionId',wintypes.WORD),('RegionSize',ctypes.c_size_t),('State',wintypes.DWORD),
                  ('Protect',wintypes.DWORD),('Type',wintypes.DWORD)]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.VirtualQuery.argtypes=[ctypes.c_void_p,ctypes.POINTER(Region),ctypes.c_size_t];kernel.VirtualQuery.restype=ctypes.c_size_t
    address=0;nonfree=0;regions=0
    while address<0x800000000000:
        value=Region();got=kernel.VirtualQuery(ctypes.c_void_p(address),ctypes.byref(value),ctypes.sizeof(value))
        if not got:break
        regions+=1;require(regions<=100000,'Finite virtual-region enumeration')
        following=int(value.BaseAddress or 0)+int(value.RegionSize)
        require(following>address,'Monotonic virtual-region walk')
        if value.State!=0x10000:nonfree+=int(value.RegionSize)  # MEM_FREE excluded
        address=following
    require(regions>0,'VirtualQuery address observation available')
    return {'nonfree_bytes':nonfree,'regions':regions,'method':'WIN32_VIRTUALQUERY_METADATA_NOT_RAM_CONTENT'}


def guard(write_base, *, raw_allowlist=(), cold=False, budget=None, reader=None):
    """No original-array access in pregrant; exact postgrant allowlist otherwise."""
    base = Path(write_base).resolve()
    raw = {Path(p).resolve() for p in raw_allowlist}
    forbidden = {'ale_py', 'gym', 'gymnasium', 'torch', 'tensorflow', 'jax', 'cupy',
                 'kaggle', 'ocatari', 'atariari', 'requests', 'urllib3'}
    producer = {'r1_main40_saved_exact_recovery_index', 'r1_main40_saved_exact_recovery_local',
                'r1_main40_saved_exact_recovery_primary', 'r1_main40_saved_exact_recovery_science', 'r1_main_after_a_analysis',
                'r1_main_after_a_collect', 'r1_main_analysis', 'r1_main_policy', 'r1_main_features',
                'pq1_rgb', 'pq1_ram', 'pq1_e1v2_r2_rgb', 'pq1_e1v2_r2_ram', 'ps7_analysis', 'ps7_exposure'}
    require(not forbidden.intersection(sys.modules), 'No native/model runtime in recovery')
    if cold:
        require(not producer.intersection(n.rsplit('.', 1)[-1] for n in sys.modules), 'Cold process imported producer')
    class Deny(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split('.')[0] in forbidden or cold and fullname.rsplit('.', 1)[-1] in producer:
                raise PermissionError('Recovery forbidden import: ' + fullname)
    sys.meta_path.insert(0, Deny())
    def hook(event, args):
        if event in {'socket.connect', 'socket.connect_ex', 'socket.getaddrinfo', 'subprocess.Popen', 'os.system'}:
            raise PermissionError('No recovery worker network/subprocess')
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            mode, flags = args[1], args[2] if len(args)>2 else 0
            mutating = isinstance(mode, str) and any(c in mode for c in 'wax+') or isinstance(flags, int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
            if mutating:
                require(path.is_relative_to(base), 'Worker cannot mutate closed/original source')
                return
            require(not path.name.lower().startswith('.env') and not {p.lower() for p in path.parts}&{'.aws', '.agents', '.codex', 'roms'}, 'Secret/ROM asset blocked')
            require(path.suffix.lower() not in {'.rom', '.bin', '.a26', '.pt', '.pth'}, 'No ROM/checkpoint byte access')
            if path.suffix.lower() in {'.npz', '.npy'}:
                require(path.is_relative_to(base) or path in raw, 'Raw numeric source outside exact new grant')
                if path in raw and budget is not None:
                    budget.reserve(reader+':actual_npz_open_events')
            elif budget is not None and path.is_relative_to(ORIGINAL):
                budget.reserve(reader+(':gallery_opens' if path.suffix.lower()=='.png' else ':original_receipt_opens'))
            if budget is not None and path == OLDPREP/'R1_MAIN_FINITE_OLD_TRAIN_AND_PILOT_EXPOSURE_INDEX.json':
                budget.reserve(reader+':old_exposure_index_opens')
    sys.addaudithook(hook)


def approve(a, b, protocol_sha, code_sha):
    require(a.get('choice') == 'APPROVE_ONE_NEW_SAVED_ONLY_POST_ABORT_AMENDMENT', 'Fresh master amendment missing')
    require(b.get('choice') == 'APPROVE_EXACT_SAVED_ARRAY_READS_AND_RESOURCES', 'Fresh exact raw/resources grant missing')
    require(a.get('question_id') and b.get('question_id') and a['question_id'] != b['question_id'], 'Two distinct scoped owner decisions')
    require(a.get('protocol_sha') == b.get('protocol_sha') == protocol_sha and b.get('code_sha') == code_sha, 'Grant must bind same frozen code/protocol')
    require(a.get('preserve_original_abort') is True and b.get('retry_resume') == 0, 'Original abort and one-attempt boundary')
    return True
