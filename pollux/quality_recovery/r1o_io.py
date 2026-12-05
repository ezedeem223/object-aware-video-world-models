"""Saved-only identity/serialization/resource interfaces; no event classifier."""
from pathlib import Path
import hashlib
import importlib.abc
import json
import os
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'.cache/quality_recovery/r1o_20261121_r1'
OLD = ROOT/'results/quality_recovery/r1_pilot_20261121_r1'
CAP_MEMORY = 2*1024**3
CAP_DISK = 512*1024**2


def require(ok, message):
    if not ok: raise ValueError('R1-O: '+message)


def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return {'sha256': h.hexdigest(), 'bytes': Path(path).stat().st_size}


def record(path):
    return {'path': Path(path).resolve().relative_to(ROOT).as_posix(), **fingerprint(path)}


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def disk_bytes(): return sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())


def write_text(path, text):
    path = Path(path)
    payload = text.encode('utf-8')
    require(path.resolve().is_relative_to(OUT.resolve()), 'Output outside current private run')
    require(disk_bytes()+len(payload) <= CAP_DISK, 'Private output cap')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == payload, 'Preserve completed evidence: '+str(path))
        return
    with path.open('xb') as f: f.write(payload)


def write(path, obj): write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def guard():
    banned = {'ale_py', 'gym', 'gymnasium', 'torch', 'tensorflow', 'jax', 'cupy', 'kaggle', 'ocatari', 'atariari', 'requests', 'urllib3'}
    require(not banned.intersection(sys.modules), 'Forbidden runtime already imported')
    class Deny(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split('.')[0] in banned: raise PermissionError('R1-O import forbidden: '+fullname)
    sys.meta_path.insert(0, Deny())
    def audit(event, args):
        if event in {'socket.connect', 'socket.connect_ex', 'socket.getaddrinfo', 'subprocess.Popen', 'os.system'}:
            raise PermissionError('R1-O no network/process dispatch in worker: '+event)
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(args[0])).resolve()
            parts = {v.lower() for v in p.parts}
            if p.suffix.lower() in {'.bin', '.rom', '.a26'} or p.name.lower().startswith('.env') or parts.intersection({'.aws', '.codex', '.agents', 'roms'}):
                raise PermissionError('R1-O protected secret/ROM path')
            mode = args[1]
            flags = args[2] if len(args) > 2 else 0
            mutating = isinstance(mode, str) and any(c in mode for c in 'wax+') or isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            if mutating and not p.is_relative_to(OUT.resolve()):
                raise PermissionError('R1-O write outside private run: '+str(p))
    sys.addaudithook(audit)


def constrain():
    """Adapted from the project's previously exercised Windows job pattern."""
    import ctypes
    from ctypes import wintypes
    require(os.name == 'nt', 'Windows resource enforcement required')
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    k.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    proc = k.GetCurrentProcess(); available = ctypes.c_size_t(); system = ctypes.c_size_t()
    require(k.GetProcessAffinityMask(proc, ctypes.byref(available), ctypes.byref(system)), 'Read affinity')
    mask = available.value & -available.value
    require(mask and k.SetProcessAffinityMask(proc, mask), 'Set CPU affinity')
    class Basic(ctypes.Structure):
        _fields_ = [('PerProcessUserTimeLimit', ctypes.c_longlong), ('PerJobUserTimeLimit', ctypes.c_longlong), ('LimitFlags', wintypes.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t), ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD), ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD), ('SchedulingClass', wintypes.DWORD)]
    class IO(ctypes.Structure):
        _fields_ = [(x, ctypes.c_ulonglong) for x in ('ReadOperationCount', 'WriteOperationCount', 'OtherOperationCount', 'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]
    class Extended(ctypes.Structure):
        _fields_ = [('BasicLimitInformation', Basic), ('IoInfo', IO), ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t), ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]; k.CreateJobObjectW.restype = wintypes.HANDLE
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = k.CreateJobObjectW(None, None); require(job, 'Create memory job')
    limits = Extended(); limits.BasicLimitInformation.LimitFlags = 0x100 | 0x2000; limits.ProcessMemoryLimit = CAP_MEMORY
    require(k.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)), 'Set commit cap')
    require(k.AssignProcessToJobObject(job, proc), 'Assign memory job')
    return {'CPU_affinity_mask': int(mask), 'process_commit_hard_cap_bytes': CAP_MEMORY, 'job_handle': int(job)}


def memory():
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [(x, ctypes.c_size_t) for x in ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage', 'PrivateUsage')]
    k = ctypes.WinDLL('kernel32'); ps = ctypes.WinDLL('psapi'); k.GetCurrentProcess.restype = wintypes.HANDLE
    ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    c = Counters(); c.cb = ctypes.sizeof(c)
    require(ps.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb), 'Read memory')
    return {'working_set_bytes': int(c.WorkingSetSize), 'peak_working_set_bytes': int(c.PeakWorkingSetSize), 'private_commit_bytes': int(c.PrivateUsage)}


def load_unit(info):
    import numpy as np
    path = ROOT/info['arrays']['path']
    require(record(path) == info['arrays'], 'Source-unit hash: '+info['unit_id'])
    with zipfile.ZipFile(path) as z:
        require(sum(m.file_size for m in z.infolist()) <= 8*1024**2, 'Expanded unit bound')
    with np.load(path, allow_pickle=False) as z: a = {k: z[k].copy() for k in z.files}
    n = info['valid_successors']
    require(set(a) == {'native_rgb', 'frames', 'ram', 'actions', 'rewards', 'terminated', 'truncated', 'final_state'}, 'Unit keys')
    require(n == info['requested_steps'] and n in (8, 32), 'Tape length')
    for key, shape in {'native_rgb': (n,210,160,3), 'frames': (n,3,64,64), 'ram': (n+1,128), 'actions': (n,), 'rewards': (n,), 'terminated': (n,), 'truncated': (n,)}.items():
        require(a[key].shape == shape, 'Shape '+key)
    for key in ('native_rgb', 'frames', 'ram', 'final_state'): require(a[key].dtype == np.uint8, 'Raw dtype '+key)
    require(a['actions'].dtype == np.int64 and a['rewards'].dtype == np.float32, 'Action/reward dtype')
    require(a['terminated'].dtype == bool and a['truncated'].dtype == bool, 'Boundary dtype')
    require(not a['terminated'].any() and not a['truncated'].any(), 'Boundary censoring required')
    return a


def timeline(info, data):
    """Observed chronology only; no E0/E1/E2 inference."""
    import numpy as np
    rows = []
    for i in range(len(data['actions'])):
        r = data['ram'][i+1]
        prev = data['ram'][i] if i else None
        changed = None if prev is None else bool(np.any(r[13:15] != prev[13:15]))
        hud_now = None if i == 0 else not np.array_equal(data['native_rgb'][i,:34], data['native_rgb'][i-1,:34])
        hud_next = None if i+1 == len(data['actions']) else not np.array_equal(data['native_rgb'][i+1,:34], data['native_rgb'][i,:34])
        point = float(data['rewards'][i]) != 0 or changed is True
        lag = 0 if point and hud_now else 1 if point and hud_next else None
        status = 'ALIGNED_AT_H' if lag == 0 else 'ALIGNED_AT_H_PLUS_1' if lag == 1 else 'RIGHT_CENSORED' if point and hud_next is None else 'HUD_NOT_CORROBORATED' if point else 'NO_POINT_EVENT'
        rows.append({'unit_id': info['unit_id'], 'parent_no': info['parent_no'], 'root': info['family_id'], 'arm': info['arm'], 'h': i+1, 'reward': float(data['rewards'][i]), 'opponent_score': int(r[13]), 'player_score': int(r[14]), 'score_change': changed, 'initial_score_baseline': 'UNAVAILABLE_RAM_ROW0_EXCLUDED' if i == 0 else 'GENUINE_POST_STEP', 'hud_change_h': hud_now, 'hud_change_h_plus_1': hud_next, 'observed_lag_steps': lag, 'status': status, 'frame_id': f"{info['unit_id']}:h{i+1}"})
    return rows


def verify_resize(data):
    import cv2
    import numpy as np
    return all(np.array_equal(cv2.resize(x, (64,64), interpolation=cv2.INTER_AREA).transpose(2,0,1), y) for x, y in zip(data['native_rgb'], data['frames']))


def check_environment(settings):
    return settings == {'ale_version': '0.11.2', 'gymnasium_version': '1.2.2', 'frameskip': 4, 'sticky_action_probability': 0, 'resize': 'INTER_AREA'}


def verify_parent_state(raw, expected_digest):
    return hashlib.sha256(raw.tobytes()).hexdigest() == expected_digest


def temporal_stratum(h, first_boundary):
    if first_boundary is None or h < first_boundary: return 'IN_RALLY_PRE_SCORE'
    return 'SCORE_TRANSITION_OR_POST_RESET_DOWNSTREAM'
