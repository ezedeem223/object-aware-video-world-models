"""Fixed-layout Windows observers for the additive v1.3 controller.

Only process/address METADATA are observed. No scientific input or third-party
package is imported. Layouts, pointer types and DLL function objects are fixed
at import. All opened real process handles have an explicit owner.
"""
from __future__ import annotations
import ctypes as ct
from ctypes import wintypes as W
import os

if os.name != 'nt':
    raise OSError('This bound observer requires Windows')


class Counters(ct.Structure):
    _fields_ = [('cb', W.DWORD), ('PageFaultCount', W.DWORD)] + [
        (n, ct.c_size_t) for n in ('PeakWorkingSetSize', 'WorkingSetSize',
        'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
        'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage', 'PrivateUsage')]


class Region(ct.Structure):
    _fields_ = [('BaseAddress', ct.c_void_p), ('AllocationBase', ct.c_void_p),
        ('AllocationProtect', W.DWORD), ('PartitionId', W.WORD),
        ('RegionSize', ct.c_size_t), ('State', W.DWORD), ('Protect', W.DWORD), ('Type', W.DWORD)]


class SystemInfo(ct.Structure):
    _fields_ = [('architecture_and_reserved', W.DWORD), ('page_size', W.DWORD),
        ('min_address', ct.c_void_p), ('max_address', ct.c_void_p),
        ('processor_mask', ct.c_size_t), ('processors', W.DWORD),
        ('processor_type', W.DWORD), ('allocation_granularity', W.DWORD),
        ('processor_level', W.WORD), ('processor_revision', W.WORD)]


_k = ct.WinDLL('kernel32', use_last_error=True)
_p = ct.WinDLL('psapi', use_last_error=True)


def _bind(dll, name, args, result):
    fn = getattr(dll, name)
    fn.argtypes, fn.restype = args, result
    return fn


current = _bind(_k, 'GetCurrentProcess', [], W.HANDLE)
_memory = _bind(_p, 'GetProcessMemoryInfo', [W.HANDLE, ct.POINTER(Counters), W.DWORD], W.BOOL)
_query = _bind(_k, 'VirtualQueryEx', [W.HANDLE, ct.c_void_p, ct.POINTER(Region), ct.c_size_t], ct.c_size_t)
_system = _bind(_k, 'GetNativeSystemInfo', [ct.POINTER(SystemInfo)], None)
_handles = _bind(_k, 'GetProcessHandleCount', [W.HANDLE, ct.POINTER(W.DWORD)], W.BOOL)
_times = _bind(_k, 'GetProcessTimes', [W.HANDLE] + [ct.POINTER(W.FILETIME)] * 4, W.BOOL)
_open = _bind(_k, 'OpenProcess', [W.DWORD, W.BOOL, W.DWORD], W.HANDLE)
_close = _bind(_k, 'CloseHandle', [W.HANDLE], W.BOOL)
_affinity_get = _bind(_k, 'GetProcessAffinityMask', [W.HANDLE, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)], W.BOOL)
_affinity_set = _bind(_k, 'SetProcessAffinityMask', [W.HANDLE, ct.c_size_t], W.BOOL)
_exit_code = _bind(_k, 'GetExitCodeProcess', [W.HANDLE, ct.POINTER(W.DWORD)], W.BOOL)
_info = SystemInfo()
_system(ct.byref(_info))
MAX_ADDRESS = int(_info.max_address or 0)
POINTER_BITS = ct.sizeof(ct.c_void_p) * 8
if POINTER_BITS != 64 or ct.sizeof(Counters) != 80 or ct.sizeof(Region) != 48 or not MAX_ADDRESS:
    raise OSError('Unexpected native x64 Windows ABI')


def _ok(value):
    if not value:
        raise ct.WinError(ct.get_last_error())
    return value


def memory(handle=None):
    value = Counters()
    value.cb = ct.sizeof(value)
    _ok(_memory(current() if handle is None else handle, ct.byref(value), value.cb))
    return {'working_set_bytes': int(value.WorkingSetSize),
        'peak_working_set_bytes': int(value.PeakWorkingSetSize),
        'private_commit_bytes': int(value.PrivateUsage)}


def creation(handle=None):
    values = [W.FILETIME() for _ in range(4)]
    _ok(_times(current() if handle is None else handle, *[ct.byref(x) for x in values]))
    return (int(values[0].dwHighDateTime) << 32) | int(values[0].dwLowDateTime)


def handles(handle=None):
    value = W.DWORD()
    _ok(_handles(current() if handle is None else handle, ct.byref(value)))
    return int(value.value)


def exit_code(handle):
    value = W.DWORD()
    _ok(_exit_code(handle, ct.byref(value)))
    return int(value.value)


def affinity_one():
    allowed, system = ct.c_size_t(), ct.c_size_t()
    _ok(_affinity_get(current(), ct.byref(allowed), ct.byref(system)))
    mask = allowed.value & -allowed.value
    _ok(mask and _affinity_set(current(), mask))
    return int(mask)


class Process:
    def __init__(self, pid, expected_creation=None):
        self.handle = _ok(_open(0x1000 | 0x400 | 0x00100000, False, int(pid)))
        try:
            self.identity = {'pid': int(pid), 'creation': creation(self.handle)}
            if expected_creation is not None and self.identity['creation'] != expected_creation:
                raise ValueError('Creation identity mismatch / possible PID reuse')
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.handle:
            value, self.handle = self.handle, None
            _ok(_close(value))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def query_region(address, handle=None):
    if not isinstance(address, int) or address < 0 or address >= 1 << POINTER_BITS:
        raise ValueError('Invalid native virtual address')
    value = Region()
    count = _query(current() if handle is None else handle, ct.c_void_p(address), ct.byref(value), ct.sizeof(value))
    if count != ct.sizeof(value):
        if count == 0:
            raise ct.WinError(ct.get_last_error())
        raise OSError('Partial MEMORY_BASIC_INFORMATION response')
    base, size = int(value.BaseAddress or 0), int(value.RegionSize)
    following = base + size
    if base > address or size <= 0 or following <= address or following > 1 << POINTER_BITS:
        raise OSError('Nonprogressing / overflowing VirtualQueryEx region')
    return {'base': base, 'size': size, 'state': int(value.State), 'following': following}


def virtual_address_probe(handle=None, *, query=None, maximum=None, region_cap=100000):
    limit = MAX_ADDRESS if maximum is None else maximum
    if not isinstance(limit, int) or not 0 <= limit < 1 << POINTER_BITS:
        raise ValueError('Invalid address limit')
    address = nonfree = regions = 0
    while address <= limit:
        value = query_region(address, handle) if query is None else query(address)
        following = value['following']
        if value['base'] > address or value['size'] <= 0 or following <= address or following > 1 << POINTER_BITS:
            raise OSError('Nonprogressing / overflowing VirtualQueryEx walk')
        regions += 1
        if regions > region_cap:
            raise OSError('Virtual metadata region cap')
        if value['state'] != 0x10000:
            nonfree += value['size']
        address = following
    return {'nonfree_bytes': nonfree, 'regions': regions,
        'method': 'FIXED_WIN32_VIRTUALQUERYEX_METADATA_NOT_RAM_CONTENT'}
