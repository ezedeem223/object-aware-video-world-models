"""Parent-owned per-phase Windows jobs, including interpreter launcher children."""
import ctypes
from ctypes import wintypes as W
from .r1_main40_saved_exact_recovery_v12_common import require

k=ctypes.WinDLL('kernel32',use_last_error=True)
class Basic(ctypes.Structure):
    _fields_=[('UserTime',ctypes.c_longlong),('JobTime',ctypes.c_longlong),('Flags',W.DWORD),
              ('MinSet',ctypes.c_size_t),('MaxSet',ctypes.c_size_t),('Active',W.DWORD),
              ('Affinity',ctypes.c_size_t),('Priority',W.DWORD),('Schedule',W.DWORD)]
class IO(ctypes.Structure):
    _fields_=[(n,ctypes.c_ulonglong) for n in ('ReadOps','WriteOps','OtherOps','ReadBytes','WriteBytes','OtherBytes')]
class Extended(ctypes.Structure):
    _fields_=[('Basic',Basic),('IO',IO),('ProcessMemory',ctypes.c_size_t),('JobMemory',ctypes.c_size_t),
              ('PeakProcess',ctypes.c_size_t),('PeakJob',ctypes.c_size_t)]
k.CreateJobObjectW.argtypes=[ctypes.c_void_p,W.LPCWSTR];k.CreateJobObjectW.restype=W.HANDLE
k.SetInformationJobObject.argtypes=[W.HANDLE,ctypes.c_int,ctypes.c_void_p,W.DWORD]
k.OpenProcess.argtypes=[W.DWORD,W.BOOL,W.DWORD];k.OpenProcess.restype=W.HANDLE
k.GetCurrentProcess.restype=W.HANDLE
k.DuplicateHandle.argtypes=[W.HANDLE,W.HANDLE,W.HANDLE,ctypes.POINTER(W.HANDLE),W.DWORD,W.BOOL,W.DWORD]
k.AssignProcessToJobObject.argtypes=[W.HANDLE,W.HANDLE]
k.TerminateJobObject.argtypes=[W.HANDLE,W.UINT]
k.CloseHandle.argtypes=[W.HANDLE]
k.GetProcessTimes.argtypes=[W.HANDLE,ctypes.POINTER(W.FILETIME),ctypes.POINTER(W.FILETIME),ctypes.POINTER(W.FILETIME),ctypes.POINTER(W.FILETIME)]


def creation(handle=None):
    times=[W.FILETIME() for _ in range(4)]
    require(k.GetProcessTimes(handle or k.GetCurrentProcess(),*[ctypes.byref(t) for t in times]),'Guardian creation identity available')
    return (int(times[0].dwHighDateTime)<<32)|int(times[0].dwLowDateTime)


def create():
    handle=k.CreateJobObjectW(None,None);require(handle,'Create parent-owned phase job')
    limits=Extended();limits.Basic.Flags=0x100|0x2000;limits.ProcessMemory=2*1024**3
    require(k.SetInformationJobObject(handle,9,ctypes.byref(limits),ctypes.sizeof(limits)),'Phase2GiB plus kill-on-last-handle-close')
    return int(handle)


def join(pid,expected_creation,job_handle):
    parent=k.OpenProcess(0x40|0x1000,False,pid);require(parent,'Original guardian is live and accessible')
    duplicate=W.HANDLE()
    try:
        require(creation(parent)==expected_creation,'Exact original guardian creation, not PID reuse')
        require(k.DuplicateHandle(parent,W.HANDLE(job_handle),k.GetCurrentProcess(),ctypes.byref(duplicate),0,False,2),'Duplicate only phase job capability')
        require(k.AssignProcessToJobObject(duplicate,k.GetCurrentProcess()),'Join parent phase job before data access')
    finally:
        if duplicate.value:k.CloseHandle(duplicate)
        k.CloseHandle(parent)
    # The child keeps no job handle. Guardian death/close therefore kills the
    # phase even if a Windows venv redirector is the immediate process parent.
    return {'original_guardian_pid':pid,'original_guardian_creation':expected_creation,'phase_job_joined':True,
            'child_keeps_job_handle':False}


def terminate(handle):require(k.TerminateJobObject(W.HANDLE(handle),124),'Terminate every scientific process in the phase')
def close(handle):require(k.CloseHandle(W.HANDLE(handle)),'Close parent phase job')
