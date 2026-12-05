"""Fixed Win32 process admission; separate admin hard cap from science jobs.

Only the supervisor's administrative self-job permits an explicit breakaway.
Its guardian redirector is created SUSPENDED, assigned to the protected tree
job, then resumed. All actual interpreter descendants inherit that tree. No
scientific job permits breakaway. This avoids accidentally imposing the
supervisor's64MiB hard memory limit on its2GiB scientific descendants.
"""
from __future__ import annotations
import ctypes as ct
from ctypes import wintypes as W
import subprocess
from . import r1_main40_cold_v13_observer as obs
from . import r1_main40_saved_exact_recovery_v12_job as jobs


class Startup(ct.Structure):
    _fields_=[('cb',W.DWORD),('reserved',W.LPWSTR),('desktop',W.LPWSTR),('title',W.LPWSTR),
        ('x',W.DWORD),('y',W.DWORD),('xsize',W.DWORD),('ysize',W.DWORD),('xchars',W.DWORD),
        ('ychars',W.DWORD),('fill',W.DWORD),('flags',W.DWORD),('show',W.WORD),('reserved2_size',W.WORD),
        ('reserved2',ct.c_void_p),('stdin',W.HANDLE),('stdout',W.HANDLE),('stderr',W.HANDLE)]


class ProcessInfo(ct.Structure):
    _fields_=[('process',W.HANDLE),('thread',W.HANDLE),('pid',W.DWORD),('tid',W.DWORD)]


_create=obs._bind(obs._k,'CreateProcessW',[W.LPCWSTR,W.LPWSTR,ct.c_void_p,ct.c_void_p,W.BOOL,W.DWORD,
    ct.c_void_p,W.LPCWSTR,ct.POINTER(Startup),ct.POINTER(ProcessInfo)],W.BOOL)
_resume=obs._bind(obs._k,'ResumeThread',[W.HANDLE],W.DWORD)
_terminate=obs._bind(obs._k,'TerminateProcess',[W.HANDLE,W.UINT],W.BOOL)
_wait=obs._bind(obs._k,'WaitForSingleObject',[W.HANDLE,W.DWORD],W.DWORD)
_in_job=obs._bind(obs._k,'IsProcessInJob',[W.HANDLE,W.HANDLE,ct.POINTER(W.BOOL)],W.BOOL)


def admit(pid,expected_creation,job_handle):
    parent=jobs.k.OpenProcess(0x40|0x1000,False,pid)
    obs._ok(parent);duplicate=W.HANDLE()
    try:
        if obs.creation(parent)!=expected_creation:raise ValueError('Original controller creation identity mismatch')
        obs._ok(jobs.k.DuplicateHandle(parent,W.HANDLE(job_handle),obs.current(),ct.byref(duplicate),0,False,2))
        member=W.BOOL();obs._ok(_in_job(obs.current(),duplicate,ct.byref(member)))
        if not member.value:obs._ok(jobs.k.AssignProcessToJobObject(duplicate,obs.current()))
    finally:
        if duplicate.value:obs._ok(jobs.k.CloseHandle(duplicate))
        obs._ok(jobs.k.CloseHandle(parent))
    return {'already_admitted_or_joined':True,'pid_and_creation_verified':True,'duplicate_job_handle_retained':False}


class SuspendedTreeProcess:
    def __init__(self,args,*,env,cwd,job):
        startup=Startup();startup.cb=ct.sizeof(startup);info=ProcessInfo()
        command=ct.create_unicode_buffer(subprocess.list2cmdline([str(x) for x in args]))
        environment=ct.create_unicode_buffer('\0'.join(f'{k}={v}' for k,v in sorted(env.items(),key=lambda x:x[0].upper()))+'\0\0')
        # CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW |
        # CREATE_BREAKAWAY_FROM_JOB (administrative self-job only).
        flags=0x4|0x400|0x08000000|0x01000000
        obs._ok(_create(str(args[0]),command,None,None,False,flags,ct.cast(environment,ct.c_void_p),str(cwd),ct.byref(startup),ct.byref(info)))
        self.pid=int(info.pid);self.handle=info.process
        try:
            obs._ok(jobs.k.AssignProcessToJobObject(W.HANDLE(job),self.handle))
            if _resume(info.thread)==0xffffffff:raise ct.WinError(ct.get_last_error())
        except BaseException:
            _terminate(self.handle,126);jobs.k.CloseHandle(self.handle);self.handle=None;raise
        finally:obs._ok(jobs.k.CloseHandle(info.thread))

    def poll(self):
        code=obs.exit_code(self.handle)
        return None if code==259 else code

    def wait(self,timeout):
        result=_wait(self.handle,int(timeout*1000))
        if result==258:raise TimeoutError('Bounded admitted process wait')
        if result!=0:raise ct.WinError(ct.get_last_error())
        return obs.exit_code(self.handle)

    def kill(self):
        if self.poll() is None:obs._ok(_terminate(self.handle,127))

    def close(self):
        if self.handle:
            value,self.handle=self.handle,None
            obs._ok(jobs.k.CloseHandle(value))
