"""Shared host-IO policy: real output files plus one verified null device.

The null exception represents no stored output. It is not a /dev wildcard,
an exception for arbitrary external files, or a disabled audit hook.
"""
import argparse
import json
import os
from pathlib import Path
import stat
import sys


def verified_null_device():
    path=Path(os.devnull).resolve();value=path.stat()
    if not stat.S_ISCHR(value.st_mode):raise PermissionError('os.devnull is not a character device')
    if sys.platform.startswith('linux') and (os.major(value.st_rdev),os.minor(value.st_rdev))!=(1,3):raise PermissionError('Unexpected Linux null-device identity')
    return path


def write_allowed(path,output,null_device):
    return path.is_relative_to(output) or path==null_device


def audit_hook(output,*,reproduce_old=False):
    output=Path(output).resolve();null_device=verified_null_device()
    def audit(event,args):
        if event.startswith('socket.') or event in ('subprocess.Popen','os.fork','os.posix_spawn'):raise PermissionError('No network or subprocess in numerical GPU child')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2] if len(args)>2 else 0
        writes=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        allowed=path.is_relative_to(output) if reproduce_old else write_allowed(path,output,null_device)
        if writes and not allowed:raise PermissionError('GPU output must remain private and bounded')
        if path.is_relative_to(Path('/kaggle/input').resolve()) or path.name in ('.env','kaggle.json'):raise PermissionError('No input datasets or credentials in GPU profile')
    return audit


def probe(output,old=False):
    output=Path(output).resolve();output.mkdir(parents=True)
    null=verified_null_device();sys.addaudithook(audit_hook(output,reproduce_old=old))
    if old:
        try:
            with open(os.devnull,'r+b',buffering=-1):pass
        except PermissionError:return dict(old_failure_reproduced=True,probe='dill BufferedRandom type probe',NN_calls=0)
        raise AssertionError('Old guard must reproduce the observed false positive')
    count=0
    for mode,buffering in [('r+b',-1),('rb',-1),('wb',-1),('rb',0),('wb',0),('r',-1),('w',-1)]:
        with open(os.devnull,mode,buffering=buffering) as stream:
            if any(c in mode for c in 'w+'):
                stream.write(b'probe' if 'b' in mode else 'probe');stream.flush()
        count+=1
    path=output/'allowed_probe.txt';path.write_text('bounded output')
    sibling=output.parent/(output.name+'_outside_denied.txt')
    try:sibling.write_text('must not write')
    except PermissionError:pass
    else:raise AssertionError('Ordinary outside output write was admitted')
    if sibling.exists():raise AssertionError('Negative write probe created a file')
    hook=audit_hook(output)
    for event,args in [('socket.__new__',()),('subprocess.Popen',())]:
        try:hook(event,args)
        except PermissionError:pass
        else:raise AssertionError('Network/process restriction lost')
    if write_allowed(output.parent/'dev'/'null',output,null):raise AssertionError('Null basename must not create a wildcard')
    return dict(null_device=str(null),character_identity_verified=True,null_modes_passed=count,normal_output_allowed=True,
                outside_write_denied=True,network_process_denied=True,null_basename_not_wildcard=True,NN_calls=0)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--old',action='store_true');a=p.parse_args()
    print(json.dumps(probe(a.out,a.old)))
