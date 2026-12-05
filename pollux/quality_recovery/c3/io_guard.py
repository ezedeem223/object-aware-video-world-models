"""Exact native source/output paths and counted protected file access."""
from pathlib import Path
import os
import sys
from . import contract
from ..d2c2.host_policy import verified_null_device


class Guard:
    def __init__(self,resources,meter,output_root,extra_reads=()):
        self.meter,self.active=meter,True
        self.null_device=verified_null_device()
        self.output_root=Path(output_root).resolve()
        self.read_only=set()
        accepted=contract.absolute(resources['head_acceptance_path'])
        self.inputs={contract.absolute(name) for name in resources['input_identities']}
        if accepted.is_file():self.inputs.add(accepted)
        self.inputs.update(Path(p).resolve() for p in extra_reads)
        self.inputs.update([contract.absolute(resources['code_binding_path']),
            contract.absolute(resources['packet_path']),contract.absolute(resources['grant_path'])])
        self.code={contract.absolute(name) for name in contract.read(contract.absolute(resources['code_binding_path']))['files']}
        self.runtime=[Path(sys.prefix).resolve(),Path(sys.base_prefix).resolve()]
        if os.name=='posix':self.runtime.extend(map(Path,('/usr','/opt','/etc','/proc','/sys','/dev')))
        elif os.environ.get('SystemRoot'):
            self.runtime.append(Path(os.environ['SystemRoot'])/'Fonts')
        contract.HASH_AUDITOR=lambda path:self.hash(path)
        sys.addaudithook(self.audit)
        if accepted.is_file():
            self.read_only={self.output_root/name for name in contract.read(accepted)['files']}

    def hash(self,path):
        if self.active:self.meter.reserve('sha256_file_passes')

    def audit(self,event,args):
        if not self.active:return
        if event in ('socket.connect','socket.getaddrinfo'):
            raise PermissionError('No external network inside a numerical/source role')
        if event!='open' or not args or isinstance(args[0],int):return
        path=Path(os.fsdecode(args[0])).resolve()
        mode=args[1];flags=args[2]
        writes=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(flags,int) and bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
        if path==self.null_device:
            if verified_null_device()!=path:raise PermissionError('Canonical null-device identity changed')
            self.meter.reserve('protected_write_opens' if writes else 'protected_read_opens')
            return
        inside=path.is_relative_to(self.output_root)
        if writes:
            if not inside or path in self.read_only:raise PermissionError('No historical/input/accepted-head writes: '+str(path))
            self.meter.reserve('protected_write_opens')
        elif inside or path in self.inputs:
            self.meter.reserve('protected_read_opens')
        elif path in self.code or any(path.is_relative_to(p) for p in self.runtime):
            return
        else:
            raise PermissionError('Unadmitted C3 file: '+str(path))

    def close(self):
        self.active=False;contract.HASH_AUDITOR=None
