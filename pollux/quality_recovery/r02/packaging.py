"""Byte-only private transport. No model, tensor, cloud call or archive on import."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import time
import zipfile


def checked_name(name):
    p=PurePosixPath(name)
    if (not name or '\\' in name or ':' in name or '\x00' in name or p.is_absolute()
            or any(v in ('','..') for v in p.parts) or p.as_posix()!=name
            or p.name in ('.env','kaggle.json') or p.suffix.lower() in ('.rom','.a26')):
        raise PermissionError('Noncanonical or prohibited private member: '+repr(name))
    return p


def extract_exact(archive,destination,expected,deadline):
    """One closed member set, exclusive writes, bounded declared sizes, SHA256."""
    destination=Path(destination).resolve()
    with zipfile.ZipFile(archive) as z:
        members=z.infolist()
        if len(members)!=len(expected) or {v.filename for v in members}!=set(expected):
            raise PermissionError('Exact private archive membership; no omissions or duplicate names')
        for member in members:
            p=checked_name(member.filename);want=expected[member.filename]
            if (member.is_dir() or stat.S_ISLNK(member.external_attr>>16)
                    or member.file_size!=want['bytes'] or member.flag_bits&1):
                raise PermissionError('Declared regular, unencrypted private bytes only')
            target=destination/Path(*p.parts)
            if not target.resolve().is_relative_to(destination) or target.exists():
                raise PermissionError('No traversal, duplicate destination or overwrite')
            target.parent.mkdir(parents=True,exist_ok=True);digest=hashlib.sha256();size=0
            with z.open(member) as source,target.open('xb') as sink:
                for block in iter(lambda:source.read(1048576),b''):
                    if time.monotonic()>=deadline:raise TimeoutError('Original launch admission deadline')
                    size+=len(block)
                    if size>want['bytes']:raise PermissionError('Member exceeds exact declared size')
                    digest.update(block);sink.write(block)
            if size!=want['bytes'] or digest.hexdigest()!=want['sha256']:
                raise PermissionError('Private member bytes differ: '+member.filename)
    return dict(members=len(expected),uncompressed_bytes=sum(v['bytes'] for v in expected.values()),all_hashes_exact=True)


def export_once(root,workspace,destination,resources,deadline):
    """A stored private ZIP avoids an unnecessary compression CPU workload."""
    root,workspace,destination=Path(root),Path(workspace),Path(destination)
    paths=sorted(p for p in root.rglob('*') if p.is_file())
    for key in ('resource_path','owner_grant_path','code_binding_path'):
        p=workspace/resources[key]
        if p not in paths:paths.append(p)
    total=sum(p.stat().st_size for p in paths)
    # Count both native files and the export; inputs are covered separately.
    if 2*total+len(paths)*512>resources['output_bytes']:
        raise RuntimeError('Native output plus private export exceeds the one-GiB envelope')
    with zipfile.ZipFile(destination,'x',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for path in paths:
            if time.monotonic()>=deadline:raise TimeoutError('Export belongs to the same worker cap')
            name=path.relative_to(workspace).as_posix();checked_name(name);z.write(path,name)
    if time.monotonic()>=deadline:raise TimeoutError('Export exceeded worker cap; do not claim complete delivery')
    return dict(status='PRIVATE_NATIVE_EXPORT_WRITTEN',file=destination.name,bytes=destination.stat().st_size,
        members=len(paths),native_file_bytes=total,compression='STORED',model_calls=0)
