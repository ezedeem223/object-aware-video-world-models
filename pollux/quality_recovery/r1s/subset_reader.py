"""Metered one-root NPZ decoder; separate primary/cold opens and hash passes.

No NPZ is opened on import. Only a newly authorized worker passes real inputs.
NPZ members are decoded once per reader, not assumed memory mapped.
"""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
import zipfile
import numpy as np
from ..r1_main40_saved_exact_recovery_common import FIELDS, ROOT, require

STATE_MAX = 1024**2
METADATA_MAX = 2*1024**2
EXPANSION_MAX = 512*1024**2


def member_schema(source):
    schema = {'reset_native_rgb':((210,160,3),'u1'), 'reset_frames':((3,64,64),'u1'),
              'initial_system_state':(None,'u1'), 'metadata_utf8':(None,'u1')}
    def tape(prefix,n):
        for field in FIELDS:
            tail = {'native_rgb':(210,160,3),'frames':(3,64,64),'ram':(128,)}.get(field,())
            kind = 'u1' if field in ('native_rgb','frames','ram') else 'f8' if field=='rewards' else '?' if field in ('terminated','truncated') else 'i8'
            schema[prefix+field] = ((n,)+tail,kind)
    tape('nat__',source['natural_steps'])
    for parent in source['parents']:
        stem = 'p'+str(parent['number'])
        schema[stem+'__parent_state'] = (None,'u1')
        require(len(parent['tapes'])==6, 'All arm/repeat metadata before input decoding')
        for item in parent['tapes']:
            prefix = stem+'__'+item['arm']+'__r'+str(item['repeat'])+'__'
            tape(prefix,item['steps'])
            schema[prefix+'start_state'] = (None,'u1')
            schema[prefix+'end_state'] = (None,'u1')
    require(len(schema)==14+73*len(source['parents']), 'Code-derived exact member count')
    return schema


def expansion_bound(source):
    total = 0
    for name,(shape,dtype) in member_schema(source).items():
        total += METADATA_MAX if name=='metadata_utf8' else STATE_MAX if shape is None else int(np.prod(shape))*np.dtype(dtype).itemsize
        total += 1024  # conservative small fixed header bound, checked at read
    return min(EXPANSION_MAX,total)


def io_caps(sources, reader):
    out = {}
    for source in sources:
        prefix = reader+':'+source['role']+':'+str(source['slot']).zfill(2)+':'
        out.update({prefix+'raw_opens':1,prefix+'hash_passes':2,
                    prefix+'member_decompressions':len(member_schema(source)),
                    prefix+'decompressed_bytes':expansion_bound(source)})
    return out


def load_root(source, reader, budget, *, allowed_base, wanted):
    identity = source['arrays']
    path = (ROOT/identity['path']).resolve()
    require(path.is_relative_to(Path(allowed_base).resolve()), 'Exact authorized input directory')
    key = reader+':'+source['role']+':'+str(source['slot']).zfill(2)+':'
    require(path.stat().st_size==identity['bytes'], 'Original compressed source size')
    budget.reserve(key+'raw_opens')
    expected = member_schema(source)
    require(set(wanted)<=set(expected), "Only explicitly named geometry members")
    values = {}
    with path.open('rb') as raw:
        before = os.fstat(raw.fileno())
        budget.reserve(key+'hash_passes')
        require(hashlib.file_digest(raw,'sha256').hexdigest()==identity['sha256'], 'Original source SHA before use')
        raw.seek(0)
        with zipfile.ZipFile(raw) as archive:
            members = archive.infolist()
            require(len(members)==len(expected) and len({m.filename for m in members})==len(members), 'Exact nonduplicate source members')
            require({m.filename for m in members}=={k+'.npy' for k in expected}, 'No unknown archive path/member')
            require(sum(m.file_size for m in members)<=expansion_bound(source), 'One-root decompressed staging bound')
            for item in members:
                if item.filename[:-4] not in wanted:continue
                budget.check()
                name = item.filename[:-4]
                shape_want,dtype_want = expected[name]
                budget.reserve(key+'member_decompressions')
                budget.reserve(key+'decompressed_bytes',item.file_size)
                require(item.compress_type in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED), 'Pinned source ZIP format')
                with archive.open(item) as stream:
                    version = np.lib.format.read_magic(stream)
                    require(version in ((1,0),(2,0)), 'Pinned NPY header version')
                    shape,fortran,dtype = (np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0)(stream,max_header_size=10000)
                    require(not dtype.hasobject and dtype==np.dtype(dtype_want) and not fortran, 'Original dtype/no pickle/C layout')
                    if shape_want is None:
                        require(len(shape)==1 and 0<shape[0]<=(METADATA_MAX if name=='metadata_utf8' else STATE_MAX), 'Bounded state/metadata vector')
                    else:
                        require(shape==shape_want, 'Exact observed source array shape '+name)
                    byte_count = int(np.prod(shape,dtype=np.int64))*dtype.itemsize
                    require(byte_count>=0 and stream.tell()+byte_count==item.file_size and stream.tell()<=1024, 'Header/body byte arithmetic before allocation')
                    array = np.empty(shape,dtype=dtype)
                    target = memoryview(array).cast('B')
                    pos = 0
                    while pos<byte_count:
                        budget.check()
                        got = stream.readinto(target[pos:min(pos+1024**2,byte_count)])
                        require(got and got>0, 'Full member payload/no truncated array')
                        pos += got
                    require(stream.read(1)==b'', 'No trailing member data; ZIP CRC reached')
                    values[name] = array
        raw.seek(0)
        budget.reserve(key+'hash_passes')
        require(hashlib.file_digest(raw,'sha256').hexdigest()==identity['sha256'], 'Original source SHA after decoding')
        after = os.fstat(raw.fileno())
        require((before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino), 'Input stable during read')
    return values
