"""Bounded, inspectable IO/observer binding for one NEW cold-only study."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import time
from . import r1_main40_saved_exact_recovery_v12_common as prior
from .r1_main40_saved_exact_recovery_v12_common import *
from . import r1_main40_cold_v13_observer as observer

ROOT = prior.ROOT
PREP = ROOT / '.cache/quality_recovery/r1_main40_cold_v13_20261124_pregrant'
PRIMARY = prior.RUN
RUN = ROOT / '.cache/quality_recovery/r1_main40_cold_adjudication_20261124_r1'
CADENCE = .1
WHOLE = 15600
SAMPLE_BOUNDS = {
    'supervisor_ticks': math.ceil(WHOLE/CADENCE)+4,
    'guardian_ticks': math.ceil(15000/CADENCE)+8,
    'worker_memory_samples': math.ceil(15000/.25)+8,
    'worker_virtual_walks': math.ceil(15000/10)+4,
}
SAMPLE_BOUNDS['all_memory_calls'] = 2*SAMPLE_BOUNDS['supervisor_ticks']+2*SAMPLE_BOUNDS['guardian_ticks']+SAMPLE_BOUNDS['worker_memory_samples']+16
SAMPLE_BOUNDS['all_virtual_walks'] = SAMPLE_BOUNDS['worker_virtual_walks']+8


def safe_path(path, base):
    path, base = Path(path).absolute(), Path(base).absolute()
    require(path.is_relative_to(base), 'Path outside bound namespace')
    current = path
    while current != base.parent:
        if current.exists():
            stat = current.lstat()
            require(not current.is_symlink() and not getattr(stat, 'st_file_attributes', 0) & 0x400,
                    'No symlink/reparse traversal '+str(current))
        current = current.parent
    require(path.resolve() == path, 'Canonical path binding')
    return path


class Reuse:
    """Single-handle bytes+SHA checks, explicit finite per-file read charges."""
    def __init__(self, manifest, *, phase, ledger=None):
        self.manifest, self.phase = manifest, phase
        self.base = ROOT / manifest['primary_directory']
        self.counts, self.bytes = {}, {}
        self.ledger = ledger

    def load(self, name):
        item = self.manifest['files'][name]
        cap = item['allowed_opens_by_phase'].get(self.phase, 0)
        count = self.counts.get(name, 0)+1
        require(count <= cap, 'Primary reuse per-file open cap '+self.phase+':'+name)
        self.counts[name] = count  # Failed operation remains charged.
        path = safe_path(self.base/name, self.base)
        with path.open('rb') as stream:
            data = stream.read(item['bytes']+1)
        self.bytes[name] = self.bytes.get(name, 0)+len(data)
        require(len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256'],
                'Immutable primary reuse bytes '+name)
        return json.loads(data)

    def verify_all(self):
        for name, item in self.manifest['files'].items():
            cap = item['allowed_opens_by_phase'].get(self.phase, 0)
            if not cap:
                continue
            count = self.counts.get(name, 0)+1
            require(count <= cap, 'Primary full inventory scan cap')
            self.counts[name] = count
            path = safe_path(self.base/name, self.base)
            digest, size = hashlib.sha256(), 0
            with path.open('rb') as stream:
                for block in iter(lambda:stream.read(1024**2), b''):
                    size += len(block)
                    require(size <= item['bytes'], 'Bounded reuse hash scan')
                    digest.update(block)
            self.bytes[name] = self.bytes.get(name, 0)+size
            require(size==item['bytes'] and digest.hexdigest()==item['sha256'], 'Primary immutable inventory '+name)

    def receipt(self):
        return {'phase':self.phase, 'opens':self.counts, 'bytes':self.bytes,
            'total_opens':sum(self.counts.values()), 'total_bytes':sum(self.bytes.values()),
            'original_source_array_reads':0}


class AdministrativeIO:
    """Finite post-bootstrap IO sentry, separate from the 169 cold categories.

    Reserved bytes are WHOLE-FILE equivalents at open, not OS physical reads.
    Source NPZ/member/hash/gallery operations keep their existing reader ledger.
    """
    def __init__(self,protocol,out,role):
        self.out=Path(out).resolve();self.role=role;self.counts=Counter();self.writing=False
        self.limits=protocol['administrative_io_limits']
        self.raw={(ROOT/s['arrays']['path']).resolve() for s in read(ROOT/protocol['input_manifest_path'])['sources']}

    def hook(self,event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve()
        mode=args[1];flags=args[2] if len(args)>2 else 0
        mutate=isinstance(mode,str) and any(c in mode for c in 'wax+') or isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
        if mutate:
            require(path.is_relative_to(self.out),'Current process writes only new run namespace')
            if self.role=='supervisor' and path.name in ('EXTERNAL_STUDY_TERMINAL_RECEIPT.json',
                    'EXTERNAL_STUDY_TERMINAL_RECEIPT.json.new','SUPERVISOR_FALLBACK_SLOT.receipt'):
                require(self.counts['reserved_terminal_opens']<8,'Bounded independent supervisor terminal operations')
                self.counts['reserved_terminal_opens']+=1
                return
            category='write_opens';amount=1
        else:
            require(not path.name.lower().startswith('.env') and path.suffix.lower() not in ('.rom','.a26','.pt','.pth'),
                'No secrets/ROM/model assets in administrative IO')
            if path in self.raw:
                require(self.role=='cold','No original raw source access by supervisor/guardian/closure')
                return
            if path.is_relative_to(ORIGINAL) and path.suffix.lower() in ('.npz','.npy','.png'):
                require(self.role=='cold' and path.suffix.lower()=='.png','Only cold old registered gallery access')
                return
            category='read_opens';amount=1
            if path.is_file():
                number=path.stat().st_size
                require(self.counts['whole_file_equivalent_read_bytes']+number<=self.limits['whole_file_equivalent_read_bytes'],
                        'Finite separate administrative read-byte reservation')
                self.counts['whole_file_equivalent_read_bytes']+=number
        require(self.counts[category]+amount<=self.limits[category],'Finite administrative '+category)
        self.counts[category]+=amount

    def install(self):sys.addaudithook(self.hook)

    def receipt(self):
        return {'scope':self.role,'counts':dict(self.counts),'ceilings':self.limits,
            'semantics':'Whole-file equivalents reserved before opens, not physical OS bytes; failed opens remain charged',
            'source_reader_categories_separate':True}


class Budget(prior.old.Budget):
    """Same operation ceilings; all repeated FFI use the fixed observer."""
    def check(self):
        now = time.monotonic()
        require(now < self.deadline, 'Phase monotonic deadline')
        require(now < getattr(self,'global_monotonic_deadline',float('inf')), 'Whole monotonic deadline')
        if now-self.last > .25:
            self.last = now
            self.memory_samples = getattr(self,'memory_samples',0)+1
            require(self.memory_samples<=SAMPLE_BOUNDS['worker_memory_samples'], 'Hard worker observation count')
            value = observer.memory()
            self.peak.update({key:max(self.peak.get(key,0),v) for key,v in value.items()})
            require(value['private_commit_bytes']<2*1024**3 and value['peak_working_set_bytes']<2*1024**3,
                    'Worker2GiB private/RSS sentry')
        if now-self.last_virtual>10:
            self.last_virtual=now
            self.virtual_walks=getattr(self,'virtual_walks',0)+1
            require(self.virtual_walks<=SAMPLE_BOUNDS['worker_virtual_walks'], 'Hard worker VA walk count')
            value=observer.virtual_address_probe()
            self.peak['virtual_address_nonfree_bytes']=max(self.peak.get('virtual_address_nonfree_bytes',0),value['nonfree_bytes'])
            require(value['nonfree_bytes']<64*1024**3, 'NonfreeVA64GiB metadata sentinel')
        if self.directory and now-self.last_disk>10:
            self.last_disk=now
            require(sum(path.stat().st_size for path in Path(self.directory).rglob('*') if path.is_file())<=self.disk,
                    'Private disk bound')

    def receipt(self):
        result=super().receipt()
        result.update(memory_samples=getattr(self,'memory_samples',0),virtual_walks=getattr(self,'virtual_walks',0),
                      observer='FIXED_V13_MEMORY_AND_VIRTUALQUERYEX')
        return result


def adapt_disclosures(edges, locals_):
    """Fill a missing witness LOCATION, never alter an edge or scientific test.

    Old non-merging OLD_PIXEL_MATCH_DIFFERENT_ACTION_DISCLOSE records omit
    new_witness. Frozen cold already verifies that witness against independent
    raw signatures. This explicit adapter makes the historical record schema
    consumable without inventing a positive edge or rewriting old files.
    """
    by_key={}
    for local in locals_:
        for row in local['signatures']:
            key=row['root_id'],row['sha256'],row['aligned20_actions_sha256']
            by_key.setdefault(key,[]).append(row)
    result=[];adapted=0
    for edge in edges:
        copy=dict(edge)
        if edge['kind']=='OLD_PIXEL_MATCH_DIFFERENT_ACTION_DISCLOSE' and edge.get('new_witness') is None:
            candidates=by_key.get((edge['root'],edge['sha256'],edge['actions_sha']),[])
            require(candidates, 'Missing immutable signature witness for disclosed pixel match')
            copy['new_witness']=min(candidates,key=lambda row:(row['kind'],row['source'],row['t']))
            adapted+=1
        result.append(copy)
    return result,adapted


def monotone_dev_bound(roots,validated_edges):
    """Necessary-condition diagnostic; supplied witnesses must be cold-validated."""
    parents={r['root_id']:r['root_id'] for r in roots}
    def find(key):
        while parents[key]!=key:key=parents[key]
        return key
    for edge in validated_edges:
        a,b=find(edge['root']),find(edge['other'])
        parents[b]=a
    groups={}
    for root in roots:groups.setdefault(find(root['root_id']),[]).append(root)
    pure=[rows for rows in groups.values() if all(x['role']=='DEV' for x in rows)]
    return {'optimistic_maximum_remaining_DEV_components':len(pure),
        'assumptions':'All other unproved edges absent, all old-exposure/physics/support qualifications pass',
        'validated_positive_edges':validated_edges,
        'not_complete_graph_or_R1_verdict':True,
        'unproved_edges_can_only_merge_or_quarantine_never_split':True}
