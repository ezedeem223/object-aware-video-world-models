"""Exact Stage01 grant, cumulative metering and restricted scientific IO."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import sys
import time
from . import MASTER_SHA, STAGE_SHA
from ..exploratory.contracts import require, digest
from ..exploratory.stage1_preflight_common import read, fp, output

ROOT = Path(__file__).resolve().parents[3]
PREP = ROOT/'configs/quality_recovery/d2c2_stage01_20261128_pregrant'
STUDY = ROOT/'.cache/quality_recovery/d2c2_stage01_20261128_r1'
REPORTS = ROOT/'reports/quality_recovery/d2c2_stage01_20261128'


def previous_usage():
    seconds = 0.0
    counts = Counter()
    for p in STUDY.glob('segments/*/TERMINAL.json'):
        v = read(p)
        require(fp(p.parent/'FINAL_SEAL.json') == v['seal'], 'Prior terminal seal')
        seconds += v['whole_seconds']
    for p in STUDY.glob('segments/*/*_COUNTERS.json'):
        counts.update(read(p)['counts'])
    return seconds, counts


def grant():
    a = read(PREP/'owner_decisions/SETUP.json')
    p = read(PREP/'PROPOSED_SETUP_LIMITS.json')
    require(a['status'] == 'GRANTED' and a['raw_reply'], 'Exact Stage01 setup grant')
    require(a['limits_sha256'] == fp(PREP/'PROPOSED_SETUP_LIMITS.json')['sha256'], 'Approved limits identity')
    require(a['approved_limits'] == p, 'Unchanged approved ceilings')
    amendment=PREP/'owner_decisions/SOURCE_HASH_EXTENSION.json'
    if amendment.exists():
        v=read(amendment)
        require(v['status']=='GRANTED' and v['raw_reply'] and v['original_limits_sha256']==a['limits_sha256'], 'Exact hash-only amendment')
        require(v['source_SHA256_passes']==35 and v['all_other_limits_unchanged'] is True, 'Only nine additional source hashes')
        p=dict(p,source_read_ceilings=dict(p['source_read_ceilings'],source_SHA256_passes=35))
    require(a['master_sha256'] == MASTER_SHA and a['stage_sha256'] == STAGE_SHA, 'Exact adopted references')
    require(a['retained_D2_updates'] == a['retained_C2_updates'] == 0, 'No retained training')
    idle_path=PREP/'ENGINEERING_OWNER_IDLE_EVIDENCE.json';idle_seconds=0.;intervals=[]
    if idle_path.exists():
        idle=read(idle_path)
        require(idle['kind']=='VERIFIED_CLOSED_OWNER_WAIT_INTERVALS' and idle['no_resource_extension'] is True,'Actual closed owner-idle evidence only')
        require(idle['maximum_engineering_active_seconds_unchanged']==p['engineering_active_work_hard_seconds'] and idle['maximum_supervised_local_worker_seconds_unchanged']==p['cumulative_supervised_worker_wall_hard_seconds'],'No ceiling or worker-time change')
        intervals.extend(idle['intervals'])
    completion=PREP/'owner_decisions/ENGINEERING_COMPLETION.json'
    if completion.exists():
        amendment=read(completion)
        require(amendment['status']=='GRANTED' and amendment['raw_reply'] and amendment['original_setup_limits_sha256']==a['limits_sha256'],'Exact engineering-only completion grant')
        require(amendment['original_engineering_active_work_hard_seconds']==21600 and amendment['new_engineering_active_work_hard_seconds']==28800 and amendment['additional_engineering_seconds']==7200,'One exact six-to-eight-hour amendment')
        require(amendment['all_other_original_limits_unchanged'] and amendment['original_clock_not_reset'] and amendment['additional_neural_forwards']==amendment['additional_optimizer_operations']==amendment['additional_GPU_attempts']==0,'No neural/GPU/worker ceiling extension or clock reset')
        wait_path=PREP/'ENGINEERING_COMPLETION_OWNER_WAIT_START.json'
        require(fp(wait_path)==amendment['owner_wait_start_identity'] and read(wait_path)['begin_epoch']==amendment['closed_owner_wait']['begin_epoch'],'Exact closed owner-response wait provenance')
        intervals.append(amendment['closed_owner_wait'])
        p=dict(p,engineering_active_work_hard_seconds=28800)
    last=a['epoch']
    for interval in sorted(intervals,key=lambda v:v['begin_epoch']):
        begin,end=interval['begin_epoch'],interval['end_epoch']
        require(last<=begin<end<=time.time() and interval['begin_source'] and interval['end_source'],'Ordered, closed, evidenced owner-idle interval')
        for started in STUDY.glob('segments/*/GLOBAL_START.json'):
            epoch=read(started)['epoch'];terminal=started.parent/'TERMINAL.json'
            stop=epoch+read(terminal)['whole_seconds'] if terminal.exists() else time.time()
            require(not (epoch<end and stop>begin),'No numerical worker can overlap excluded engineering idle')
        idle_seconds+=end-begin;last=end
    active_seconds=time.monotonic()-a['monotonic']-idle_seconds
    require(0<=active_seconds<p['engineering_active_work_hard_seconds'], 'Exact active-engineering bound, with only verified closed owner-idle excluded')
    used, _ = previous_usage()
    p = dict(p, hard_cumulative_seconds=p['cumulative_supervised_worker_wall_hard_seconds']-used,
             terminal_reserve_seconds=p['worker_shutdown_and_seal_reserve_seconds_inside_cap'],
             worker_memory_bytes=p['worker_job_memory_bytes'], output_bytes=p['aggregate_private_output_peak_bytes'],
             protocol_sha=a['limits_sha256'], prior_worker_seconds=used,
             engineering_active_seconds_conservatively_charged=active_seconds,engineering_verified_owner_idle_seconds=idle_seconds)
    require(p['hard_cumulative_seconds'] > p['terminal_reserve_seconds'], 'Remaining cumulative setup time')
    return p


def freeze_binding(segment, extra=()):
    oldpath = ROOT/'configs/quality_recovery/c1_20261128_observer_recovery_pregrant/FROZEN_BINDING.json'
    old = read(oldpath)
    for name, want in old['payload']['files'].items():
        require(fp(ROOT/name) == want, 'Historical bound artifact changed: '+name)
    files = list((ROOT/'pollux/quality_recovery/d2c2').glob('*.py'))
    files += [ROOT/'scripts/run_d2c2_stage01.py', PREP/'PROPOSED_SETUP_LIMITS.json', PREP/'owner_decisions/SETUP.json']
    for name,sha in [('POLLUX_FINAL_BOUNDED_MODEL_UPGRADE_MASTER_v2.1_EN.md',MASTER_SHA),('POLLUX_NEXT_STAGE_01_INTEGRATION_RESOURCE_FREEZE_OUTLINE_v1.3_FINAL_EN.md',STAGE_SHA)]:
        ref=ROOT/'docs/reference'/name
        require(fp(ref)['sha256']==sha,'Adopted raw reference identity')
        files.append(ref)
    if (PREP/'owner_decisions/SOURCE_HASH_EXTENSION.json').exists():files.append(PREP/'owner_decisions/SOURCE_HASH_EXTENSION.json')
    if (PREP/'ENGINEERING_OWNER_IDLE_EVIDENCE.json').exists():files.append(PREP/'ENGINEERING_OWNER_IDLE_EVIDENCE.json')
    if (PREP/'owner_decisions/ENGINEERING_COMPLETION.json').exists():
        files.extend([PREP/'owner_decisions/ENGINEERING_COMPLETION.json',PREP/'ENGINEERING_COMPLETION_OWNER_WAIT_START.json'])
    files += [ROOT/x for x in extra]
    payload = dict(files={x.relative_to(ROOT).as_posix():fp(x) for x in sorted(set(files))},
                   historical_binding=fp(oldpath), historical_file_count=len(old['payload']['files']),
                   master_sha=MASTER_SHA, stage_sha=STAGE_SHA)
    path = STUDY/'bindings'/f'{segment}.json'
    output(path, dict(payload=payload, binding_sha=digest(payload)))
    return path


def validate_binding(segment):
    v = read(STUDY/'bindings'/f'{segment}.json')
    require(v['binding_sha'] == digest(v['payload']), 'New dispatch binding')
    for name, want in v['payload']['files'].items():
        require(fp(ROOT/name) == want, 'Dispatch code/input drift: '+name)


def configure():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(not torch.cuda.is_available(), 'Local grant is CPU only')


def io_guard(inputs):
    allowed = {Path(p).resolve() for p in inputs}
    from .host_policy import verified_null_device
    null_device=verified_null_device()
    def hook(event, args):
        if event.startswith('socket.'): raise PermissionError('No network in numerical worker')
        if event in ('os.remove', 'os.rmdir', 'os.rename'):
            for raw in args[:2] if event == 'os.rename' else args[:1]:
                require(Path(raw).resolve().is_relative_to(STUDY), 'Mutation only inside new private study')
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)): return
        path = Path(os.fsdecode(args[0])).resolve()
        mode = args[1]; flags = args[2] if len(args)>2 else 0
        writes = (isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        require(not writes or path.is_relative_to(STUDY) or path==null_device, 'New study regular output only; verified null device stores no data')
        require(path.name.lower() not in ('.env','credentials','credentials.json','kaggle.json'), 'No credentials in scientific process')
        require(path.suffix.lower() not in ('.rom','.a26'), 'No ROM access')
        sensitive = path.is_relative_to(ROOT/'.cache') or path.is_relative_to(ROOT/'reports')
        if not writes and not path.is_relative_to(STUDY) and sensitive and path.suffix.lower() in ('.json','.npz','.npy','.pt','.pth','.csv','.bin'):
            require(path in allowed, 'Unapproved scientific input '+str(path))
    sys.addaudithook(hook)


class Meter:
    def __init__(self, p, stage, directory, started):
        self.p=p; self.stage=stage; self.directory=directory; self.started=started
        _,self.prior=previous_usage(); self.counts=Counter(); self.peak={}
        self.caps=dict(p['neural_call_ceilings'])
        self.caps.update(p['source_read_ceilings'])
        self.caps.update(D2_optimizer_attempts=16,D2_optimizer_successes=16,C2_optimizer_attempts=16,C2_optimizer_successes=16,
                         synthetic_H32_requests=4,synthetic_generated_frames=128,synthetic_image_ID_predictions=8192,
                         fixture_requests=1,fixture_generated_frames=1,fixture_image_ID_predictions=64)
        # Reserve the full separately granted remote envelope before more local
        # work. This enforces the original global neural/generation ceilings
        # even while the owner starts Kaggle and its actual counters are not
        # downloaded yet. Local optimizer operations retain their own16 cap.
        remote=PREP/'owner_decisions/GPU_MIGRATION_PROFILE.json'
        if remote.exists() and read(remote)['status']=='GRANTED':
            reservation=dict(D2_encoder_forwards=64,D2_decoder_forwards=80,C2_full_or_cached_forward_invocations=160,
                             D2_backward_calls=48,C2_backward_calls=48,synthetic_H32_requests=2,synthetic_generated_frames=64,synthetic_image_ID_predictions=4096)
            for key,n in reservation.items():self.caps[key]-=n
        self.journal=(self.directory/f'{self.stage}_COUNTER_JOURNAL.log').open('xb',buffering=0)
    def save(self):
        value=dict(counts=dict(self.counts),peak=self.peak,seconds=time.monotonic()-self.started)
        self.journal.write((json.dumps(value,separators=(',',':'))+'\n').encode())
    def close(self):
        self.save();self.journal.close()
        output(self.directory/f'{self.stage}_COUNTERS.json',dict(counts=dict(self.counts),peak=self.peak,seconds=time.monotonic()-self.started))
    def reserve(self,key,n=1):
        aliases=dict(raw_opens='archive_opens',hash_passes='source_SHA256_passes',member_decompressions='member_decompressions',decompressed_bytes='uncompressed_selected_bytes')
        canonical=aliases.get(key.split(':')[-1],key)
        require(canonical in self.caps, 'Declared operation '+canonical)
        require(isinstance(n,int) and n>=0 and self.prior[canonical]+self.counts[canonical]+n<=self.caps[canonical], 'Cumulative operation cap '+canonical)
        self.counts[canonical]+=n
        if key!=canonical:self.counts['detail:'+key]+=n
        self.save();self.check()
    def check(self):
        from ..r1_main40_cold_v13_runtime import observer
        require(time.monotonic()-self.started<self.p['hard_cumulative_seconds']-self.p['terminal_reserve_seconds'], 'Worker time including terminal reserve')
        m=observer.memory(); self.peak={k:max(self.peak.get(k,0),v) for k,v in m.items()}
        require(max(m['working_set_bytes'],m['private_commit_bytes'])<=self.p['worker_memory_bytes'], 'Worker memory bound')
        require(sum(x.stat().st_size for x in STUDY.rglob('*') if x.is_file())<=self.p['output_bytes'], 'Aggregate new output bound')
    def optimizer_step(self,component,optimizer):
        self.reserve(component+'_optimizer_attempts')
        optimizer.step()
        self.reserve(component+'_optimizer_successes')
