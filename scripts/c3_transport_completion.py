"""Bounded private byte readback using the same approved C3 inputs and limits.

The failed individual-file request is preserved and counted. A whole version1
ZIP is one additional logical dataset download, with every original member
verified. No dataset re-creation, scientific code edit, model or GPU operation.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]


def canonical_ref(value):
    """SDK create replies use /datasets/owner/slug, unlike metadata replies."""
    value=str(value)
    if value.startswith('https://'):
        parsed=urlsplit(value)
        if parsed.hostname not in ('www.kaggle.com','kaggle.com') or parsed.query or parsed.fragment:
            raise ValueError('Canonical Kaggle dataset identity only')
        value=parsed.path
    if value.startswith('/datasets/'):value=value[len('/datasets/'):]
    if not re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_-]+',value):raise ValueError('Owner/slug identity')
    return value


def authority():
    from pollux.quality_recovery.c3.contract import authority as original,read,fp
    cfg=ROOT/'configs/quality_recovery/c3_20261130_r1'
    r,g=original(cfg/'C3_MAIN_RESOURCE_PACKET.json',cfg/'owner_decisions/C3_MAIN.json',numerical=False)
    p=read(cfg/'C3_PRIVATE_READBACK_OPERATIONAL_ACCOUNT.json')
    if (p['status']!='OPERATIONAL_CONTINUATION_WITHIN_EXISTING_EXACT_C3_GRANT' or
            p['main_resource_identity']!=r['self_identity'] or
            p['main_grant_identity']!=fp(cfg/'owner_decisions/C3_MAIN.json') or
            p['operator_identity']!=fp(Path(__file__)) or p['additional_resources'] is not False):
        raise PermissionError('Only the exact already authorized private-byte continuation')
    return p,r


def redact(exc):
    from dotenv import dotenv_values
    value=str(exc)
    for k,v in dotenv_values(ROOT/'.env',interpolate=False).items():
        if v and len(v)>8 and any(x in k.upper() for x in ('TOKEN','SECRET','PASSWORD','KEY')):value=value.replace(v,'[REDACTED]')
    value=re.sub(r'https?://[^\s\"\']+','[REMOTE_URL_REDACTED]',value)
    value=re.sub(r'\?[^\s\"\')]+','?[REDACTED_QUERY]',value)
    value=re.sub(r'(?i)Bearer\s+\S+','Bearer [REDACTED]',value)
    return value[:1600]


def create_head(r,out):
    from pollux.quality_recovery.c3.contract import absolute,read,write,fp
    from scripts import c3_kaggle as k
    base=absolute(r['local_base']);accepted=read(absolute(r['head_acceptance_path']))
    state=read(base/'HEAD_DEPENDENCY_PREPARED.json')
    if accepted['status']!='HEAD4096_SEALED_ACCEPTED_FOR_CONDITIONAL_TAIL':raise PermissionError('Actual accepted scheduled head only')
    directory=base/'head_dependency'
    for name,want in state['files'].items():
        if fp(directory/name)!=want:raise ValueError('Exact original accepted-head transfer bytes')
    api=k.client(r);k.reserve(r,'private_dataset_creates')
    ref=r['private_delivery']['head_dataset']
    write(out/'CREATE_REQUEST.json',dict(ref=ref,private=True,one_planned_head_creation=True,recreate_initial_assets=False))
    response=api.dataset_create_new(str(directory),public=False,quiet=True,convert_to_csv=False)
    if response.error:raise RuntimeError('Planned head creation rejected; no automatic retry')
    normalized=canonical_ref(response.ref or response.url)
    if normalized!=ref or (response.url and canonical_ref(response.url)!=ref):raise ValueError('Exact approved owner/slug')
    result=dict(status='PRIVATE_CREATION_REQUESTED',ref=normalized,provider_status=str(response.status),
        SDK_ref_has_datasets_prefix=response.ref.startswith('/datasets/'),normalization_is_identity_only=True,GPU_starts=0)
    write(out/'CREATE_RESPONSE.json',result);return result


def readback(r,out,phase):
    from pollux.quality_recovery.c3.contract import absolute,read,write,fp
    from scripts import c3_kaggle as k
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
    from pollux.quality_recovery.c3.delivery import archive_members
    from pollux.quality_recovery.r02.packaging import extract_exact
    base=absolute(r['local_base']);head=phase=='head_verify'
    prepared=read(base/('HEAD_DEPENDENCY_PREPARED.json' if head else 'delivery_granted/PREPARATION.json'))
    local=base/('head_dependency' if head else 'delivery_granted/asset')
    ref=r['private_delivery']['head_dataset' if head else 'asset_dataset']
    verified_pointer=base/('PRIVATE_HEAD_BYTES_VERIFIED.json' if head else 'PRIVATE_ASSET_BYTES_VERIFIED.json')
    for name,want in prepared['files'].items():
        if fp(local/name)!=want:raise ValueError('Exact approved local transfer bytes')
    if verified_pointer.exists():raise PermissionError('Already verified; do not repeat')
    stage='AUTHENTICATION';response=None
    try:
        api=k.client(r)
        owner=api.get_config_value(api.CONFIG_NAME_USER)
        if owner!=r['private_delivery']['owner']:raise PermissionError('Exact approved private account')
        stage='PINNED_PRIVATE_VERSION_METADATA'
        metadata=k.metadata(api,r,ref)
        write(out/'PRIVATE_VERSION_METADATA.json',metadata)
        stage='ONE_WHOLE_VERSION1_DOWNLOAD_SERVICE_REQUEST'
        k.reserve(r,'dataset_file_downloads')
        request=ApiDownloadDatasetRequest()
        request.owner_slug,request.dataset_slug=ref.split('/')
        request.dataset_version_number=1
        write(out/'DOWNLOAD_REQUEST.json',dict(ref=ref,version=1,
            format='Whole native dataset ZIP, file_name unset',expected_files=prepared['files'],
            logical_downloads=1,extra_private_mutations=0,automatic_retry=False,
            failed_individual_attempt_remains_counted=True,network_proxy_settings_modified=False))
        archive=out/'PRIVATE_VERSION1_ALL_FILES.zip'
        with api.build_kaggle_client() as sdk:
            response=sdk.datasets.dataset_api_client.download_dataset(request)
            response.raise_for_status()
            write(out/'DOWNLOAD_HEADERS_RECEIVED.json',dict(status=response.status_code,
                final_host=urlsplit(response.url).hostname,content_type=response.headers.get('Content-Type'),
                content_length=response.headers.get('Content-Length'),signed_URL_retained=False))
            stage='STREAM_NATIVE_ARCHIVE_BYTES'
            total=0
            with archive.open('xb') as stream:
                for block in response.iter_content(1048576):
                    total+=len(block)
                    maximum=r['private_delivery']['head_upload_bytes' if head else 'initial_upload_bytes']
                    if total>maximum:raise MemoryError('Original approved private transfer envelope')
                    stream.write(block)
        stage='EXACT_ALL_FIVE_REMOTE_MEMBER_BYTES'
        members=archive_members(archive)
        if members!=prepared['files']:raise ValueError('Whole native ZIP must contain all five exact original files, no substitutions')
        target=out/'verified_files';target.mkdir()
        extract_exact(archive,target,members,time.monotonic()+30)
        verified=dict(status='PRIVATE_DATASET_ACTUAL_BYTES_VERIFIED',ref=ref,
            private=True,version=1,files=members,archive_identity=fp(archive),
            transport='One native whole-version ZIP; every exact extracted member hash verified',
            new_dataset_create_calls=0,extra_resources=False,new_model_calls=0,GPU_starts=0)
        write(out/'DATASET_VERIFIED.json',verified)
        write(verified_pointer,dict(receipt_path=(out/'DATASET_VERIFIED.json').relative_to(ROOT).as_posix(),
            identity=fp(out/'DATASET_VERIFIED.json'),native_archive_closed_member_verification=True))
        # Only new redundant verification copies; the original upload package
        # and the new closed native ZIP remain available with exact hashes.
        for name in members:(target/name).unlink()
        if head:
            pointer=read(base/'HEAD_DOWNLOAD_POINTER.json')
            if fp(absolute(pointer['bundle']))!=prepared['original_bundle_identity']:raise ValueError('Canonical head archive is preserved')
            (base/'head_dependency/C3_ACCEPTED_HEAD.bin').unlink()
            archive.unlink()  # Only the new large redundant transport copy.
        return verified
    except BaseException as exc:
        write(out/'TRANSPORT_ERROR.json',dict(stage=stage,type=type(exc).__name__,detail=redact(exc),
            HTTP_status=getattr(response,'status_code',None),automatic_retry=False,
            dataset_not_recreated=True,new_model_calls=0,GPU_starts=0))
        raise
    finally:
        if response is not None:response.close()


def worker(args):
    from pollux.quality_recovery import r1_main40_saved_exact_recovery_v12_job as job
    from pollux.quality_recovery.r1_main40_cold_v13_observer import affinity_one
    job.join(args.guardian_pid,args.guardian_creation,args.job_handle);affinity_one()
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
    def forbid(event,values):
        if event=='import' and values[0].split('.')[0]=='torch':raise PermissionError('No model runtime in private transport')
    sys.addaudithook(forbid)
    from pollux.quality_recovery.c3.contract import write,read
    _,r=authority();out=Path(args.output)
    if read(out/'START.json')['monotonic']!=args.start:raise PermissionError('Original supervised clock')
    status='PASS';error=None;result=None
    try:result=create_head(r,out) if args.phase=='head_create' else readback(r,out,args.phase)
    except BaseException as exc:status='STOPPED';error=dict(type=type(exc).__name__,detail='See sanitized TRANSPORT_ERROR.json')
    write(out/'WORKER_RESULT.json',dict(status=status,phase=args.phase,result=result,error=error,
        seconds=time.monotonic()-args.start,new_model_calls=0,source_array_loads=0,GPU_starts=0))
    return 0 if status=='PASS' else 1


def supervise(args):
    from pollux.quality_recovery.c3.contract import read,write,absolute,fp
    from pollux.quality_recovery import r1_main40_saved_exact_recovery_v12_job as job
    from pollux.quality_recovery.r1_main40_cold_v13_observer import affinity_one,memory
    started=time.monotonic();p,r=authority();affinity_one();base=absolute(r['local_base']);roles=base/'local_roles'
    previous=[read(x) for x in roles.glob('*/TERMINAL.json')]
    if len(previous)!=len(list(roles.glob('*/START.json'))):raise PermissionError('No unclosed local operation')
    if any(x.get('transport_operator') and x.get('phase')==args.phase for x in previous):raise PermissionError('One operator continuation per planned role, no automatic retry')
    cap=r['local']['administration_seconds'][args.phase]
    used=sum(x['whole_seconds'] for x in previous)+r['local']['pregrant_software_reserve_seconds']
    if used+cap>r['local']['aggregate_active_seconds']-r['local']['reserved_saved_closure_seconds']:raise TimeoutError('Keep whole original local budget')
    if sum(x.get('phase')==args.phase for x in previous)>=r['local']['administration_call_caps'][args.phase]:
        raise PermissionError('Original readback attempt limit')
    out=roles/(f'{len(previous)+1:02d}_'+args.phase+'_archive');out.mkdir(exist_ok=False)
    write(out/'START.json',dict(monotonic=started,UTC=datetime.now(timezone.utc).isoformat(),phase=args.phase,
        resource_identity=r['self_identity'],operator_identity=fp(Path(__file__)),cap=cap,prior_seconds=used))
    handle=job.create();proc=None;reason=None;peak=0
    try:
        command=[sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'worker','--output',str(out),
            '--phase',args.phase,
            '--start',str(started),'--guardian-pid',str(os.getpid()),'--guardian-creation',str(job.creation()),'--job-handle',str(handle)]
        with (out/'STDOUT.txt').open('xb') as stdout,(out/'STDERR.txt').open('xb') as stderr:
            proc=subprocess.Popen(command,cwd=ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
            while proc.poll() is None:
                peak=max(peak,memory()['working_set_bytes'])
                if peak>r['supervisor_RSS_bytes']:reason='Original128MiB supervisor';break
                if time.monotonic()-started>=cap-5:reason='Original readback deadline';break
                if sum(x.stat().st_size for name in r['local_working_roots'] for x in absolute(name).rglob('*') if x.is_file())>r['local']['working_bytes']:
                    reason='Original2GiB working storage';break
                time.sleep(.1)
            if reason:job.terminate(handle)
            proc.wait(timeout=3)
    finally:
        if proc is not None and proc.poll() is None:job.terminate(handle);proc.wait(timeout=3)
        job.close(handle)
    native=read(out/'WORKER_RESULT.json') if (out/'WORKER_RESULT.json').is_file() else None
    status='PASS' if not reason and proc is not None and proc.returncode==0 and native and native['status']=='PASS' else 'STOPPED'
    write(out/'FINAL_SEAL.json',dict(status=status,files={x.name:fp(x) for x in out.iterdir() if x.is_file()},process_group_closed=True))
    result=dict(status=status,phase=args.phase,transport_operator=True,whole_seconds=time.monotonic()-started,
        cap=cap,cumulative_active_seconds=used+time.monotonic()-started,reason=reason,supervisor_peak_RSS=peak,
        seal=fp(out/'FINAL_SEAL.json'),new_model_calls=0,GPU_starts=0)
    write(out/'TERMINAL.json',result);print(json.dumps(result));return 0 if status=='PASS' else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['run','worker'])
    parser.add_argument('--phase',choices=['asset_verify','head_create','head_verify'],default='asset_verify')
    parser.add_argument('--output');parser.add_argument('--start',type=float)
    for key in ('guardian-pid','guardian-creation','job-handle'):parser.add_argument('--'+key,type=int)
    arguments=parser.parse_args();raise SystemExit(worker(arguments) if arguments.mode=='worker' else supervise(arguments))
