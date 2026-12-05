"""Bind the actual provider-created C3 URI; never republish or start a GPU.

Kaggle derives a new slug from the title even if the requested id differs.
The returned URI is only accepted after exact source/settings verification.
All request/time/storage limits and scientific bytes remain the original ones.
"""
import argparse
import copy
from datetime import datetime,timezone
import hashlib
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
from pollux.quality_recovery.c3.contract import read,write,fp,absolute


def created_ref(url,owner):
    parsed=urlsplit(url)
    parts=parsed.path.strip('/').split('/')
    if (parsed.scheme!='https' or parsed.hostname not in ('www.kaggle.com','kaggle.com') or
            parsed.query or parsed.fragment or len(parts)!=3 or parts[:2]!=['code',owner] or
            not re.fullmatch(r'[A-Za-z0-9_-]+',parts[2])):
        raise PermissionError('Actual returned notebook must remain with the exact approved private owner')
    return '/'.join(parts[1:])


def admitted():
    from scripts.c3_kaggle import admitted as original
    r,g=original();cfg=ROOT/'configs/quality_recovery/c3_20261130_r1'
    plan=read(cfg/'C3_CANONICAL_ROUTE_OPERATIONAL_ACCOUNT.json')
    if (plan['operator_identity']!=fp(Path(__file__)) or plan['main_resource_identity']!=r['self_identity'] or
            plan['main_grant_identity']!=fp(absolute(r['grant_path'])) or
            plan['transport_dependency_identity']!=fp(ROOT/'scripts/c3_transport_completion.py') or
            plan['additional_resources'] is not False):
        raise PermissionError('Exact provider-routing continuation under the existing main grant')
    return r,g


def route(r,phase):
    base=absolute(r['local_base']);published=read(base/'delivery_granted'/(phase+'_PUSH_RESPONSE.json'))
    result=copy.deepcopy(r)
    result['notebooks'][phase]=created_ref(published['url'],r['private_delivery']['owner'])
    return result,published


def output_pair(files,phase):
    wanted={'C3_'+phase.upper()+'_OUTPUT_BUNDLE.zip','C3_'+phase.upper()+'_EXPORT_RECEIPT.json'}
    selected=[item for item in files if Path(item.file_name).name in wanted]
    if len(selected)!=2 or {Path(item.file_name).name for item in selected}!=wanted:
        raise PermissionError('Exact unique native export pair required; no speculative paging or downloads')
    return selected


def forensic_authority():
    """A separate exact grant is mandatory after the one download role stopped."""
    cfg=ROOT/'configs/quality_recovery/c3_20261130_r1'
    packet=cfg/'C3_V2_FAILURE_READBACK_ONLY_PACKET.json'
    decision=read(cfg/'owner_decisions/C3_V2_FAILURE_READBACK_ONLY.json')
    amendment=read(packet)
    if (decision.get('status')!='GRANTED' or decision.get('packet_identity')!=fp(packet) or
            not decision.get('raw_reply') or decision.get('readback_only') is not True or
            amendment['operator_identity']!=fp(Path(__file__)) or
            amendment['main_resource_identity']!=fp(cfg/'C3_MAIN_RESOURCE_PACKET.json') or
            amendment['GPU_starts']!=0 or amendment['training_operations']!=0):
        raise PermissionError('Fresh exact readback-only amendment required; no scientific retry authority')
    return amendment


def failure_archive_members(data,amendment):
    """Closed sealed-member check using bytes only; no tensor or array loads."""
    import io
    import zipfile
    prefix=amendment['native_output_prefix']
    seal_name=prefix+'/head_control/FINAL_SEAL.json'
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members=archive.infolist()
        if (len(members)>amendment['maximum_archive_members'] or
                sum(item.file_size for item in members)>amendment['maximum_uncompressed_bytes'] or
                len({item.filename for item in members})!=len(members)):
            raise PermissionError('Exact bounded unique native ZIP membership')
        seal_bytes=archive.read(seal_name)
        identity=lambda value:dict(bytes=len(value),sha256=hashlib.sha256(value).hexdigest())
        if identity(seal_bytes)!=amendment['expected_native_seal_identity']:
            raise PermissionError('Original logged native seal identity')
        seal=json.loads(seal_bytes)
        if seal['status']!='C3_TECHNICAL_STOP' or seal['phase']!='head':
            raise PermissionError('Failure forensic route cannot qualify a trained head')
        expected={prefix+'/'+name for name in seal['files']}|{seal_name}
        if set(item.filename for item in members)!=expected:
            raise PermissionError('No unsealed or omitted native archive member')
        result={}
        for name,want in seal['files'].items():
            rel=Path(name)
            if (rel.is_absolute() or '..' in rel.parts or '\\' in name or ':' in name or
                    any(part in ('DEV','FINAL') for part in rel.parts)):
                raise PermissionError('Native relative readback-only path')
            value=archive.read(prefix+'/'+name)
            if identity(value)!=want:raise PermissionError('Native sealed member byte identity')
            result[name]=value
        result['head_control/FINAL_SEAL.json']=seal_bytes
        return result


def failure_readback(api,r,out):
    from scripts import c3_kaggle as k
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
    amendment=forensic_authority()
    for name,want in amendment['prerequisite_identities'].items():
        if fp(absolute(name))!=want:raise PermissionError('Exact completed version2 source/log prerequisites')
    request=ApiDownloadKernelOutputRequest()
    request.owner_slug,request.kernel_slug=amendment['canonical_kernel'].split('/')
    request.version_number=amendment['version']
    request.file_path=amendment['native_bundle_provider_path']
    k.reserve(r,'kernel_output_file_downloads')
    write(out/'FAILURE_READBACK_REQUEST.json',dict(canonical_kernel=amendment['canonical_kernel'],
        version=request.version_number,file_path=request.file_path,metadata_calls=0,file_downloads=1,
        packet_identity=fp(ROOT/'configs/quality_recovery/c3_20261130_r1/C3_V2_FAILURE_READBACK_ONLY_PACKET.json')))
    target=out/'C3_HEAD_OUTPUT_BUNDLE.zip'
    with api.build_kaggle_client() as sdk:
        response=sdk.kernels.kernels_api_client.download_kernel_output(request)
        try:
            response.raise_for_status()
            with target.open('xb') as stream:
                total=0
                for block in response.iter_content(65536):
                    total+=len(block)
                    if total>amendment['maximum_download_bytes']:raise MemoryError('Readback-only exact file cap')
                    stream.write(block)
        finally:response.close()
    if fp(target)!=amendment['expected_native_bundle_identity']:
        raise PermissionError('Exact original provider-log bundle identity')
    members=failure_archive_members(target.read_bytes(),amendment)
    native=out/'native_failure'
    for name,value in members.items():
        destination=native/name
        if not destination.resolve().is_relative_to(native.resolve()):raise PermissionError('No path escape')
        destination.parent.mkdir(parents=True,exist_ok=True)
        with destination.open('xb') as stream:stream.write(value)
    result=dict(status='C3_V2_FAILURE_NATIVE_BYTES_VERIFIED_ONLY',native_bundle_identity=fp(target),
        sealed_members=len(members),native_root=native.relative_to(ROOT).as_posix(),
        original_download_stop_preserved=True,new_training_operations=0,GPU_starts=0,
        C3_head_accepted=False,amendment_identity=fp(ROOT/'configs/quality_recovery/c3_20261130_r1/C3_V2_FAILURE_READBACK_ONLY_PACKET.json'))
    write(out/'FAILURE_READBACK_VERIFICATION.json',result)
    return result


def output_metadata(api,r,phase,version,out):
    """One counted metadata read; no paging, file transfer or GPU action."""
    from scripts import c3_kaggle as k
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    k.reserve(r,'kernel_output_metadata_reads');request=ApiListKernelSessionOutputRequest()
    request.user_name,request.kernel_slug=r['notebooks'][phase].split('/')
    request.version_label=api._kernel_version_label(str(version));request.page_size=100
    write(out/'OUTPUT_METADATA_REQUEST.json',dict(actual_kernel=r['notebooks'][phase],version=version,
        requested_page_size=100,metadata_calls=1,paging_calls=0,file_downloads=0))
    try:
        with api.build_kaggle_client() as sdk:saved=sdk.kernels.kernels_api_client.list_kernel_session_output(request)
    except BaseException as exc:
        from c3_transport_completion import redact
        response=getattr(exc,'response',None)
        write(out/'OUTPUT_METADATA_HTTP_ERROR.json',dict(type=type(exc).__name__,detail=redact(exc),
            status_code=getattr(response,'status_code',None),
            response_body=redact(response.text) if response is not None else 'NOT_CAPTURED'))
        raise
    if saved.log:
        from dotenv import dotenv_values
        text=saved.log
        for key,value in dotenv_values(ROOT/'.env',interpolate=False).items():
            if value and len(value)>8 and any(k in key.upper() for k in ('TOKEN','KEY','SECRET','PASSWORD')):text=text.replace(value,'[REDACTED]')
        text=re.sub(r'https?://[^\s\"\']+','[REMOTE_URL_REDACTED]',text)
        encoded=text.encode('utf-8');limit=r['private_delivery']['provider_log_bytes']
        log_metadata=dict(sanitized_bytes=len(encoded),retained_complete=len(encoded)<=limit,maximum_retained_bytes=limit)
        if len(encoded)>limit:encoded=encoded[:limit//2]+b'\n[EXPLICIT MIDDLE TRUNCATION]\n'+encoded[-(limit//2-64):]
        with (out/'PROVIDER_LOG.txt').open('xb') as stream:stream.write(encoded)
        write(out/'PROVIDER_LOG_METADATA.json',log_metadata)
    write(out/'OUTPUT_METADATA_SUMMARY.json',dict(actual_kernel=r['notebooks'][phase],version=version,
        requested_page_size=100,returned_files=len(saved.files or []),
        file_names=[item.file_name for item in saved.files or []],
        entire_provider_listing_complete=not bool(saved.next_page_token),
        extra_page_requests=0,signed_URLs_disclosed=False,provider_log_present=bool(saved.log)))
    return saved


def download_pair(api,r,phase,version,out):
    """One metadata request for required exports, not the entire output tree."""
    import requests
    from scripts import c3_kaggle as k
    saved=output_metadata(api,r,phase,version,out)
    # The required bundle and receipt may be complete even when the unrelated
    # expanded source/input tree has another page. Native ZIP membership and
    # hashes, not completeness of that unrelated listing, establish the export.
    selected=output_pair(saved.files or [],phase)
    write(out/'REQUIRED_EXPORT_PAIR_METADATA.json',dict(actual_kernel=r['notebooks'][phase],version=version,
        requested_page_size=100,returned_files=len(saved.files or []),required_export_pair_complete=True,
        entire_provider_listing_complete=not bool(saved.next_page_token),extra_page_requests=0,
        selected_names=[item.file_name for item in selected],signed_URLs_disclosed=False))
    identities={}
    for item in selected:
        k.reserve(r,'kernel_output_file_downloads')
        name=Path(item.file_name).name;total=0
        with requests.get(item.url,stream=True,timeout=(10,60)) as response:
            response.raise_for_status()
            with (out/name).open('xb') as stream:
                for block in response.iter_content(1048576):
                    total+=len(block)
                    if total>r['private_delivery']['output_download_bytes_each']:raise MemoryError('Original exact native-output download cap')
                    stream.write(block)
        identities[name]=fp(out/name)
    write(out/'DOWNLOAD_RECEIPT.json',dict(status='ONE_EXACT_NATIVE_OUTPUT_PAIR_DOWNLOADED',phase=phase,version=version,
        actual_canonical_kernel=r['notebooks'][phase],files=identities,GPU_starts=0,new_model_calls=0))
    return identities


def inspect(api,r,phase,out,version=None):
    from scripts import c3_kaggle as k
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest,ApiGetKernelSessionStatusRequest
    routed,published=route(r,phase);actual=routed['notebooks'][phase]
    base=absolute(r['local_base']);prepared=read(base/'delivery_granted/PREPARATION.json')['notebooks'][phase]
    k.reserve(r,'kernel_source_reads');request=ApiGetKernelRequest()
    request.user_name,request.kernel_slug=actual.split('/')
    if version is not None:request.version_label=api._kernel_version_label(str(version))
    with api.build_kaggle_client() as sdk:response=sdk.kernels.kernels_api_client.get_kernel(request)
    metadata=response.metadata;nb=json.loads(response.blob.source)
    source=''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
    exact=(hashlib.sha256(source.encode()).hexdigest()==prepared['source_sha256'] and
        len(nb['cells'])==17 and sum(c['cell_type']=='code' for c in nb['cells'])==8 and
        metadata.is_private and metadata.enable_gpu and not metadata.enable_tpu and not metadata.enable_internet and
        metadata.machine_shape=='NvidiaTeslaT4' and metadata.docker_image==r['docker_image'] and
        list(metadata.dataset_data_sources)==prepared['sources'])
    if not exact:raise PermissionError('Actual created notebook must contain the exact approved source/settings/data')
    number=metadata.current_version_number if version is None else int(version)
    if version is not None and metadata.current_version_number!=number:
        raise PermissionError('Returned current-version metadata cannot prove the requested version')
    k.reserve(r,'kernel_status_reads');status_request=ApiGetKernelSessionStatusRequest()
    status_request.user_name,status_request.kernel_slug=actual.split('/')
    status_request.version_label=api._kernel_version_label(str(number))
    with api.build_kaggle_client() as sdk:status=sdk.kernels.kernels_api_client.get_kernel_session_status(status_request)
    quota=k.quota(api,r,out,'ACTUAL_CREATED_NOTEBOOK')
    record=dict(status='EXACT_CANONICAL_C3_READBACK',UTC=datetime.now(timezone.utc).isoformat(),phase=phase,
        canonical_kernel=actual,canonical_numeric_id=metadata.id,requested_intent_ref=r['notebooks'][phase],
        source_version_selector='LATEST' if version is None else request.version_label,
        version=number,publisher_saved_version=published['version'],provider_status=status.status.name,
        exact_source_and_settings=True,source_sha256=prepared['source_sha256'],code_cells=8,all_cells=17,
        role_nonce=r['role_nonces'][phase],private=True,internet=False,pinned_image=metadata.docker_image,
        provider_execution_type='NOT_EXPOSED_BY_STATUS_ENDPOINT',publisher_no_run_requested=True,
        agent_GPU_starts=0,agent_provider_cancellations=0,exact_version_bill='NOT_MEASURED',
        quota_observation=quota,active_overlap=quota['reserved_seconds']!=0 if isinstance(quota['reserved_seconds'],(int,float)) else 'NOT_MEASURED',
        provider_slug_resolution='Actual create response plus matching source/settings; no second publication',
        canonical_route_is_delivery_metadata_not_scientific_change=True)
    write(out/'NOTEBOOK_READBACK.json',record)
    binding=base/('C3_'+phase.upper()+'_ACTUAL_ROUTE.json')
    if binding.exists():
        old=read(binding)
        if (old['actual_ref']!=actual or old['numeric_id']!=metadata.id or old['source_sha256']!=record['source_sha256']):
            raise PermissionError('Canonical source identity drift')
    else:
        write(binding,dict(actual_ref=actual,numeric_id=metadata.id,intended_ref=r['notebooks'][phase],
            source_sha256=record['source_sha256'],resource_identity=r['self_identity'],first_verified_version=number,
            create_response_identity=fp(base/'delivery_granted'/(phase+'_PUSH_RESPONSE.json'))))
    return record,routed


def operation(phase,out,version,metadata_only=False,forensic_download=False):
    from scripts import c3_kaggle as k
    from pollux.quality_recovery.c3.delivery import accept_head,accept_tail
    r,g=admitted();base=absolute(r['local_base']);kind,role=phase.split('_',1)
    routed,published=route(r,role)
    if forensic_download:
        if phase!='download_head' or metadata_only:raise PermissionError('Readback-only exact head role')
        return failure_readback(k.client(r),r,out)
    if metadata_only:
        if phase!='inspect_head' or version is None or version<=published['version']:
            raise PermissionError('Metadata-only diagnosis of the completed owner-run head only')
        observations=[read(path) for path in (base/'local_roles').glob('*/NOTEBOOK_READBACK.json')]
        if not any(row['canonical_kernel']==routed['notebooks'][role] and row['version']==version and
                   row['provider_status']=='COMPLETE' and row['active_overlap'] is False and
                   row['exact_source_and_settings'] is True for row in observations):
            raise PermissionError('Existing exact terminal owner-run readback required')
        output_metadata(k.client(r),routed,role,version,out)
        return dict(status='ONE_COUNTED_METADATA_ONLY_DIAGNOSTIC',version=version,
            file_downloads=0,GPU_starts=0,new_model_calls=0,
            original_download_head_attempt_not_retried=True)
    if kind=='accept':
        prior=read(base/(role.upper()+'_DOWNLOAD_POINTER.json'))
        values=(routed,absolute(prior['bundle']),absolute(prior['exported']),absolute(prior['readback']))
        if role=='head':return accept_head(*values,ROOT,absolute(r['head_acceptance_path']))
        result=accept_tail(*values,ROOT,absolute(r['head_acceptance_path']),out)
        write(base/'TAIL_NATIVE_ACCEPTANCE_POINTER.json',dict(path=(out/'TAIL_NATIVE_ACCEPTANCE.json').relative_to(ROOT).as_posix(),identity=fp(out/'TAIL_NATIVE_ACCEPTANCE.json')))
        return result
    api=k.client(r)
    observed,routed=inspect(api,r,role,out,version)
    if kind=='inspect':return observed
    if kind!='download' or version is None or version<=published['version']:
        raise PermissionError('Only the actual owner-run version, never empty publisher quick-save output')
    if observed['provider_status']!='COMPLETE' or observed['active_overlap'] is not False:
        raise PermissionError('Actual complete owner-run output and closed active overlap')
    result=download_pair(api,routed,role,version,out)
    write(base/(role.upper()+'_DOWNLOAD_POINTER.json'),dict(
        bundle=(out/('C3_'+role.upper()+'_OUTPUT_BUNDLE.zip')).relative_to(ROOT).as_posix(),
        exported=(out/('C3_'+role.upper()+'_EXPORT_RECEIPT.json')).relative_to(ROOT).as_posix(),
        readback=(out/'NOTEBOOK_READBACK.json').relative_to(ROOT).as_posix(),version=version,actual_canonical_ref=routed['notebooks'][role]))
    return result


def worker(args):
    from pollux.quality_recovery import r1_main40_saved_exact_recovery_v12_job as job
    from pollux.quality_recovery.r1_main40_cold_v13_observer import affinity_one
    from c3_transport_completion import redact
    job.join(args.guardian_pid,args.guardian_creation,args.job_handle);affinity_one()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    def forbid(event,values):
        if event=='import' and values[0].split('.')[0]=='torch':raise PermissionError('No model runtime in metadata routing')
    sys.addaudithook(forbid);out=Path(args.output);status='PASS';result=None;error=None
    if read(out/'START.json')['monotonic']!=args.start:raise PermissionError('Original supervised clock')
    try:result=operation(args.phase,out,args.version,args.metadata_only,args.forensic_download)
    except BaseException as exc:
        status='STOPPED';error=dict(type=type(exc).__name__,detail=redact(exc))
    write(out/'WORKER_RESULT.json',dict(status=status,phase=args.phase,result=result,error=error,
        seconds=time.monotonic()-args.start,new_model_calls=0,GPU_starts=0))
    return 0 if status=='PASS' else 1


def supervise(args):
    from pollux.quality_recovery import r1_main40_saved_exact_recovery_v12_job as job
    from pollux.quality_recovery.r1_main40_cold_v13_observer import affinity_one,memory
    started=time.monotonic();r,g=admitted();affinity_one();plan=r['local'];roles=absolute(r['local_base'])/'local_roles'
    if args.forensic_download:
        amendment=forensic_authority()
        if args.phase!='download_head' or args.metadata_only:raise PermissionError('Only exact readback amendment')
        plan=copy.deepcopy(plan)
        plan['administration_call_caps']['download_head']=amendment['amended_download_head_role_count']
        plan['administration_seconds']['download_head']=amendment['whole_CPU_seconds']
    previous=[read(p) for p in roles.glob('*/TERMINAL.json')]
    if len(previous)!=len(list(roles.glob('*/START.json'))):raise PermissionError('No unclosed local process')
    repeated=sum(v.get('phase')==args.phase for v in previous)
    if repeated>=plan['administration_call_caps'][args.phase]:raise PermissionError('Original role request count')
    cap=plan['administration_seconds'][args.phase];used=sum(v['whole_seconds'] for v in previous)+plan['pregrant_software_reserve_seconds']
    if used+cap>plan['aggregate_active_seconds']-plan['reserved_saved_closure_seconds']:raise TimeoutError('Whole original local account')
    out=roles/(f'{len(previous)+1:02d}_'+args.phase+'_actual_route');out.mkdir(exist_ok=False)
    write(out/'START.json',dict(monotonic=started,phase=args.phase,UTC=datetime.now(timezone.utc).isoformat(),resource_identity=r['self_identity'],cap=cap))
    handle=job.create();proc=None;reason=None;peak=0
    try:
        command=[sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'worker','--phase',args.phase,
            '--output',str(out),'--start',str(started),'--guardian-pid',str(os.getpid()),'--guardian-creation',str(job.creation()),'--job-handle',str(handle)]
        if args.version is not None:command.extend(['--version',str(args.version)])
        if args.metadata_only:command.append('--metadata-only')
        if args.forensic_download:command.append('--forensic-download')
        with (out/'STDOUT.txt').open('xb') as stdout,(out/'STDERR.txt').open('xb') as stderr:
            proc=subprocess.Popen(command,cwd=ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
            while proc.poll() is None:
                peak=max(peak,memory()['working_set_bytes'])
                if peak>r['supervisor_RSS_bytes']:reason='Original128MiB supervisor';break
                if time.monotonic()-started>=cap-5:reason='Original role deadline';break
                if sum(p.stat().st_size for name in r['local_working_roots'] for p in absolute(name).rglob('*') if p.is_file())>plan['working_bytes']:
                    reason='Original2GiB working storage';break
                time.sleep(.1)
            if reason:job.terminate(handle)
            proc.wait(timeout=3)
    finally:
        if proc is not None and proc.poll() is None:job.terminate(handle);proc.wait(timeout=3)
        job.close(handle)
    native=read(out/'WORKER_RESULT.json') if (out/'WORKER_RESULT.json').is_file() else None
    status='PASS' if not reason and proc is not None and proc.returncode==0 and native and native['status']=='PASS' else 'STOPPED'
    write(out/'FINAL_SEAL.json',dict(status=status,files={p.name:fp(p) for p in out.iterdir() if p.is_file()},process_group_closed=True))
    terminal=dict(status=status,phase=args.phase,whole_seconds=time.monotonic()-started,cap=cap,
        cumulative_active_seconds=used+time.monotonic()-started,reason=reason,supervisor_peak_RSS=peak,
        seal=fp(out/'FINAL_SEAL.json'),new_model_calls=0,GPU_starts=0)
    write(out/'TERMINAL.json',terminal);print(json.dumps(terminal));return 0 if status=='PASS' else 1


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','worker'])
    p.add_argument('--phase',choices=['inspect_head','inspect_tail','download_head','download_tail','accept_head','accept_tail'],required=True)
    p.add_argument('--version',type=int);p.add_argument('--output');p.add_argument('--start',type=float)
    p.add_argument('--metadata-only',action='store_true')
    p.add_argument('--forensic-download',action='store_true')
    for name in ('guardian-pid','guardian-creation','job-handle'):p.add_argument('--'+name,type=int)
    args=p.parse_args();raise SystemExit(worker(args) if args.mode=='worker' else supervise(args))
