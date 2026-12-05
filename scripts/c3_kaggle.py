"""Exact private C3 no_run delivery and bounded readback; never GPU start/cancel.

No credentials or provider client are accessed on import. Every remote operation
is reserved before its single request under the new owner-bound main packet.
"""
from datetime import datetime,timezone
from pathlib import Path
import contextlib
import io
import json
import os
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from pollux.quality_recovery.c3.contract import authority,absolute,read,write,fp
CFG=ROOT/'configs/quality_recovery/c3_20261130_r1'


def admitted():
    return authority(CFG/'C3_MAIN_RESOURCE_PACKET.json',CFG/'owner_decisions/C3_MAIN.json',numerical=False)


def reserve(r,name,count=1):
    journal=absolute(r['local_base'])/'ADMIN_REQUESTS.log'
    cumulative={}
    if journal.exists():
        for line in journal.read_text('utf-8').splitlines():cumulative=json.loads(line)['cumulative']
    if name not in r['API_caps'] or cumulative.get(name,0)+count>r['API_caps'][name]:
        raise PermissionError('Exact C3 administration request cap: '+name)
    cumulative[name]=cumulative.get(name,0)+count
    with journal.open('ab',buffering=0) as stream:
        stream.write((json.dumps(dict(UTC=datetime.now(timezone.utc).isoformat(),operation=name,
            count=count,cumulative=cumulative))+'\n').encode())


def client(r):
    from dotenv import dotenv_values
    values=dotenv_values(ROOT/'.env',interpolate=False)
    auth=absolute(r['local_base'])/'authentication';auth.mkdir(exist_ok=True)
    os.environ['KAGGLE_CONFIG_DIR']=str(auth)
    os.environ['KAGGLE_API_TOKEN']=values['KAGGLE_API_TOKEN']
    os.environ.pop('KAGGLE_KEY',None);os.environ.pop('KAGGLE_USERNAME',None)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi();api.authenticate()
    return api


def quota(api,r,out,label):
    reserve(r,'quota_reads')
    q=api.quota_view().gpu_quota
    if q is None or q.time_used is None or q.total_time_allowed is None:
        raise PermissionError('Actual current GPU quota unavailable; no zero/free-quota assumption')
    record=dict(UTC=datetime.now(timezone.utc).isoformat(),used_seconds=q.time_used.total_seconds(),
        allowed_seconds=q.total_time_allowed.total_seconds(),
        reserved_seconds=q.time_reserved.total_seconds() if q.time_reserved is not None else 'NOT_MEASURED',
        paid_scaling=q.is_pay_to_scale_enabled,
        provider_units_are_not_allocated_device_seconds=True,exact_version_bill='NOT_MEASURED')
    write(out/(label+'_QUOTA.json'),record)
    if q.is_pay_to_scale_enabled:raise PermissionError('No paid scaling/purchase in the C3 packet')
    return record


def metadata(api,r,ref):
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
    reserve(r,'dataset_metadata_reads');q=ApiGetDatasetRequest();q.owner_slug,q.dataset_slug=ref.split('/')
    with api.build_kaggle_client() as sdk:d=sdk.datasets.dataset_api_client.get_dataset(q)
    if d.ref!=ref or not d.is_private or d.current_version_number!=1:
        raise PermissionError('Exact private version1 source required')
    return dict(ref=d.ref,private=True,version=1)


def prepare(r,g,out):
    base=absolute(r['local_base']);delivery=base/'delivery_granted'
    if delivery.exists():raise PermissionError('One private package; inspect actual saved state rather than rebuild')
    source=read(absolute(r['bridge_result_path']))
    if source['status']!='EXACT_R4_SOURCE_CACHE_BRIDGE_ADMITTED' or source['resource_identity']!=r['self_identity']:
        raise PermissionError('Actual one-pass source/cache admission required before delivery')
    software=read(absolute(r['software_receipt_path']))
    if software['status']!='C3_NON_NEURAL_SOFTWARE_CHECKS_PASS' or software['new_model_calls']!=0:
        raise PermissionError('Actual non-neural software checks before private transfer')
    if fp(absolute(r['software_receipt_path']))!=r['software_receipt_identity']:
        raise PermissionError('Exact software receipt')
    for name,want in software['checked_file_identities'].items():
        if fp(absolute(name))!=want:raise PermissionError('Changed software after checks: '+name)
    assets=delivery/'asset';assets.mkdir(parents=True)
    shutil.copyfile(absolute(r['code_archive_path']),assets/'C3_CODE.bin')
    if fp(assets/'C3_CODE.bin')!=r['code_archive_identity']:raise ValueError('Exact frozen code archive')
    code_members=read(absolute(r['code_binding_path']))['files'].copy()
    code_members[r['code_binding_path']]=r['code_binding_identity']
    auxiliary={name:want for name,want in r['input_identities'].items()
        if name not in r['train_input_identities'] and name not in code_members}
    auxiliary[r['bridge_result_path']]=fp(absolute(r['bridge_result_path']))
    with zipfile.ZipFile(assets/'C3_INPUTS.bin','x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for name,want in sorted(auxiliary.items()):
            path=absolute(name)
            if fp(path)!=want:raise ValueError('Exact authorized existing source member')
            archive.write(path,name)
    write(assets/'C3_MANIFEST.json',dict(schema='C3_EXACT_PRIVATE_TRANSPORT_V1',code_members=code_members,
        train_members=r['train_input_identities'],auxiliary_members=auxiliary,
        auxiliary_archive_identity=fp(assets/'C3_INPUTS.bin'),new_source_collection=False,
        source_bridge_identity=auxiliary[r['bridge_result_path']],R4_frozen=True))
    shutil.copyfile(CFG/'C3_MAIN_RESOURCE_PACKET.json',assets/'C3_RESOURCE.json')
    shutil.copyfile(CFG/'owner_decisions/C3_MAIN.json',assets/'C3_OWNER_GRANT.json')
    files={p.name:fp(p) for p in assets.iterdir()}
    if sum(x['bytes'] for x in files.values())>r['private_delivery']['initial_upload_bytes']:
        raise MemoryError('Exact initial private transfer envelope')
    from dotenv import dotenv_values
    values=dotenv_values(ROOT/'.env',interpolate=False)
    secrets=[v.encode() for k,v in values.items() if v and len(v)>8 and any(s in k.upper() for s in ('TOKEN','SECRET','KEY','PASSWORD'))]
    for p in assets.glob('*.json'):
        if any(v in p.read_bytes() for v in secrets):raise PermissionError('Secret in private metadata')
    with zipfile.ZipFile(assets/'C3_CODE.bin') as archive:
        for name in archive.namelist():
            if any(v in archive.read(name) for v in secrets):raise PermissionError('Secret in private code')
    from pollux.quality_recovery.c3.notebook import make
    notebooks={}
    for phase in ('head','tail'):
        nb=delivery/phase;nb.mkdir()
        value=make(r,phase,files)
        (nb/'c3.ipynb').write_text(json.dumps(value,ensure_ascii=False,indent=1),encoding='utf-8')
        sources=[r['train_dataset'],r['private_delivery']['asset_dataset']]
        if phase=='tail':sources.append(r['private_delivery']['head_dataset'])
        write(nb/'kernel-metadata.json',dict(id=r['notebooks'][phase],title='Pollux C3 '+phase+' — FP32 Two T4',
            code_file='c3.ipynb',language='python',kernel_type='notebook',is_private=True,
            enable_gpu=True,enable_tpu=False,enable_internet=False,machine_shape='NvidiaTeslaT4',
            docker_image=r['docker_image'],dataset_sources=sources,kernel_sources=[],competition_sources=[],model_sources=[]))
        source=''.join(c['source'] for c in value['cells'] if c['cell_type']=='code')
        import hashlib
        notebooks[phase]=dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),sources=sources,
            code_cells=8,all_cells=17,role_nonce=r['role_nonces'][phase],canonical_kernel=r['notebooks'][phase])
    write(assets/'dataset-metadata.json',dict(id=r['private_delivery']['asset_dataset'],
        title='Pollux C3 Private R4 Inputs 20261130',licenses=[dict(name='other')],
        description='Exact owner-approved existing TRAIN metadata and qualified R4 weights/cache; private execution only.'))
    result=dict(status='EXACT_C3_PRIVATE_PACKAGE_PREPARED_NOT_RUN',files=files,notebooks=notebooks,
        initial_outgoing_bytes=sum(x['bytes'] for x in files.values()),agent_GPU_starts=0)
    write(delivery/'PREPARATION.json',result);return result


def create_dataset(api,r,directory,ref,out):
    reserve(r,'private_dataset_creates')
    write(out/'CREATE_REQUEST.json',dict(ref=ref,private=True,attempts=1,no_retry=True))
    response=api.dataset_create_new(str(directory),public=False,quiet=True,convert_to_csv=False)
    if response.error:raise RuntimeError('Private creation rejected; no retry or update of existing data')
    if response.ref!=ref:raise ValueError('Exact intended private owner/ref')
    result=dict(status='PRIVATE_CREATION_REQUESTED',ref=response.ref,url=response.url,provider_status=str(response.status))
    write(out/'CREATE_RESPONSE.json',result);return result


def verify_dataset(api,r,ref,directory,files,out):
    reserve(r,'dataset_status_reads')
    status=api.dataset_status(ref)
    if status!='ready':
        result=dict(status='PRIVATE_DATASET_PROCESSING',provider_status=status,no_recreation=True)
        write(out/'DATASET_STATUS.json',result);return result
    metadata(api,r,ref)
    reserve(r,'dataset_file_listing_reads');listing=api.dataset_list_files(ref)
    if listing.error_message or listing.next_page_token or {x.name:x.total_bytes for x in listing.dataset_files}!= {k:v['bytes'] for k,v in files.items()}:
        raise ValueError('Exact remote private regular file set and sizes')
    remote=out/'remote_bytes';remote.mkdir()
    for name,want in files.items():
        reserve(r,'dataset_file_downloads')
        api.dataset_download_file(ref+'/1',name,path=str(remote),quiet=True,force=False,unzip=True)
        if fp(remote/name)!=want:raise ValueError('Actual remote private member bytes')
        # Newly created transport-check copies are not scientific originals.
        # Keep exact receipts, not a redundant second copy of every upload.
        (remote/name).unlink()
    result=dict(status='PRIVATE_DATASET_ACTUAL_BYTES_VERIFIED',ref=ref,version=1,files=files)
    result['remote_download_copies']='Transient exact-hash verification; removed after comparison'
    write(out/'DATASET_VERIFIED.json',result);return result


def inspect(api,r,phase,out,*,version=None,quota_observation=False):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest,ApiGetKernelSessionStatusRequest
    base=absolute(r['local_base']);state=read(base/'delivery_granted/PREPARATION.json')['notebooks'][phase]
    reserve(r,'kernel_source_reads');q=ApiGetKernelRequest();q.user_name,q.kernel_slug=state['canonical_kernel'].split('/')
    if version is not None:q.version_label=api._kernel_version_label(str(version))
    with api.build_kaggle_client() as sdk:saved=sdk.kernels.kernels_api_client.get_kernel(q)
    m=saved.metadata;nb=json.loads(saved.blob.source)
    canonical=base/('C3_'+phase.upper()+'_CANONICAL_ID.json')
    if canonical.is_file() and read(canonical)['numeric_id']!=m.id:
        raise PermissionError('Canonical numeric notebook identity changed')
    source=''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
    import hashlib
    exact=(hashlib.sha256(source.encode()).hexdigest()==state['source_sha256'] and m.is_private and
        m.enable_gpu and not m.enable_internet and m.machine_shape=='NvidiaTeslaT4' and
        m.docker_image==r['docker_image'] and list(m.dataset_data_sources)==state['sources'])
    if not exact:raise PermissionError('Actual canonical C3 source/settings/data mismatch')
    number=m.current_version_number if version is None else int(version)
    if version is not None and m.current_version_number!=number:
        raise PermissionError('Returned version is not the explicitly requested actual version; no inferred routing')
    reserve(r,'kernel_status_reads');s=ApiGetKernelSessionStatusRequest()
    s.user_name,s.kernel_slug=q.user_name,q.kernel_slug;s.version_label=api._kernel_version_label(str(number))
    with api.build_kaggle_client() as sdk:status=sdk.kernels.kernels_api_client.get_kernel_session_status(s)
    result=dict(status='EXACT_CANONICAL_C3_READBACK',UTC=datetime.now(timezone.utc).isoformat(),
        phase=phase,canonical_kernel=state['canonical_kernel'],canonical_numeric_id=m.id,
        requested_version=version,returned_current_version=m.current_version_number,version=number,
        provider_status=status.status.name,exact_source_and_settings=exact,source_sha256=state['source_sha256'],
        role_nonce=state['role_nonce'],private=True,internet=False,pinned_image=m.docker_image,
        provider_execution_type='NOT_EXPOSED_BY_STATUS_ENDPOINT',publisher_no_run_requested=True,
        agent_GPU_starts=0,agent_provider_cancellations=0,exact_version_bill='NOT_MEASURED')
    publisher=read(base/'delivery_granted'/(phase+'_PUSH_RESPONSE.json'))
    result['publisher_saved_version']=publisher['version']
    result['expected_one_manual_version_lineage']=number in (publisher['version'],publisher['version']+1)
    if quota_observation:
        observed=quota(api,r,out,'ACTUAL_READBACK')
        result['quota_observation']=observed
        result['active_overlap']= observed['reserved_seconds']!=0 if isinstance(observed['reserved_seconds'],(int,float)) else 'NOT_MEASURED'
    write(out/'NOTEBOOK_READBACK.json',result)
    if not canonical.exists():write(canonical,dict(numeric_id=m.id,canonical_ref=state['canonical_kernel'],source_sha256=state['source_sha256']))
    if not result['expected_one_manual_version_lineage']:
        raise PermissionError('Unexpected intervening new C3 version; dependent execution waits for exact existing-evidence reconciliation')
    return result


def publish(api,r,phase,out):
    base=absolute(r['local_base']);delivery=base/'delivery_granted'
    state=read(delivery/'PREPARATION.json')
    if (delivery/(phase+'_PUSH_REQUEST.json')).exists():raise PermissionError('One no_run publication per role')
    if phase=='tail':
        accepted=read(absolute(r['head_acceptance_path']))
        if accepted['status']!='HEAD4096_SEALED_ACCEPTED_FOR_CONDITIONAL_TAIL':raise PermissionError('Actual head acceptance before tail publication')
    verified=base/'PRIVATE_ASSET_BYTES_VERIFIED.json'
    if not verified.is_file():raise PermissionError('Actual remote asset bytes before enabling')
    if phase=='tail' and not (base/'PRIVATE_HEAD_BYTES_VERIFIED.json').is_file():raise PermissionError('Actual remote accepted-head bytes before tail')
    observed=quota(api,r,out,'PRE_PUBLICATION')
    if observed['reserved_seconds']!=0:raise PermissionError('Current active quota reservation/unknown overlap; no enabling')
    metadata(api,r,r['train_dataset']);metadata(api,r,r['private_delivery']['asset_dataset'])
    if phase=='tail':metadata(api,r,r['private_delivery']['head_dataset'])
    reserve(r,'kernel_absence_listing_reads')
    owner,slug=r['notebooks'][phase].split('/')
    listing=api.kernels_list(user=owner,search=slug,page_size=100)
    if any(item.ref==r['notebooks'][phase] for item in listing):
        raise PermissionError('Do not overwrite an existing notebook; canonical C3 slug must be new')
    reserve(r,'private_no_run_pushes')
    write(delivery/(phase+'_PUSH_REQUEST.json'),dict(phase=phase,no_run=True,expected_source=state['notebooks'][phase],
        UTC=datetime.now(timezone.utc).isoformat(),GPU_start_requests=0))
    response=api.kernels_push(str(delivery/phase),timeout=30,no_run=True)
    write(delivery/(phase+'_PUSH_RESPONSE.json'),dict(version=response.version_number,url=response.url,no_run=True))
    if response.version_number!=1:raise PermissionError('New private notebook must return actual first version')
    return inspect(api,r,phase,out,version=response.version_number)


def download(api,r,phase,version,out):
    import requests
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    reserve(r,'kernel_output_metadata_reads');q=ApiListKernelSessionOutputRequest()
    q.user_name,q.kernel_slug=r['notebooks'][phase].split('/');q.version_label=api._kernel_version_label(str(version));q.page_size=100
    with api.build_kaggle_client() as sdk:saved=sdk.kernels.kernels_api_client.list_kernel_session_output(q)
    wanted={'C3_'+phase.upper()+'_OUTPUT_BUNDLE.zip','C3_'+phase.upper()+'_EXPORT_RECEIPT.json'}
    selected=[x for x in saved.files or [] if Path(x.file_name).name in wanted]
    if len(selected)!=2 or saved.next_page_token:raise PermissionError('One exact native output pair; no speculative paging/download')
    files={}
    for item in selected:
        reserve(r,'kernel_output_file_downloads')
        name=Path(item.file_name).name;target=out/name
        total=0
        with requests.get(item.url,stream=True,timeout=(10,60)) as response:
            response.raise_for_status()
            with target.open('xb') as stream:
                for block in response.iter_content(1048576):
                    total+=len(block)
                    if total>r['private_delivery']['output_download_bytes_each']:
                        raise MemoryError('Exact private output download size cap')
                    stream.write(block)
        files[name]=fp(target)
    if saved.log:
        text=saved.log
        from dotenv import dotenv_values
        for k,v in dotenv_values(ROOT/'.env',interpolate=False).items():
            if v and len(v)>8 and any(s in k.upper() for s in ('TOKEN','KEY','SECRET','PASSWORD')):text=text.replace(v,'[REDACTED]')
        if len(text.encode())<=r['private_delivery']['provider_log_bytes']:(out/'PROVIDER_LOG.txt').write_text(text,encoding='utf-8')
    result=dict(status='ONE_EXACT_NATIVE_OUTPUT_PAIR_DOWNLOADED',phase=phase,version=version,
        selector=q.version_label,files=files,provider_log_execution_type='NOT_INFERRED',GPU_starts=0)
    write(out/'DOWNLOAD_RECEIPT.json',result);return result


def head_package(r,out):
    """One conditional private copy of the actual accepted native midpoint."""
    base=absolute(r['local_base']);accepted=read(absolute(r['head_acceptance_path']))
    if accepted['status']!='HEAD4096_SEALED_ACCEPTED_FOR_CONDITIONAL_TAIL':raise PermissionError('Actual head required')
    receipt=read(base/'HEAD_DOWNLOAD_POINTER.json');bundle=absolute(receipt['bundle'])
    if fp(bundle)!=accepted['bundle_identity']:raise ValueError('Exact head transfer identity')
    directory=base/'head_dependency';directory.mkdir(exist_ok=False)
    shutil.copyfile(bundle,directory/'C3_ACCEPTED_HEAD.bin')
    shutil.copyfile(absolute(r['head_acceptance_path']),directory/'C3_HEAD_ACCEPTANCE.json')
    files={p.name:fp(p) for p in directory.iterdir()}
    if sum(v['bytes'] for v in files.values())>r['private_delivery']['head_upload_bytes']:raise MemoryError('Conditional head transfer cap')
    write(directory/'dataset-metadata.json',dict(id=r['private_delivery']['head_dataset'],
        title='Pollux C3 Accepted Scheduled Head 20261130',licenses=[dict(name='other')],
        description='Private exact accepted4096 checkpoint and native evidence; scheduled continuation only.'))
    result=dict(status='EXACT_ACCEPTED_HEAD_PRIVATE_DEPENDENCY_PREPARED',files=files,
        original_bundle_identity=accepted['bundle_identity'],outgoing_bytes=sum(v['bytes'] for v in files.values()))
    write(base/'HEAD_DEPENDENCY_PREPARED.json',result)
    # SDK upload only sees the two declared data files and dataset-metadata.
    return result


def operation(name,out,version=None):
    r,g=admitted();base=absolute(r['local_base']);out=Path(out)
    if name=='prepare':return prepare(r,g,out)
    if name=='head_package':return head_package(r,out)
    if name in ('accept_head','accept_tail'):
        from pollux.quality_recovery.c3.delivery import accept_head,accept_tail
        phase='head' if name=='accept_head' else 'tail'
        prior=read(base/(phase.upper()+'_DOWNLOAD_POINTER.json'))
        args=(r,absolute(prior['bundle']),absolute(prior['exported']),absolute(prior['readback']))
        if phase=='head':return accept_head(*args,ROOT,absolute(r['head_acceptance_path']))
        result=accept_tail(*args,ROOT,absolute(r['head_acceptance_path']),out)
        write(base/'TAIL_NATIVE_ACCEPTANCE_POINTER.json',dict(path=(out/'TAIL_NATIVE_ACCEPTANCE.json').relative_to(ROOT).as_posix(),identity=fp(out/'TAIL_NATIVE_ACCEPTANCE.json')))
        return result
    api=client(r)
    if name=='asset_create':return create_dataset(api,r,base/'delivery_granted/asset',r['private_delivery']['asset_dataset'],out)
    if name=='head_create':
        return create_dataset(api,r,base/'head_dependency',r['private_delivery']['head_dataset'],out)
    if name in ('asset_verify','head_verify'):
        phase='asset' if name=='asset_verify' else 'head'
        state=read(base/('delivery_granted/PREPARATION.json' if phase=='asset' else 'HEAD_DEPENDENCY_PREPARED.json'))
        result=verify_dataset(api,r,r['private_delivery'][phase+'_dataset'],None,state['files'],out)
        if result['status']=='PRIVATE_DATASET_ACTUAL_BYTES_VERIFIED':
            write(base/('PRIVATE_'+phase.upper()+'_BYTES_VERIFIED.json'),dict(receipt_path=(out/'DATASET_VERIFIED.json').relative_to(ROOT).as_posix(),identity=fp(out/'DATASET_VERIFIED.json')))
            if phase=='head':
                original=absolute(read(base/'HEAD_DOWNLOAD_POINTER.json')['bundle'])
                if fp(original)!=state['original_bundle_identity']:raise ValueError('Canonical head bundle remains intact')
                # Only our new disposable upload copy, never the downloaded
                # sealed bundle or extracted scientific evidence, is removed.
                (base/'head_dependency/C3_ACCEPTED_HEAD.bin').unlink()
        return result
    if name in ('publish_head','publish_tail'):return publish(api,r,name.split('_')[1],out)
    if name in ('inspect_head','inspect_tail'):return inspect(api,r,name.split('_')[1],out,version=version,quota_observation=True)
    if name in ('download_head','download_tail'):
        if version is None:raise PermissionError('Exact actual owner-run version is mandatory for download')
        phase=name.split('_')[1];actual=inspect(api,r,phase,out,version=version,quota_observation=True)
        if actual['provider_status']!='COMPLETE' or actual['active_overlap'] is not False:
            raise PermissionError('Actual completed exact version and no active overlap')
        result=download(api,r,phase,version,out)
        write(base/(phase.upper()+'_DOWNLOAD_POINTER.json'),dict(
            bundle=(out/('C3_'+phase.upper()+'_OUTPUT_BUNDLE.zip')).relative_to(ROOT).as_posix(),
            exported=(out/('C3_'+phase.upper()+'_EXPORT_RECEIPT.json')).relative_to(ROOT).as_posix(),
            readback=(out/'NOTEBOOK_READBACK.json').relative_to(ROOT).as_posix(),version=version))
        return result
    raise PermissionError('No unregistered provider operation')
