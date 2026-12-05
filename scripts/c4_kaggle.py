"""Exact private C4 no_run delivery and bounded readback; never GPU start/cancel.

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
from pollux.quality_recovery.c3.contract import absolute,read,write,fp
from pollux.quality_recovery.c4.authority import authorize as authority
from scripts.c3_transport_completion import canonical_ref
from scripts.c3_guardfix1_delivery import notebook_ref,same_sources
CFG=ROOT/'configs/quality_recovery/c4_20261203_r1'


def admitted():
    return authority(CFG/'C4_MAIN_RESOURCE_PACKET.json',CFG/'owner_decisions/C4_MAIN.json',numerical=False)


def reserve(r,name,count=1):
    journal=absolute(r['local_base'])/'ADMIN_REQUESTS.log'
    cumulative={}
    if journal.exists():
        for line in journal.read_text('utf-8').splitlines():cumulative=json.loads(line)['cumulative']
    if name not in r['API_caps'] or cumulative.get(name,0)+count>r['API_caps'][name]:
        raise PermissionError('Exact C4 administration request cap: '+name)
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
    reserve(r,'authentication_initializations')
    api=KaggleApi();api.authenticate()
    if api.get_config_value(api.CONFIG_NAME_USER)!=r['private_delivery']['owner']:
        raise PermissionError('Exact private research owner')
    api.with_retry=lambda call:call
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
    if q.is_pay_to_scale_enabled:raise PermissionError('No paid scaling/purchase in the C4 packet')
    return record


def metadata(api,r,ref):
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
    reserve(r,'dataset_metadata_reads');q=ApiGetDatasetRequest();q.owner_slug,q.dataset_slug=ref.split('/')
    with api.build_kaggle_client() as sdk:d=sdk.datasets.dataset_api_client.get_dataset(q)
    if canonical_ref(d.ref)!=ref or not d.is_private or d.current_version_number!=1:
        raise PermissionError('Exact private version1 source required')
    return dict(ref=d.ref,private=True,version=1)


def prepare(r,g,out):
    base=absolute(r['local_base']);delivery=base/'delivery_granted'
    if delivery.exists():raise PermissionError('One private package; inspect actual saved state rather than rebuild')
    algebra=read(absolute(r['output_root'])/'workers/tensor_checks_rank0/RESULT.json')
    if algebra['status']!='C4_CPU_LEAF_ALGEBRA_PASS':raise PermissionError('Authorized CPU software checks before any private packaging')
    source=read(absolute(r['C4_source_admission_path'])/'C4_SOURCE_INDEPENDENT_SAVED_VERIFICATION.json')
    if source['status']!='C4_SOURCE_ADMISSION_VERIFIED_RETAINED_NOT_GRANTED':
        raise PermissionError('Actual one-pass source/cache admission required before delivery')
    software=read(absolute(r['software_receipt_path']))
    if software['status']!='C4_COMPLETE_NON_NEURAL_SOFTWARE_CHECKS_PASS' or software['new_model_calls']!=0:
        raise PermissionError('Actual non-neural software checks before private transfer')
    if fp(absolute(r['software_receipt_path']))!=r['software_receipt_identity']:
        raise PermissionError('Exact software receipt')
    for name,want in software['checked_file_identities'].items():
        if fp(absolute(name))!=want:raise PermissionError('Changed software after checks: '+name)
    assets=delivery/'asset';assets.mkdir(parents=True)
    shutil.copyfile(absolute(r['code_archive_path']),assets/'C4_CODE.bin')
    if fp(assets/'C4_CODE.bin')!=r['code_archive_identity']:raise ValueError('Exact frozen code archive')
    code_members=read(absolute(r['code_binding_path']))['files'].copy()
    code_members[r['code_binding_path']]=r['code_binding_identity']
    auxiliary={name:want for name,want in r['input_identities'].items()
        if name not in r['train_input_identities'] and name not in code_members}
    source_receipt=r['C4_source_admission_path']+'/C4_SOURCE_INDEPENDENT_SAVED_VERIFICATION.json'
    auxiliary[source_receipt]=fp(absolute(source_receipt))
    with zipfile.ZipFile(assets/'C4_INPUTS.bin','x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for name,want in sorted(auxiliary.items()):
            path=absolute(name)
            if fp(path)!=want:raise ValueError('Exact authorized existing source member')
            archive.write(path,name)
    write(assets/'C4_MANIFEST.json',dict(schema='C4_EXACT_PRIVATE_TRANSPORT_V1',code_members=code_members,
        train_members=r['train_input_identities'],auxiliary_members=auxiliary,
        auxiliary_archive_identity=fp(assets/'C4_INPUTS.bin'),new_source_collection=False,
        source_bridge_identity=auxiliary[source_receipt],R4_frozen=True))
    shutil.copyfile(CFG/'C4_MAIN_RESOURCE_PACKET.json',assets/'C4_RESOURCE.json')
    shutil.copyfile(CFG/'owner_decisions/C4_MAIN.json',assets/'C4_OWNER_GRANT.json')
    files={p.name:fp(p) for p in assets.iterdir()}
    if sum(x['bytes'] for x in files.values())>r['private_delivery']['initial_upload_bytes']:
        raise MemoryError('Exact initial private transfer envelope')
    from dotenv import dotenv_values
    values=dotenv_values(ROOT/'.env',interpolate=False)
    secrets=[v.encode() for k,v in values.items() if v and len(v)>8 and any(s in k.upper() for s in ('TOKEN','SECRET','KEY','PASSWORD'))]
    for p in assets.glob('*.json'):
        if any(v in p.read_bytes() for v in secrets):raise PermissionError('Secret in private metadata')
    with zipfile.ZipFile(assets/'C4_CODE.bin') as archive:
        for name in archive.namelist():
            if any(v in archive.read(name) for v in secrets):raise PermissionError('Secret in private code')
    from pollux.quality_recovery.c4.notebook import make
    notebooks={}
    for phase in ('head','tail'):
        nb=delivery/phase;nb.mkdir()
        value=make(r,phase,files)
        (nb/'c3.ipynb').write_text(json.dumps(value,ensure_ascii=False,indent=1),encoding='utf-8')
        sources=[r['train_dataset'],r['private_delivery']['asset_dataset']]
        if phase=='tail':sources.append(r['private_delivery']['head_dataset'])
        write(nb/'kernel-metadata.json',dict(id=r['notebooks'][phase],title='Pollux C4 '+phase+' — FP32 Two T4',
            code_file='c3.ipynb',language='python',kernel_type='notebook',is_private=True,
            enable_gpu=True,enable_tpu=False,enable_internet=False,machine_shape='NvidiaTeslaT4',
            docker_image=r['docker_image'],dataset_sources=sources,kernel_sources=[],competition_sources=[],model_sources=[]))
        source=''.join(c['source'] for c in value['cells'] if c['cell_type']=='code')
        import hashlib
        notebooks[phase]=dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),sources=sources,
            code_cells=8,all_cells=17,role_nonce=r['role_nonces'][phase],canonical_kernel=r['notebooks'][phase])
    write(assets/'dataset-metadata.json',dict(id=r['private_delivery']['asset_dataset'],
        title='Pollux C4 Private R4 Inputs 20261203',licenses=[dict(name='other')],
        description='Exact owner-approved existing TRAIN metadata and qualified R4 weights/cache; private execution only.'))
    result=dict(status='EXACT_C4_PRIVATE_PACKAGE_PREPARED_NOT_RUN',files=files,notebooks=notebooks,
        initial_outgoing_bytes=sum(x['bytes'] for x in files.values()),agent_GPU_starts=0)
    write(delivery/'PREPARATION.json',result);return result


def create_dataset(api,r,directory,ref,out):
    reserve(r,'private_dataset_creates')
    write(out/'CREATE_REQUEST.json',dict(ref=ref,private=True,attempts=1,no_retry=True))
    response=api.dataset_create_new(str(directory),public=False,quiet=True,convert_to_csv=False)
    if response.error:raise RuntimeError('Private creation rejected; no retry or update of existing data')
    if canonical_ref(response.ref)!=ref:raise ValueError('Exact intended private owner/ref')
    result=dict(status='PRIVATE_CREATION_REQUESTED',ref=response.ref,url=response.url,provider_status=str(response.status))
    write(out/'CREATE_RESPONSE.json',result);return result


def verify_dataset(api,r,ref,directory,files,out):
    # Tested C3 corrected route: download the exact closed private version,
    # not a paginated file listing or individually inferred source URLs.
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
    from pollux.quality_recovery.c4.delivery import archive_members
    reserve(r,'dataset_status_reads');state=api.dataset_status(ref)
    if state!='ready':
        value=dict(status='PRIVATE_DATASET_PROCESSING',provider_status=state,no_recreation=True)
        write(out/'DATASET_STATUS.json',value);return value
    metadata(api,r,ref)
    reserve(r,'dataset_file_downloads')
    request=ApiDownloadDatasetRequest()
    request.owner_slug,request.dataset_slug=ref.split('/');request.dataset_version_number=1
    path=out/'EXACT_PRIVATE_VERSION.zip'
    maximum=(r['private_delivery']['head_upload_bytes'] if ref==r['private_delivery']['head_dataset']
        else r['private_delivery']['initial_upload_bytes'])+1048576
    with api.build_kaggle_client() as sdk:
        response=sdk.datasets.dataset_api_client.download_dataset(request)
        try:
            response.raise_for_status();total=0
            with path.open('xb') as stream:
                for block in response.iter_content(1048576):
                    total+=len(block)
                    if total>maximum:raise MemoryError('Exact closed private-version archive cap')
                    stream.write(block)
        finally:response.close()
    members=archive_members(path)
    if members!=files:raise PermissionError('Exact remote private version member set and bytes')
    value=dict(status='PRIVATE_DATASET_ACTUAL_BYTES_VERIFIED',ref=ref,version=1,
        files=members,archive_identity=fp(path),remote_closed_byte_verification=True)
    write(out/'DATASET_VERIFIED.json',value)
    return value


def inspect(api,r,phase,out,*,version=None,quota_observation=False):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest,ApiGetKernelSessionStatusRequest
    base=absolute(r['local_base']);state=read(base/'delivery_granted/PREPARATION.json')['notebooks'][phase]
    reserve(r,'kernel_source_reads');q=ApiGetKernelRequest();q.user_name,q.kernel_slug=state['canonical_kernel'].split('/')
    if version is not None:q.version_label=api._kernel_version_label(str(version))
    with api.build_kaggle_client() as sdk:saved=sdk.kernels.kernels_api_client.get_kernel(q)
    m=saved.metadata;nb=json.loads(saved.blob.source)
    canonical=base/('C4_'+phase.upper()+'_CANONICAL_ID.json')
    if canonical.is_file() and read(canonical)['numeric_id']!=m.id:
        raise PermissionError('Canonical numeric notebook identity changed')
    source=''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
    import hashlib
    exact=(hashlib.sha256(source.encode()).hexdigest()==state['source_sha256'] and m.is_private and
        m.enable_gpu and not m.enable_internet and m.machine_shape=='NvidiaTeslaT4' and
        m.docker_image==r['docker_image'] and same_sources(m.dataset_data_sources,state['sources'])
        and not m.enable_tpu and len(nb['cells'])==17
        and sum(c['cell_type']=='code' for c in nb['cells'])==8)
    if not exact:raise PermissionError('Actual canonical C4 source/settings/data mismatch')
    number=m.current_version_number if version is None else int(version)
    if version is not None and m.current_version_number!=number:
        raise PermissionError('Returned version is not the explicitly requested actual version; no inferred routing')
    reserve(r,'kernel_status_reads');s=ApiGetKernelSessionStatusRequest()
    s.user_name,s.kernel_slug=q.user_name,q.kernel_slug;s.version_label=api._kernel_version_label(str(number))
    with api.build_kaggle_client() as sdk:status=sdk.kernels.kernels_api_client.get_kernel_session_status(s)
    result=dict(status='EXACT_CANONICAL_C4_READBACK',UTC=datetime.now(timezone.utc).isoformat(),
        phase=phase,canonical_kernel=state['canonical_kernel'],canonical_numeric_id=m.id,
        requested_version=version,returned_current_version=m.current_version_number,version=number,
        provider_status=status.status.name,exact_source_and_settings=exact,source_sha256=state['source_sha256'],
        role_nonce=state['role_nonce'],private=True,internet=False,pinned_image=m.docker_image,
        provider_execution_type='NOT_EXPOSED_BY_STATUS_ENDPOINT',publisher_no_run_requested=True,
        agent_GPU_starts=0,agent_provider_cancellations=0,exact_version_bill='NOT_MEASURED',
        resource_identity=r['self_identity'],source_order_is_cosmetic=True)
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
        raise PermissionError('Unexpected intervening new C4 version; dependent execution waits for exact existing-evidence reconciliation')
    return result


def publish(api,r,phase,out):
    base=absolute(r['local_base']);delivery=base/'delivery_granted'
    state=read(delivery/'PREPARATION.json')
    if (delivery/(phase+'_PUSH_REQUEST.json')).exists():raise PermissionError('One no_run publication per role')
    if phase=='tail':
        accepted=read(absolute(r['head_acceptance_path']))
        if accepted['status']!='HEAD4096_SEALED_ACCEPTED_FOR_C4_TAIL':raise PermissionError('Actual head acceptance before tail publication')
    verified=base/'PRIVATE_ASSET_BYTES_VERIFIED.json'
    if not verified.is_file():raise PermissionError('Actual remote asset bytes before enabling')
    if phase=='tail' and not (base/'PRIVATE_HEAD_BYTES_VERIFIED.json').is_file():raise PermissionError('Actual remote accepted-head bytes before tail')
    observed=quota(api,r,out,'PRE_PUBLICATION')
    if observed['reserved_seconds']!=0:raise PermissionError('Current active quota reservation/unknown overlap; no enabling')
    if observed['allowed_seconds']-observed['used_seconds']<r['quota_required_remaining_seconds'][phase]:
        raise PermissionError('Current measured quota cannot cover complete remaining manual route and opaque reserve')
    metadata(api,r,r['train_dataset']);metadata(api,r,r['private_delivery']['asset_dataset'])
    if phase=='tail':metadata(api,r,r['private_delivery']['head_dataset'])
    reserve(r,'kernel_absence_listing_reads')
    owner,slug=r['notebooks'][phase].split('/')
    listing=api.kernels_list(user=owner,search=slug,page_size=100)
    if any(item.ref==r['notebooks'][phase] for item in listing):
        raise PermissionError('Do not overwrite an existing notebook; canonical C4 slug must be new')
    reserve(r,'private_no_run_pushes')
    write(delivery/(phase+'_PUSH_REQUEST.json'),dict(phase=phase,no_run=True,expected_source=state['notebooks'][phase],
        UTC=datetime.now(timezone.utc).isoformat(),GPU_start_requests=0))
    response=api.kernels_push(str(delivery/phase),timeout=30,no_run=True)
    write(delivery/(phase+'_PUSH_RESPONSE.json'),dict(version=response.version_number,url=response.url,no_run=True))
    if (response.version_number!=1
            or notebook_ref(response.url,r['private_delivery']['owner'])!=r['notebooks'][phase]):
        raise PermissionError('Actual first private version and exact canonical owner/kernel URL')
    return inspect(api,r,phase,out,version=response.version_number)


def download(api,r,phase,version,out):
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
    files={};prefix='pollux_c4_20261203_r1_'+phase+'/'
    for suffix in ('EXPORT_RECEIPT.json','OUTPUT_BUNDLE.zip'):
        name='C4_'+phase.upper()+'_'+suffix
        q=ApiDownloadKernelOutputRequest();q.owner_slug,q.kernel_slug=r['notebooks'][phase].split('/')
        q.version_number=version;q.file_path=prefix+name
        reserve(r,'kernel_output_file_downloads')
        with api.build_kaggle_client() as sdk:
            response=sdk.kernels.kernels_api_client.download_kernel_output(q)
            try:
                response.raise_for_status();total=0
                with (out/name).open('xb') as stream:
                    for block in response.iter_content(1048576):
                        total+=len(block)
                        if total>r['private_delivery']['output_download_bytes_each']:
                            raise MemoryError('Exact native export file cap')
                        stream.write(block)
            finally:response.close()
        files[name]=fp(out/name)
    exported=out/('C4_'+phase.upper()+'_EXPORT_RECEIPT.json')
    bundle=out/('C4_'+phase.upper()+'_OUTPUT_BUNDLE.zip')
    if read(exported)['identity']!=fp(bundle):raise PermissionError('Actual declared native bundle identity')
    result=dict(status='ONE_EXACT_NATIVE_OUTPUT_PAIR_DOWNLOADED',phase=phase,version=version,
        selector='Direct official SDK integer version_number and exact file_path',files=files,
        output_listing_or_pagination_calls=0,GPU_starts=0)
    write(out/'DOWNLOAD_RECEIPT.json',result);return result


def head_package(r,out):
    """One conditional private copy of the actual accepted native midpoint."""
    base=absolute(r['local_base']);accepted=read(absolute(r['head_acceptance_path']))
    if accepted['status']!='HEAD4096_SEALED_ACCEPTED_FOR_C4_TAIL':raise PermissionError('Actual head required')
    receipt=read(base/'HEAD_DOWNLOAD_POINTER.json');bundle=absolute(receipt['bundle'])
    if fp(bundle)!=accepted['bundle_identity']:raise ValueError('Exact head transfer identity')
    directory=base/'head_dependency';directory.mkdir(exist_ok=False)
    shutil.copyfile(bundle,directory/'C4_ACCEPTED_HEAD.bin')
    shutil.copyfile(absolute(r['head_acceptance_path']),directory/'C4_HEAD_ACCEPTANCE.json')
    files={p.name:fp(p) for p in directory.iterdir()}
    if sum(v['bytes'] for v in files.values())>r['private_delivery']['head_upload_bytes']:raise MemoryError('Conditional head transfer cap')
    write(directory/'dataset-metadata.json',dict(id=r['private_delivery']['head_dataset'],
        title='Pollux C4 Accepted Scheduled Head 20261203',licenses=[dict(name='other')],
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
        from pollux.quality_recovery.c4.delivery import accept_head,accept_tail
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
                (base/'head_dependency/C4_ACCEPTED_HEAD.bin').unlink()
        return result
    if name in ('publish_head','publish_tail'):return publish(api,r,name.split('_')[1],out)
    if name in ('inspect_head','inspect_tail'):return inspect(api,r,name.split('_')[1],out,version=version,quota_observation=True)
    if name in ('observe_head','observe_tail'):
        return observe(api,r,name.split('_')[1],out,version)
    if name in ('download_head','download_tail'):
        if version is None:raise PermissionError('Exact actual owner-run version is mandatory for download')
        phase=name.split('_')[1];actual=inspect(api,r,phase,out,version=version,quota_observation=True)
        if (actual['provider_status']!='COMPLETE' or actual['active_overlap'] is not False
                or version<=actual['publisher_saved_version']):
            raise PermissionError('Actual completed exact version and no active overlap')
        result=download(api,r,phase,version,out)
        write(base/(phase.upper()+'_DOWNLOAD_POINTER.json'),dict(
            bundle=(out/('C4_'+phase.upper()+'_OUTPUT_BUNDLE.zip')).relative_to(ROOT).as_posix(),
            exported=(out/('C4_'+phase.upper()+'_EXPORT_RECEIPT.json')).relative_to(ROOT).as_posix(),
            readback=(out/'NOTEBOOK_READBACK.json').relative_to(ROOT).as_posix(),version=version))
        return result
    raise PermissionError('No unregistered provider operation')


def observe(api,r,phase,out,version):
    from pollux.quality_recovery.c4.live_logs import capture
    from dotenv import dotenv_values
    if type(version) is not int or version<2:raise PermissionError('Exact actual owner-manual version required')
    proof=inspect(api,r,phase,out,version=version,quota_observation=False)
    if version<=proof['publisher_saved_version']:raise PermissionError('Do not stream a mere publisher save')
    secrets=[v for k,v in dotenv_values(ROOT/'.env',interpolate=False).items() if v and len(v)>8
        and any(s in k.upper() for s in ('TOKEN','KEY','SECRET','PASSWORD'))]
    reserve(r,'kernel_log_stream_reads')
    result=capture(api,r['notebooks'][phase],version,
        window_seconds=r['live_observation']['stream_capture_seconds'],
        maximum_bytes=r['live_observation']['maximum_provider_log_bytes_each'],secrets=secrets)
    text=result.pop('text')
    (out/'PROVIDER_LOG.txt').write_text(text,encoding='utf-8')
    result.update(status='BOUNDED_ACTUAL_LOG_WINDOW_NOT_A_TERMINAL_OR_QUALITY_PASS',
        phase=phase,version=version,provider_status_before_capture=proof['provider_status'])
    write(out/'LIVE_LOG_OBSERVATION.json',result)
    return result
