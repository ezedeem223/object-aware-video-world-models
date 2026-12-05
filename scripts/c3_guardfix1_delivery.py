"""Local administration of the exact pending GuardFix1 release; never starts GPU."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from pollux.quality_recovery.c3.contract import authority,absolute,read,write,fp
from scripts import c3_kaggle as k
from scripts.c3_transport_completion import canonical_ref,redact
from scripts.c3_kernel_route import created_ref

CFG=ROOT/'configs/quality_recovery/c3_20261130_r1'
PACKET=CFG/'C3_GUARDFIX1_RESOURCE_PACKET.json'
GRANT=CFG/'owner_decisions/C3_GUARDFIX1.json'
EXPECTED_PACKET=dict(bytes=47230,sha256='80a5b1803a71468df2d1dd58069a5dee6589194504c87f16cd9bbe18be0fb100')
OLD_HEAD_SOURCE='7c4d96cc69abd8fddc3d6e3c98afcd641c6bfdd35bc0c8d19351d0d39f9d7df0'
GUARD='pollux/quality_recovery/c3/io_guard.py'


def notebook_ref(url,owner):
    """SDK updates return /owner/slug; creates also use /code/owner/slug."""
    parsed=urlsplit(url);parts=parsed.path.strip('/').split('/')
    if len(parts)==2:
        if (parsed.scheme!='https' or parsed.hostname not in ('www.kaggle.com','kaggle.com') or
                parsed.query or parsed.fragment or parts[0]!=owner):
            raise PermissionError('Exact approved Kaggle owner, never an external/query URL')
        url='https://www.kaggle.com/code/'+'/'.join(parts)
    return created_ref(url,owner)


def same_sources(actual,expected):
    """Provider attachment order is cosmetic; membership and duplicates are exact."""
    return sorted(actual)==sorted(expected)


def admitted(phase):
    if fp(PACKET)!=EXPECTED_PACKET:raise PermissionError('Exact owner-reviewed GuardFix1 packet')
    r,g=authority(PACKET,GRANT,numerical=False,validate_code=False)
    if g.get('technical_guardfix1_approved') is not True:
        raise PermissionError('Readback-only approval does not authorize GuardFix1 delivery or GPU')
    r=dict(r,self_identity=fp(PACKET))
    original=CFG/'C3_MAIN_RESOURCE_PACKET.json'
    if fp(original)!=r['technical_recovery']['exact_parent_resource_identity']:
        raise PermissionError('Original main packet remains immutable')
    if r['input_identities']!=read(original)['input_identities']:
        raise PermissionError('All original source/cache identities must be preserved')
    if fp(absolute(r['code_binding_path']))!=r['code_binding_identity'] or fp(absolute(r['code_archive_path']))!=r['code_archive_identity']:
        raise PermissionError('Exact corrected frozen code package')
    binding=read(absolute(r['code_binding_path']))
    staged=absolute(r['local_base'])/'recovery01'
    for name,want in binding['files'].items():
        actual=fp(absolute(name))
        if phase=='prepare' and name==GUARD and actual==fp(staged/'io_guard_original.py'):continue
        if actual!=want:raise PermissionError('Changed corrected implementation: '+name)
    if fp(absolute(r['software_receipt_path']))!=r['software_receipt_identity']:
        raise PermissionError('Exact software qualification')
    return r,g


def delivery(r):return absolute(r['private_delivery']['delivery_state_dir'])


def client(r):
    api=k.client(r)
    if api.get_config_value(api.CONFIG_NAME_USER)!=r['private_delivery']['owner']:
        raise PermissionError('Exact private owner')
    # No implicit second provider mutation after a partially committed request.
    api.with_retry=lambda call:call
    return api


def dataset_metadata(api,r,ref,version):
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
    k.reserve(r,'dataset_metadata_reads');request=ApiGetDatasetRequest()
    request.owner_slug,request.dataset_slug=ref.split('/')
    with api.build_kaggle_client() as sdk:response=sdk.datasets.dataset_api_client.get_dataset(request)
    if canonical_ref(response.ref)!=ref or not response.is_private or response.current_version_number!=version:
        raise PermissionError('Exact private dataset version; no source substitution')
    return dict(ref=ref,version=version,private=True)


def prepare(r,g,out):
    target=delivery(r)
    if target.exists():raise PermissionError('One corrected preparation; preserve any partial result')
    target.mkdir()
    stage=absolute(r['local_base'])/'recovery01'
    expected=read(absolute(r['code_binding_path']))['files'][GUARD]
    current=absolute(GUARD)
    before=fp(current)
    if before!=expected:
        if before!=fp(stage/'io_guard_original.py') or fp(stage/'io_guard_corrected.py')!=expected:
            raise PermissionError('Only the exact approved staged null-device change')
        current.write_bytes((stage/'io_guard_corrected.py').read_bytes())
    write(target/'GUARD_APPLIED.json',dict(before=before,after=fp(current),original_copy=fp(stage/'io_guard_original.py'),
        resource_identity=r['self_identity'],only_changed_source=GUARD))
    authority(PACKET,GRANT,numerical=False)
    bridge=read(absolute(r['bridge_result_path']))
    if bridge['resource_identity']!=r['self_identity'] or not bridge['technical_binding_carry_forward']:
        raise PermissionError('Exact preserved source admission under corrected packet')
    assets=target/'asset';assets.mkdir()
    shutil.copyfile(absolute(r['code_archive_path']),assets/'C3_CODE.bin')
    members=read(absolute(r['code_binding_path']))['files'].copy()
    members[r['code_binding_path']]=r['code_binding_identity']
    aux={name:identity for name,identity in r['input_identities'].items()
        if name not in r['train_input_identities'] and name not in members}
    aux[r['bridge_result_path']]=fp(absolute(r['bridge_result_path']))
    with zipfile.ZipFile(assets/'C3_INPUTS.bin','x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for name,want in sorted(aux.items()):
            path=absolute(name)
            if fp(path)!=want:raise PermissionError('Existing exact auxiliary input')
            archive.write(path,name)
    write(assets/'C3_MANIFEST.json',dict(schema='C3_EXACT_PRIVATE_TRANSPORT_V1',code_members=members,
        train_members=r['train_input_identities'],auxiliary_members=aux,
        auxiliary_archive_identity=fp(assets/'C3_INPUTS.bin'),source_bridge_identity=aux[r['bridge_result_path']],
        new_source_collection=False,R4_frozen=True,technical_correction_only=GUARD))
    shutil.copyfile(PACKET,assets/'C3_RESOURCE.json');shutil.copyfile(GRANT,assets/'C3_OWNER_GRANT.json')
    files={path.name:fp(path) for path in assets.iterdir()}
    if sum(item['bytes'] for item in files.values())>r['private_delivery']['initial_upload_bytes']:
        raise MemoryError('Original32MiB private asset envelope')
    # Reuse the original secret scan, never emit credentials or archive contents.
    from dotenv import dotenv_values
    secrets=[value.encode() for key,value in dotenv_values(ROOT/'.env',interpolate=False).items()
        if value and len(value)>8 and any(word in key.upper() for word in ('TOKEN','SECRET','PASSWORD','KEY'))]
    for path in assets.glob('*.json'):
        if any(value in path.read_bytes() for value in secrets):raise PermissionError('Private metadata secret scan')
    with zipfile.ZipFile(assets/'C3_CODE.bin') as archive:
        for name in archive.namelist():
            if any(value in archive.read(name) for value in secrets):raise PermissionError('Private source secret scan')
    from pollux.quality_recovery.c3.notebook import make
    notebooks={}
    for phase in ('head','tail'):
        directory=target/phase;directory.mkdir()
        notebook=make(r,phase,files)
        (directory/'c3.ipynb').write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
        sources=[r['train_dataset'],r['private_delivery']['asset_dataset']]
        if phase=='tail':sources.append(r['private_delivery']['head_dataset'])
        # Titles deliberately resolve to the exact existing/planned canonical URI.
        title='Pollux C3 Head FP32 Two T4' if phase=='head' else 'Pollux C3 Tail 20261130'
        write(directory/'kernel-metadata.json',dict(id=r['notebooks'][phase],title=title,
            code_file='c3.ipynb',language='python',kernel_type='notebook',is_private=True,
            enable_gpu=True,enable_tpu=False,enable_internet=False,machine_shape='NvidiaTeslaT4',
            docker_image=r['docker_image'],dataset_sources=sources,kernel_sources=[],competition_sources=[],model_sources=[]))
        source=''.join(cell['source'] for cell in notebook['cells'] if cell['cell_type']=='code')
        notebooks[phase]=dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),sources=sources,
            code_cells=8,all_cells=17,role_nonce=r['role_nonces'][phase],canonical_kernel=r['notebooks'][phase])
    shutil.copyfile(absolute(r['local_base'])/'delivery_granted/asset/dataset-metadata.json',assets/'dataset-metadata.json')
    result=dict(status='CORRECTED_C3_PRIVATE_PACKAGE_PREPARED_NOT_UPLOADED',files=files,notebooks=notebooks,
        initial_outgoing_bytes=sum(item['bytes'] for item in files.values()),resource_identity=r['self_identity'],GPU_starts=0)
    write(target/'PREPARATION.json',result);return result


def head_before_change(api,r,out):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest,ApiGetKernelSessionStatusRequest
    k.reserve(r,'kernel_source_reads');request=ApiGetKernelRequest()
    request.user_name,request.kernel_slug=r['notebooks']['head'].split('/')
    with api.build_kaggle_client() as sdk:saved=sdk.kernels.kernels_api_client.get_kernel(request)
    source=''.join(''.join(cell['source']) for cell in json.loads(saved.blob.source)['cells'] if cell['cell_type']=='code')
    expected=r['technical_recovery']
    if (saved.metadata.id!=expected['previous_head_numeric_id'] or saved.metadata.current_version_number!=2 or
            not saved.metadata.is_private or hashlib.sha256(source.encode()).hexdigest()!=OLD_HEAD_SOURCE):
        raise PermissionError('Original stopped head must still be exact version2 before any mutation')
    k.reserve(r,'kernel_status_reads');status=ApiGetKernelSessionStatusRequest()
    status.user_name,status.kernel_slug=request.user_name,request.kernel_slug
    status.version_label=api._kernel_version_label('2')
    with api.build_kaggle_client() as sdk:state=sdk.kernels.kernels_api_client.get_kernel_session_status(status)
    if state.status.name!='COMPLETE':raise PermissionError('Do not replace an active/unknown original head')
    quota=k.quota(api,r,out,'BEFORE_GUARDFIX1_MUTATION')
    if quota['reserved_seconds']!=0:raise PermissionError('Active provider allocation/unknown overlap')
    result=dict(version=2,numeric_id=saved.metadata.id,exact_original_source=True,status='COMPLETE',resource_identity=r['self_identity'])
    write(out/'ORIGINAL_HEAD_PREFLIGHT.json',result);return result


def asset_version(api,r,out):
    head_before_change(api,r,out)
    ref=r['private_delivery']['asset_dataset'];dataset_metadata(api,r,ref,1)
    directory=delivery(r)/'asset';state=read(delivery(r)/'PREPARATION.json')
    for name,want in state['files'].items():
        if fp(directory/name)!=want:raise PermissionError('Exact prepared private asset')
    k.reserve(r,'private_dataset_versions')
    write(out/'VERSION_REQUEST.json',dict(ref=ref,expected_version=2,delete_old_versions=False,
        new_scientific_sources=False,resource_identity=r['self_identity']))
    response=api.dataset_create_version(str(directory),version_notes='GuardFix1 canonical null-device IO only; exact unchanged R4 and scientific contract',
        quiet=True,convert_to_csv=False,delete_old_versions=False)
    if response.error or canonical_ref(response.ref)!=ref:raise PermissionError('Private version request identity')
    result=dict(status='PRIVATE_ASSET_VERSION_REQUESTED',ref=ref,expected_version=2,
        old_versions_preserved=True,automatic_retry=False)
    write(delivery(r)/'ASSET_VERSION_RESPONSE.json',result);write(out/'VERSION_RESPONSE.json',result);return result


def verify_dataset(api,r,out,head=False):
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
    from pollux.quality_recovery.c3.delivery import archive_members
    base=absolute(r['local_base']);d=delivery(r)
    ref=r['private_delivery']['head_dataset' if head else 'asset_dataset'];version=1 if head else 2
    expected=read(base/'HEAD_DEPENDENCY_PREPARED.json' if head else d/'PREPARATION.json')['files']
    marker=d/('PRIVATE_HEAD_BYTES_VERIFIED.json' if head else 'PRIVATE_ASSET_BYTES_VERIFIED.json')
    if marker.exists():raise PermissionError('Already verified; preserve completed verification')
    k.reserve(r,'dataset_status_reads');state=api.dataset_status(ref)
    if state!='ready':return dict(status='PRIVATE_DATASET_PROCESSING',ref=ref,provider_status=state,no_recreation=True)
    metadata=dataset_metadata(api,r,ref,version)
    k.reserve(r,'dataset_file_downloads');request=ApiDownloadDatasetRequest()
    request.owner_slug,request.dataset_slug=ref.split('/');request.dataset_version_number=version
    path=out/'PRIVATE_NATIVE_VERSION.zip';maximum=r['private_delivery']['head_upload_bytes' if head else 'initial_upload_bytes']
    with api.build_kaggle_client() as sdk:
        response=sdk.datasets.dataset_api_client.download_dataset(request)
        try:
            response.raise_for_status();total=0
            with path.open('xb') as stream:
                for block in response.iter_content(1048576):
                    total+=len(block)
                    if total>maximum:raise MemoryError('Exact private version download envelope')
                    stream.write(block)
        finally:response.close()
    members=archive_members(path)
    if members!=expected:raise PermissionError('Exact closed remote private version member bytes')
    result=dict(status='PRIVATE_DATASET_ACTUAL_BYTES_VERIFIED',**metadata,files=members,archive_identity=fp(path),
        remote_closed_byte_verification=True,GPU_starts=0)
    write(out/'DATASET_VERIFIED.json',result);write(marker,dict(receipt_path=(out/'DATASET_VERIFIED.json').relative_to(ROOT).as_posix(),identity=fp(out/'DATASET_VERIFIED.json')))
    if head:
        # Remove only new redundant transport copies, keep canonical accepted bundle.
        pointer=read(base/'HEAD_DOWNLOAD_POINTER.json')
        prepared=read(base/'HEAD_DEPENDENCY_PREPARED.json')
        if fp(absolute(pointer['bundle']))!=prepared['original_bundle_identity']:raise PermissionError('Original accepted head preserved')
        (base/'head_dependency/C3_ACCEPTED_HEAD.bin').unlink();path.unlink()
    return result


def head_create(api,r,out):
    base=absolute(r['local_base'])
    if read(absolute(r['head_acceptance_path']))['status']!='HEAD4096_SEALED_ACCEPTED_FOR_CONDITIONAL_TAIL':
        raise PermissionError('Actual accepted midpoint before creating the sole tail dependency')
    prepared=read(base/'HEAD_DEPENDENCY_PREPARED.json');directory=base/'head_dependency'
    for name,want in prepared['files'].items():
        if fp(directory/name)!=want:raise PermissionError('Exact prepared accepted-head transfer')
    ref=r['private_delivery']['head_dataset']
    k.reserve(r,'private_dataset_creates')
    write(out/'CREATE_REQUEST.json',dict(ref=ref,private=True,one_planned_head_creation=True,automatic_retry=False))
    response=api.dataset_create_new(str(directory),public=False,quiet=True,convert_to_csv=False)
    if response.error or canonical_ref(response.ref)!=ref:
        raise PermissionError('Exact private accepted-head creation identity')
    result=dict(status='PRIVATE_ACCEPTED_HEAD_CREATION_REQUESTED',ref=ref,
        provider_status=str(response.status),automatic_retry=False,GPU_starts=0)
    write(out/'CREATE_RESPONSE.json',result);return result


def inspect(api,r,phase,out,version=None):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest,ApiGetKernelSessionStatusRequest
    prepared=read(delivery(r)/'PREPARATION.json')['notebooks'][phase]
    k.reserve(r,'kernel_source_reads');request=ApiGetKernelRequest()
    request.user_name,request.kernel_slug=r['notebooks'][phase].split('/')
    if version is not None:request.version_label=api._kernel_version_label(str(version))
    with api.build_kaggle_client() as sdk:saved=sdk.kernels.kernels_api_client.get_kernel(request)
    meta=saved.metadata;notebook=json.loads(saved.blob.source)
    source=''.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type']=='code')
    comparison=dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        expected_source_sha256=prepared['source_sha256'],all_cells=len(notebook['cells']),
        code_cells=sum(cell['cell_type']=='code' for cell in notebook['cells']),private=meta.is_private,
        enable_gpu=meta.enable_gpu,enable_tpu=meta.enable_tpu,internet=meta.enable_internet,
        machine_shape=meta.machine_shape,docker_image=meta.docker_image,
        expected_docker_image=r['docker_image'],actual_sources=list(meta.dataset_data_sources),
        expected_sources=prepared['sources'],requested_phase=phase,requested_version=version)
    write(out/'NOTEBOOK_READBACK_COMPARISON.json',comparison)
    if (hashlib.sha256(source.encode()).hexdigest()!=prepared['source_sha256'] or
            len(notebook['cells'])!=17 or sum(cell['cell_type']=='code' for cell in notebook['cells'])!=8 or
            not meta.is_private or not meta.enable_gpu or meta.enable_tpu or meta.enable_internet or
            meta.machine_shape!='NvidiaTeslaT4' or meta.docker_image!=r['docker_image'] or
            not same_sources(meta.dataset_data_sources,prepared['sources'])):
        raise PermissionError('Exact corrected source, private settings, pinned hardware and source graph')
    if phase=='head' and meta.id!=r['technical_recovery']['previous_head_numeric_id']:
        raise PermissionError('Keep the original canonical head numeric identity')
    number=meta.current_version_number
    if version is not None and number!=version:raise PermissionError('Requested exact current version drift')
    k.reserve(r,'kernel_status_reads');q=ApiGetKernelSessionStatusRequest()
    q.user_name,q.kernel_slug=request.user_name,request.kernel_slug;q.version_label=api._kernel_version_label(str(number))
    with api.build_kaggle_client() as sdk:state=sdk.kernels.kernels_api_client.get_kernel_session_status(q)
    quota=k.quota(api,r,out,'GUARDFIX1_NOTEBOOK')
    result=dict(status='EXACT_CANONICAL_C3_GUARDFIX1_READBACK',UTC=datetime.now(timezone.utc).isoformat(),
        canonical_kernel=r['notebooks'][phase],canonical_numeric_id=meta.id,version=number,
        publisher_saved_version=3 if phase=='head' else 1,provider_status=state.status.name,
        failure_message=redact(state.failure_message) if state.failure_message else None,
        exact_source_and_settings=True,source_sha256=prepared['source_sha256'],private=True,internet=False,
        exact_source_multiset=True,provider_source_order_semantic=False,
        role_nonce=r['role_nonces'][phase],pinned_image=meta.docker_image,
        active_overlap=quota['reserved_seconds']!=0 if isinstance(quota['reserved_seconds'],(int,float)) else 'NOT_MEASURED',
        exact_version_bill='NOT_MEASURED',agent_GPU_starts=0,resource_identity=r['self_identity'])
    write(out/'NOTEBOOK_READBACK.json',result);return result


def publish(api,r,phase,out):
    d=delivery(r)
    if not (d/'PRIVATE_ASSET_BYTES_VERIFIED.json').exists():raise PermissionError('Verified exact asset version2 before enabling')
    if phase=='head':head_before_change(api,r,out)
    else:
        if not (d/'PRIVATE_HEAD_BYTES_VERIFIED.json').exists():raise PermissionError('Verified accepted head dependency before tail')
        quota=k.quota(api,r,out,'BEFORE_TAIL_PUBLICATION')
        if quota['reserved_seconds']!=0:raise PermissionError('No active or unknown overlap')
        k.reserve(r,'kernel_absence_listing_reads')
        owner,slug=r['notebooks']['tail'].split('/')
        if any(item.ref==r['notebooks']['tail'] for item in api.kernels_list(user=owner,search=slug,page_size=100)):
            raise PermissionError('Do not overwrite an existing tail notebook')
    dataset_metadata(api,r,r['train_dataset'],1)
    dataset_metadata(api,r,r['private_delivery']['asset_dataset'],2)
    if phase=='tail':dataset_metadata(api,r,r['private_delivery']['head_dataset'],1)
    k.reserve(r,'private_no_run_pushes')
    write(out/'PUSH_REQUEST.json',dict(phase=phase,no_run=True,canonical=r['notebooks'][phase],GPU_starts=0))
    response=api.kernels_push(str(d/phase),timeout=30,no_run=True)
    result=dict(version=response.version_number,url=response.url,no_run=True,resource_identity=r['self_identity'])
    write(d/(phase+'_PUSH_RESPONSE.json'),result);write(out/'PUSH_RESPONSE.json',result)
    if (notebook_ref(response.url,r['private_delivery']['owner'])!=r['notebooks'][phase] or
            response.version_number!=(3 if phase=='head' else 1)):
        raise PermissionError('Exact canonical URI and single expected no-run-save version')
    return inspect(api,r,phase,out,response.version_number)


def download(api,r,phase,out,version):
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
    observed=inspect(api,r,phase,out,version)
    if version is None or version<=observed['publisher_saved_version'] or observed['provider_status']!='COMPLETE' or observed['active_overlap'] is not False:
        raise PermissionError('Actual complete owner-manual version only')
    files={};prefix='pollux_c3_20261130_r1_'+phase+'/'
    for suffix in ('EXPORT_RECEIPT.json','OUTPUT_BUNDLE.zip'):
        name='C3_'+phase.upper()+'_'+suffix
        q=ApiDownloadKernelOutputRequest();q.owner_slug,q.kernel_slug=r['notebooks'][phase].split('/')
        q.version_number=version;q.file_path=prefix+name
        k.reserve(r,'kernel_output_file_downloads')
        with api.build_kaggle_client() as sdk:
            response=sdk.kernels.kernels_api_client.download_kernel_output(q)
            try:
                response.raise_for_status();total=0
                with (out/name).open('xb') as stream:
                    for block in response.iter_content(1048576):
                        total+=len(block)
                        if total>r['private_delivery']['output_download_bytes_each']:raise MemoryError('Exact native export file cap')
                        stream.write(block)
            finally:response.close()
        files[name]=fp(out/name)
    exported=out/('C3_'+phase.upper()+'_EXPORT_RECEIPT.json');bundle=out/('C3_'+phase.upper()+'_OUTPUT_BUNDLE.zip')
    if read(exported)['identity']!=fp(bundle):raise PermissionError('Native declared archive digest')
    write(absolute(r['local_base'])/(phase.upper()+'_DOWNLOAD_POINTER.json'),dict(
        bundle=bundle.relative_to(ROOT).as_posix(),exported=exported.relative_to(ROOT).as_posix(),
        readback=(out/'NOTEBOOK_READBACK.json').relative_to(ROOT).as_posix(),version=version,
        actual_canonical_ref=r['notebooks'][phase],resource_identity=r['self_identity']))
    result=dict(status='ONE_NATIVE_EXPORT_PAIR_DOWNLOADED',files=files,output_metadata_calls=0,GPU_starts=0)
    write(out/'DOWNLOAD_RECEIPT.json',result);return result


def operation(phase,out,version=None):
    r,g=admitted(phase);base=absolute(r['local_base'])
    if phase=='prepare':return prepare(r,g,out)
    if phase=='head_package':return k.head_package(r,out)
    if phase in ('accept_head','accept_tail'):
        from pollux.quality_recovery.c3.delivery import accept_head,accept_tail
        role=phase.split('_')[1];prior=read(base/(role.upper()+'_DOWNLOAD_POINTER.json'))
        arguments=(r,absolute(prior['bundle']),absolute(prior['exported']),absolute(prior['readback']),ROOT)
        if role=='head':return accept_head(*arguments,absolute(r['head_acceptance_path']))
        result=accept_tail(*arguments,absolute(r['head_acceptance_path']),out)
        write(base/'TAIL_NATIVE_ACCEPTANCE_POINTER.json',dict(path=(out/'TAIL_NATIVE_ACCEPTANCE.json').relative_to(ROOT).as_posix(),identity=fp(out/'TAIL_NATIVE_ACCEPTANCE.json')))
        return result
    if phase=='close':
        from scripts.c3_close import close
        return close(PACKET,GRANT)
    api=client(r)
    if phase=='head_create':return head_create(api,r,out)
    if phase=='asset_version':return asset_version(api,r,out)
    if phase in ('asset_verify','head_verify'):return verify_dataset(api,r,out,phase=='head_verify')
    kind,role=phase.split('_',1)
    if kind=='publish':return publish(api,r,role,out)
    if kind=='inspect':return inspect(api,r,role,out,version)
    if kind=='download':return download(api,r,role,out,version)
    raise PermissionError('No undeclared operation')
