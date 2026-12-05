"""Saved native head admission and closed archive transport; no network on import."""
from pathlib import Path
import json
import stat
import time
import zipfile
from ..c3.contract import read,write,fp,absolute
from ..r02.packaging import checked_name,extract_exact


def archive_members(path):
    import hashlib
    result={}
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            checked_name(item.filename)
            if item.is_dir() or stat.S_ISLNK(item.external_attr>>16) or item.filename in result:
                raise PermissionError('Unique regular native output members')
            digest=hashlib.sha256();size=0
            with archive.open(item) as stream:
                for block in iter(lambda:stream.read(1048576),b''):digest.update(block);size+=len(block)
            if size!=item.file_size:raise ValueError('Declared native output byte size')
            result[item.filename]=dict(bytes=size,sha256=digest.hexdigest())
    return result


def accept_head(resources,bundle,exported,readback,review_root,acceptance_path):
    """One byte/counter/source inspection,not a midpoint scientific score."""
    exported=read(exported);readback=read(readback)
    if exported['status']!='C4_HEAD4096_COMPLETE_PENDING_OWNER_SIDE_ACCEPTANCE' or fp(bundle)!=exported['identity']:
        raise PermissionError('Actual sealed successful native head,not mere providerCOMPLETE')
    if (readback['canonical_kernel']!=resources['notebooks']['head'] or
            readback['role_nonce']!=resources['role_nonces']['head'] or
            not readback['exact_source_and_settings'] or readback.get('active_overlap') is not False):
        raise PermissionError('Material head source/role/provider/overlap uncertainty')
    members=archive_members(bundle)
    extract_exact(bundle,review_root,members,time.monotonic()+resources['local']['head_acceptance_seconds'])
    root=Path(review_root)/resources['output_root']
    control=root/'head_control'
    seal=read(control/'FINAL_SEAL.json')
    if fp(control/'FINAL_SEAL.json')!=exported['seal']:raise ValueError('Exact native head seal')
    for name,want in seal['files'].items():
        if fp(root/name)!=want:raise ValueError('Actual head sealed output identity')
    midpoint=read(root/'C4_MIDPOINT.receipt.json')
    if midpoint['pair_event_cursor']!=256 or midpoint['successful_global_updates']!=4096 or midpoint['cursor']!=16384 or fp(root/'C4_MIDPOINT.pt')!=midpoint['identity']:
        raise ValueError('Exact scheduled4096 full checkpoint')
    for rank in (0,1):
        directory=root/'workers'/f'fit_head_rank{rank}'
        counter=read(directory/'COUNTERS.json')['counts']
        if counter.get('optimizer_physical_successes')!=4096 or counter.get('committed_global_steps')!=4096:
            raise ValueError('Both head ranks completed exactly4096 retained updates')
        result=read(directory/'WORKER_RESULT.json')['result']
        if not result['exact_replica_match'] or result['model_state_sha']!=midpoint['state_sha']:
            raise ValueError('Actual head replica/checkpoint identity')
        curve=directory/'TRAINING_CURVE.log'
        rows=[json.loads(x) for x in curve.read_text('utf-8').splitlines()]
        if len(rows)!=4096 or rows[-1]['global_cursor']!=16384:raise ValueError('Complete actual head curve')
    prefix=resources['output_root'].rstrip('/')+'/'
    if any(not name.startswith(prefix) for name in members):raise PermissionError('Closed native head output namespace')
    # Owner-local CPU admission files may share this root. They are not in
    # the native head bundle and must not become invented tail dependencies.
    files={name[len(prefix):]:want for name,want in members.items()}
    result=dict(status='HEAD4096_SEALED_ACCEPTED_FOR_C4_TAIL',
        resource_identity=resources['self_identity'],midpoint_identity=midpoint['identity'],
        model_state_sha=midpoint['state_sha'],bundle_identity=fp(bundle),export_seal=exported['seal'],
        member_identities=members,files=files,provider_readback=readback,
        successful_updates=4096,cursor=16384,extra_optimizer_probes=0,new_model_calls=0,
        checkpoint_tensor_deserializations=0,tail_starts_are_owner_manual=True)
    write(acceptance_path,result)
    return result


def admit_head_dependency(resources,bundle,acceptance,workspace,deadline):
    record=read(acceptance)
    if record['status']!='HEAD4096_SEALED_ACCEPTED_FOR_C4_TAIL' or record['bundle_identity']!=fp(bundle):
        raise PermissionError('Exact accepted actual head bundle')
    expected_packet=resources.get('self_identity') or fp(Path(workspace)/resources['packet_path'])
    if record['resource_identity']!=expected_packet:
        continuation=resources.get('continuation_lineage',{})
        if (continuation.get('status')!='EXACT_PARENT_HEAD_REUSE_ONLY' or
                continuation.get('parent_resource_identity')!=record['resource_identity'] or
                continuation.get('head_acceptance_identity')!=fp(acceptance) or
                continuation.get('head_bundle_identity')!=fp(bundle) or
                continuation.get('successful_updates')!=4096 or continuation.get('cursor')!=16384):
            raise PermissionError('Same original authority or explicitly granted exact-parent4096 dependency')
    extract_exact(bundle,workspace,record['member_identities'],deadline)
    root=Path(workspace)/resources['output_root']
    for name,want in record['files'].items():
        if fp(root/name)!=want:raise ValueError('No altered head input in tail')
    target=Path(workspace)/resources['head_acceptance_path'];target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as stream:stream.write(Path(acceptance).read_bytes())
    return record


def accept_tail(resources,bundle,exported,readback,workspace,head_acceptance,output):
    """Merge only new sealed tail files; never overwrite the accepted head."""
    exported,readback,head=read(exported),read(readback),read(head_acceptance)
    if (exported['status']!='C4_NATIVE8192_AND_FIXED_EVALUATION_COMPLETE_PENDING_LOCAL_CLOSURE'
            or fp(bundle)!=exported['identity'] or not exported['export_is_delta']
            or not exported['head_import_unchanged'] or exported['resource_identity']!=resources['self_identity']):
        raise PermissionError('Actual complete sealed tail, not provider status alone')
    if (readback['canonical_kernel']!=resources['notebooks']['tail'] or
            readback['role_nonce']!=resources['role_nonces']['tail'] or
            not readback['exact_source_and_settings'] or readback.get('active_overlap') is not False):
        raise PermissionError('Actual final source/role/overlap readback required')
    root=Path(workspace)/resources['output_root']
    for name,want in head['files'].items():
        if fp(root/name)!=want:raise ValueError('Accepted head must remain exact before merging tail')
    members=archive_members(bundle)
    extract_exact(bundle,workspace,members,time.monotonic()+resources['local']['tail_acceptance_seconds'])
    control=root/'tail_control';seal=read(control/'FINAL_SEAL.json')
    if fp(control/'FINAL_SEAL.json')!=exported['seal']:raise ValueError('Actual tail seal identity')
    for name,want in seal['files'].items():
        if fp(root/name)!=want:raise ValueError('Complete sealed tail member bytes')
    for name,want in head['files'].items():
        if fp(root/name)!=want:raise ValueError('Tail merge never alters head')
    final=read(root/'C4_FINAL.receipt.json')
    if (final['cursor']!=32768 or final['successful_global_updates']!=8192 or
            fp(root/'C4_FINAL.pt')!=final['identity']):raise ValueError('Exact final8192 checkpoint')
    for rank in (0,1):
        result=read(root/'workers'/f'fit_tail_rank{rank}'/'WORKER_RESULT.json')['result']
        if not result['exact_replica_match'] or result['model_state_sha']!=final['state_sha']:
            raise ValueError('Actual final checkpoint and both replicas match')
    result=dict(status='C4_TAIL_NATIVE_BYTES_ACCEPTED_PENDING_INDEPENDENT_AND_VISUAL_CLOSURE',
        resource_identity=resources['self_identity'],bundle_identity=fp(bundle),export_seal=exported['seal'],
        head_unchanged=True,successful_updates=8192,cursor=32768,
        checkpoint_tensor_deserializations=0,new_model_calls=0,provider_readback=readback)
    write(Path(output)/'TAIL_NATIVE_ACCEPTANCE.json',result)
    return result
