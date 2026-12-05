"""Fresh exact neural-route authority, distinct from the completed CPU grant.

This performs only documentary/code identity validation before callers may
import Torch or open numerical source assets. No main packet/grant exists
merely because these definitions have been prepared.
"""
from pathlib import Path

from . import OUTLINE_SHA256
from .source_admission import ROOT
from ..c3.contract import fp, read

MAIN_SCOPE = 'C4_V12_ONE_COMPLETE_HEAD_TAIL_AND_CLOSURE'


def authorize(packet_path, grant_path, *, numerical=False, verify_code=True):
    packet_path, grant_path = Path(packet_path), Path(grant_path)
    r, g = read(packet_path), read(grant_path)
    if (r.get('scope') != MAIN_SCOPE or g.get('scope') != MAIN_SCOPE
            or g.get('status') != 'GRANTED' or not g.get('raw_reply')
            or g.get('packet_identity') != fp(packet_path) or g.get('approved_limits') != r):
        raise PermissionError('Fresh exact complete C4 neural-route resource decision required; source-only grant is closed')
    if r['outline_sha256'] != OUTLINE_SHA256:
        raise PermissionError('Only the adopted unchanged C4 v1.2/N1-N9 package')
    required = ('C4_v12_adopted', 'all_inherited_gates_preserved', 'R4_frozen',
                'one_candidate_only', 'owner_manual_GPU_only', 'source_admission_verified')
    if any(g.get(key) is not True for key in required):
        raise PermissionError('Every explicit source/scientific/manual-launch boundary must be preserved')
    if any(r['forbidden'].values()) or r['retained_updates'] != 8192 or r['global_batch'] != 4:
        raise PermissionError('One exact full-capacity 8192-update trajectory, no extra experiment')
    if r['precision'] != 'FP32' or r['active_T4s'] != 2 or r['ordinary_microbatch'] != 1:
        raise PermissionError('Unchanged full-capacity FP32 and effective batch topology')
    if r['base_schedule_sha256'] != '5ecf93e56bb7caa37ce067a76415049205fe0f1cea8a9dd3fd9687bccaeab402':
        raise PermissionError('Original ordered ordinary source schedule')
    if r['paired_schedule_sha256'] != '7f6fb415556d679dc354f119525c0caba99c3d034fcb94eef9629aa3cec2fb27':
        raise PermissionError('Actual once-admitted and fully materialized auxiliary schedule')
    source = ROOT/r['C4_source_admission_path']
    source_terminal = read(source/'TERMINAL.json')
    if (source_terminal['verified'] is not True
            or source_terminal['status'] != 'C4_SOURCE_ADMISSION_VERIFIED_RETAINED_NOT_GRANTED'
            or fp(source/'TERMINAL.json') != r['C4_source_terminal_identity']):
        raise PermissionError('Actual source qualification, not the old prepared implementation')
    if verify_code:
        p = ROOT/r['code_binding_path']
        if fp(p) != r['code_binding_identity']:
            raise PermissionError('Exact complete candidate code binding')
        for name, want in read(p)['files'].items():
            if fp(ROOT/name) != want:
                raise PermissionError('C4 implementation changed before execution: '+name)
    if numerical:
        if set(r['required_protected_inputs']) != set(r['input_identities']):
            raise PermissionError('Complete explicitly enumerated protected input graph')
        for name, want in r['input_identities'].items():
            if fp(ROOT/name) != want:
                raise PermissionError('C4 protected source/model/control identity: '+name)
    return dict(r, self_identity=fp(packet_path)), g
