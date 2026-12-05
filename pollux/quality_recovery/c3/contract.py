"""Exact C3 authority, native file identities and bounded role accounting.

No numerical library, network client or model is imported here. PROPOSED packet
bytes are immutable; only a separate exact owner decision can authorize them.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import sys
import time
from . import OUTLINE_SHA, R4_STATE_SHA, UPDATES, DRAWS

ROOT = Path(__file__).resolve().parents[3]
SCOPE = 'C3_ONE_COMPLETE_HEAD_TAIL_AND_CLOSURE'
HASH_AUDITOR = None


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        if callable(value):value=value()
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def fp(path):
    path = Path(path)
    if HASH_AUDITOR is not None:HASH_AUDITOR(path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return dict(bytes=path.stat().st_size, sha256=digest.hexdigest())


def absolute(path):
    path = Path(path)
    resolved = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    if not resolved.is_relative_to(ROOT):
        raise PermissionError('C3 paths remain within its admitted workspace')
    return resolved


def authority(packet_path, grant_path, *, numerical=False, validate_code=True):
    r = read(packet_path)
    if not Path(grant_path).is_file():
        raise PermissionError('C3 exact new owner grant absent; R02 is closed')
    g = read(grant_path)
    required = ('C3_exception_adopted', 'actual_R4_adopted', 'inherited_contracts_preserved',
        'whole_route_account_preserved', 'private_transfer_approved',
        'owner_manual_head_tail_only', 'no_automatic_retry')
    if (g.get('status') != 'GRANTED' or g.get('scope') != SCOPE or
            g.get('resource_identity') != fp(packet_path) or not g.get('raw_reply') or
            any(g.get(key) is not True for key in required)):
        raise PermissionError('Exact packet and prospective C3 scientific/transfer decision required')
    if (r.get('scope') != SCOPE or r.get('outline_sha256') != OUTLINE_SHA or
            r.get('retained_updates') != UPDATES or r.get('frame_draws') != DRAWS or
            r.get('codec_state_sha') != R4_STATE_SHA or r.get('precision') != 'FP32' or
            r.get('active_T4s') != 2 or r.get('CPU_cores') != 2):
        raise PermissionError('One original full-capacity C3 trajectory with frozen qualified R4')
    for key in ('retries', 'unplanned_resumes', 'new_sources', 'ROM_calls', 'DEV_reads',
                'FINAL_reads', 'encoder_updates', 'decoder_updates', 'publications'):
        if r.get(key) != 0:
            raise PermissionError('No extra operation or scientific substitution: ' + key)
    if not validate_code:
        if numerical:raise PermissionError('No source access without full protected graph')
        return r,g
    binding = absolute(r['code_binding_path'])
    if fp(binding) != r['code_binding_identity']:
        raise PermissionError('Exact bound code manifest')
    for name, want in read(binding)['files'].items():
        if fp(absolute(name)) != want:
            raise PermissionError('C3 code/config drift: ' + name)
    if numerical:
        if set(r['required_protected_inputs']) != set(r['input_identities']):
            raise PermissionError('Complete input graph, including producer/derived receipts')
        for name, want in r['input_identities'].items():
            if fp(absolute(name)) != want:
                raise PermissionError('C3 protected input identity: ' + name)
    return dict(r, self_identity=fp(packet_path)), g


class ModelMeter:
    """Count reused immutable native model entrypoints in the C3 namespace."""
    def __init__(self, delegate):
        self.delegate = delegate

    def reserve(self, key, n=1):
        mapping = {'C2_full_or_cached_forward_invocations': 'C3_forwards',
            'D2_encoder_forwards': 'R4_encoder_forwards',
            'D2_decoder_forwards': 'R4_decoder_forwards'}
        if key not in mapping:
            raise PermissionError('Unexpected native model operation: ' + key)
        self.delegate.reserve(mapping[key], n)


class Meter:
    def __init__(self, resources, role, output, started):
        self.resources, self.role = resources, role
        self.output, self.started = Path(output), started
        self.caps = resources['operation_caps'][role]
        self.counts, self.peak = Counter(), {}
        self.attention_audits=[]
        self.journal = (self.output / 'COUNTERS.log').open('xb', buffering=0)
        self.last_check = 0.0

    def reserve(self, key, n=1):
        if type(n) is not int or n < 0 or key not in self.caps or self.counts[key] + n > self.caps[key]:
            raise RuntimeError('Exact C3 operation limit: ' + key)
        self.counts[key] += n
        self.journal.write((json.dumps(dict(operation=key, count=n,
            cumulative=self.counts[key])) + '\n').encode())

    def check(self, *, force=False):
        now = time.monotonic()
        if now - self.last_check < .2 and not force:
            return
        self.last_check = now
        if os.name == 'nt':
            from ..r1_main40_cold_v13_observer import memory
            host = memory()['working_set_bytes']
        else:
            with open('/proc/self/status', encoding='ascii') as stream:
                values = {line.split(':', 1)[0]: line.split(':', 1)[1].strip()
                    for line in stream if ':' in line}
            host = int(values['VmRSS'].split()[0]) * 1024
        torch = sys.modules.get('torch')
        cuda_live = torch is not None and torch.cuda.is_initialized()
        reserved, allocated = (torch.cuda.memory_reserved(), torch.cuda.memory_allocated()) if cuda_live else (0,0)
        self.peak = {k: max(self.peak.get(k, 0), v) for k, v in
            dict(host_RSS=host, GPU_reserved=reserved, GPU_allocated=allocated).items()}
        host_cap = self.resources.get('role_RSS_bytes', {}).get(self.role, self.resources['rank_RSS_bytes'])
        if host > host_cap or reserved > self.resources['VRAM_reserved_bytes_per_device']:
            raise MemoryError('Bounded C3 rank memory')
        if now - self.started > self.resources['role_hard_seconds'][self.role]:
            raise TimeoutError('Bounded C3 role time')

    def close(self):
        for index,audit in reversed(list(enumerate(self.attention_audits))):audit.close(index)
        write(self.output / 'COUNTERS.json', lambda:dict(role=self.role, counts=dict(self.counts),
            caps=self.caps, peak=self.peak, pid=os.getpid()))
        self.journal.close()

