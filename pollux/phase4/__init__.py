"""Frozen Phase 4 diagnostic evaluation; no training or remote execution."""
import hashlib
import json
from pathlib import Path

from pollux import ROOT

RUN_ID = 'phase4_audit_20261119_r1'
PUBLIC = ROOT / 'results/phase_4'
PRIVATE = ROOT / '.cache/phase_4' / RUN_ID
P3 = ROOT / '.cache/phase_3/phase3_tf_20261119_r1'
EVIDENCE = P3 / 'remote/v6/extracted/evidence'
D1 = P3 / 'input/selected_D1_ae768_tf0.pt'
TF = EVIDENCE / 'checkpoint_phase3_tf4000.pt'
ARCHIVE = ROOT / 'artifacts/pong_offline_v2/dataset.npz'
D1_SHA = 'd39f135f4886e39beeb5d086faac4f3414dd60042012fbeb5f9484e31d8c2fee'
TF_SHA = '3126fd58a594483832e21e800bf4462e45fde3639cac35516f4630ada45f5fe3'
DATA_SHA = '1e92d977c292db13aba2f9c77074733bc89fe9e8aac24291f09be33eaf0c95be'
CODEC_SHA = 'c0548a11ead2851f59d56269befea0fdfabcd89c9c107c49c5f2f18c2851c6af'
TF_STATE_SHA = '88f492d5924f3b0a5dd5ede1235bb3f2d8d852ee18559143efe2b531defaeef5'
UPSTREAM = '4637ad570797ac39bd4c539af3782eb2c3fad8e5'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value, *, fresh=False):
    path = Path(path)
    if fresh and path.exists():
        raise FileExistsError(f'Preserve prior evidence: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_bytes((json.dumps(value, indent=2, allow_nan=False) + '\n').encode())
    temporary.replace(path)


def rel(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def fingerprint(path):
    return {'sha256': sha(path), 'bytes': Path(path).stat().st_size}
