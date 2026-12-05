"""C4 source-only authority; a closed C3 grant never authorizes this stage."""
from pathlib import Path

from . import OUTLINE_SHA256, SOURCE_SCOPE
from .source_admission import ROOT, fp, read


def authorize(packet_path, grant_path, *, verify_code=True):
    packet_path, grant_path = Path(packet_path), Path(grant_path)
    r, g = read(packet_path), read(grant_path)
    if (g.get("status") != "GRANTED" or not g.get("raw_reply")
            or g.get("scope") != SOURCE_SCOPE or r.get("scope") != SOURCE_SCOPE):
        raise PermissionError("Fresh exact C4 v1.2 source-only owner decision required; C3 is closed")
    if g.get("packet_identity") != fp(packet_path) or g.get("approved_limits") != r:
        raise PermissionError("Exact C4 source resource bytes and all approved limits required")
    if g.get("explicit_C4_v12_scientific_design_adopted") is not True:
        raise PermissionError("Prospective C4 N1-N9 objective must be explicitly adopted")
    if r["outline_sha256"] != OUTLINE_SHA256 or any(r["forbidden"].values()):
        raise PermissionError("Unchanged C4 source-only scope; zero neural/retained/GPU authority")
    if r["attempts"] != 1 or r["retries"] != 0 or r["resumes"] != 0:
        raise PermissionError("Only one bounded attempt; no automatic continuation after a stop")
    checked = 0
    if verify_code:
        binding_path = ROOT/r["code_binding_path"]
        if fp(binding_path) != r["code_binding_identity"]:
            raise PermissionError("Exact source-admission implementation binding")
        for name, want in read(binding_path)["files"].items():
            if fp(ROOT/name) != want:
                raise PermissionError("Bound source/producer code drift before data access: "+name)
            checked += 1
    return r, g, dict(code_file_SHA256_passes=checked,
                       code_binding_SHA256_passes=int(verify_code), packet_SHA256_passes=1)

