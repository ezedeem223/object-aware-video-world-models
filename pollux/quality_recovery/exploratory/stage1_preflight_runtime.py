"""Three bounded existing-controller phases; no work at module import."""
def audit(protocol,started):
    from .stage1_audit import audit as run
    return run(protocol,started)

def fitpilot(protocol,started):
    from .stage1_fitpilot import fitpilot as run
    return run(protocol,started)

def verify(protocol,started):
    from .stage1_verification import verify as run
    return run(protocol,started)
