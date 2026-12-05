"""Public source-policy/software assertions only; never a neural experiment."""
import ast
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    start = time.monotonic()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    out = ROOT/".cache/quality_recovery/c4_20261203_r1/preparation"
    out.mkdir(parents=True, exist_ok=True)
    number = 1
    while (out/f"PUBLIC_SOFTWARE_{number:02}.json").exists():
        number += 1
    files = list((ROOT/"pollux/quality_recovery/c4").glob("*.py"))
    files += [ROOT/"scripts/c4_source_setup.py", Path(__file__).resolve(),
              ROOT/"tests/test_c4_source_contracts.py"]
    if (ROOT/'scripts/c4_prepare_source_decision.py').is_file():
        files.append(ROOT/'scripts/c4_prepare_source_decision.py')
    parsed = []
    identities = {}
    for path in files:
        b = path.read_bytes()
        ast.parse(b.decode('utf-8'), filename=str(path))
        name = path.relative_to(ROOT).as_posix()
        parsed.append(name)
        identities[name] = dict(bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
    suite = unittest.defaultTestLoader.discover(str(ROOT/"tests"), pattern="test_c4_source_contracts.py")
    names = []
    def visit(s):
        for item in s:
            if isinstance(item, unittest.TestSuite):
                visit(item)
            else:
                names.append(item.id())
    visit(suite)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    seconds = time.monotonic()-start
    neural_imports = sorted(n for n in sys.modules if n.split('.')[0] in ("torch", "tensorflow", "jax"))
    status = "PASS" if result.wasSuccessful() and not neural_imports and seconds <= 30 else "FAIL"
    receipt = dict(status=status, UTC=datetime.now(timezone.utc).isoformat(), whole_seconds=seconds,
        scope="PUBLIC_SYNTHETIC_SOURCE_POLICY_AND_ARITHMETIC_ONLY", test_count=result.testsRun,
        tests=names, parsed_files=parsed, code_identities=identities, neural_framework_imports=neural_imports,
        failures=[dict(test=t.id(), traceback=text) for t, text in result.failures+result.errors],
        private_arrays_read=0, weights_loaded=0, neural_calls=0, autograd_calls=0,
        optimizer_updates=0, provider_calls=0, external_transfers=0,
        interpretation="Software-only evidence; private source eligibility, gradients, speed and learned quality remain NOT_MEASURED")
    with (out/f"PUBLIC_SOFTWARE_{number:02}.json").open("x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
        f.write('\n')
    print(json.dumps(dict(status=status, tests=result.testsRun, seconds=seconds,
        receipt=(out/f"PUBLIC_SOFTWARE_{number:02}.json").relative_to(ROOT).as_posix(),
        neural_calls=0, private_arrays_read=0)))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
