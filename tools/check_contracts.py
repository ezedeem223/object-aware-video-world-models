"""Run only existing lawful scalar contracts in this exact isolated tree."""
from pathlib import Path
import importlib.util
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
if '--installed-only' not in sys.argv:
    sys.path.insert(0,str(ROOT))
BANNED={'torch','numpy','ale_py','gym','gymnasium','kaggle','requests','urllib3'}


def guard(event,args):
    if event=='import' and args[0].split('.')[0] in BANNED:
        raise PermissionError('Isolated scalar contracts forbid neural/data/network packages')
    if event.startswith('socket.') or event in ('subprocess.Popen','os.system'):
        raise PermissionError('No network or spawned execution in scalar contracts')


if __name__=='__main__':
    sys.addaudithook(guard)
    assert not BANNED.intersection(sys.modules)
    name=ROOT/'tests/test_c4_execution_contracts.py'
    spec=importlib.util.spec_from_file_location('exact_existing_c4_contracts',name)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    suite=unittest.defaultTestLoader.loadTestsFromModule(module)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    assert not BANNED.intersection(sys.modules)
    if '--installed-only' in sys.argv:
        assert Path(sys.modules['pollux'].__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    raise SystemExit(0 if result.wasSuccessful() else 1)
