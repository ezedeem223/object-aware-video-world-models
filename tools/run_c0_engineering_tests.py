"""Run the existing18 C0 tests and count successful disposable optimizer steps."""
from pathlib import Path
import argparse
import json
import unittest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt',type=Path,required=True)
    args=parser.parse_args()
    import torch
    import pollux
    from pollux import phase3
    torch.set_num_threads(1)
    counts=dict(optimizer_constructions=0,successful_disposable_optimizer_steps=0)
    original=phase3.new_optimizer
    def counted(*a,**kw):
        optimizer=original(*a,**kw);counts['optimizer_constructions']+=1
        def post(*unused):counts['successful_disposable_optimizer_steps']+=1
        optimizer.register_step_post_hook(post)
        return optimizer
    phase3.new_optimizer=counted
    try:
        suite=unittest.defaultTestLoader.discover(str(pollux.ROOT/'tests'),pattern='test_c0_execution.py')
        result=unittest.TextTestRunner(verbosity=2).run(suite)
    finally:phase3.new_optimizer=original
    outcome=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        counts=counts,synthetic_fixtures_only=True,retained_research_updates=0,
        checkpoint_fixture='Scheduled2plus2 restore, model/Adam/RNG/sampler exact assertions',
        installed_source_file=str(Path(pollux.__file__).resolve()),
        torch_version=str(torch.__version__),CPU_threads=torch.get_num_threads(),
        GPU_context_initialized=torch.cuda.is_initialized())
    args.receipt.write_text(json.dumps(outcome,indent=2)+'\n',encoding='utf-8')
    assert result.wasSuccessful() and result.testsRun==18 and not result.skipped
    assert counts['successful_disposable_optimizer_steps']==4
    print(json.dumps(outcome))


if __name__=='__main__':main()
