"""Mocked Python observation routing ONLY; never imports actual PyTorch.

These tests establish no model parity, numerical gradient or GPU property.
They reproduce the multi-model audit-hook conflict before a costly runtime.
"""
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from pollux.quality_recovery.c4 import attention


class Linear:
    def __init__(self):
        self.hooks=[]

    def register_forward_pre_hook(self, callback):
        self.hooks.append(callback)
        return SimpleNamespace(remove=lambda: self.hooks.remove(callback))

    def touch(self):
        for callback in self.hooks:
            callback(self, ())


def model(training):
    return SimpleNamespace(training=training,
        blocks=[SimpleNamespace(training=training,qkv=Linear()) for _ in range(4)])


@contextmanager
def mocked_runtime():
    torch,nn,F=ModuleType('torch'),ModuleType('torch.nn'),ModuleType('torch.nn.functional')
    torch.__path__,nn.__path__=[],[]
    torch.nn=nn;nn.functional=F
    torch.bool=object();torch.is_grad_enabled=lambda:True
    calls=[]
    def raw(*args,**kwargs):
        calls.append((args,kwargs));return 'MOCK_ONLY_NO_TENSOR_COMPUTATION'
    F.scaled_dot_product_attention=raw
    saved=[]
    with patch.dict(sys.modules,{'torch':torch,'torch.nn':nn,'torch.nn.functional':F}), \
            patch.object(attention,'write',lambda path,value:saved.append(value)):
        try:
            yield SimpleNamespace(torch=torch,F=F,calls=calls,saved=saved,
                meter=SimpleNamespace(output=Path('UNUSED_MOCK_OUTPUT')))
        finally:
            attention._ACTIVE_LAYER=None


def invoke(rt,m,*,dropout=None,heads=4):
    m.blocks[0].qkv.touch()
    q=SimpleNamespace(ndim=4,shape=(2,heads,65,32))
    k=SimpleNamespace(ndim=4,shape=(2,heads,325,32))
    mask=SimpleNamespace(dtype=rt.torch.bool)
    return rt.F.scaled_dot_product_attention(q,k,k,attn_mask=mask,
        dropout_p=(.1 if m.training else 0.) if dropout is None else dropout,is_causal=False)


class Routing(unittest.TestCase):
    def test_single_model_records_actual_call_mode(self):
        with mocked_runtime() as rt:
            m=model(False);a=attention.Arguments(m,rt.meter)
            self.assertEqual(invoke(rt,m),'MOCK_ONLY_NO_TENSOR_COMPUTATION')
            self.assertEqual(sum(a.counts.values()),1)
            a.close(0)

    def test_eval_reference_is_not_checked_against_other_training_model(self):
        with mocked_runtime() as rt:
            m0,m1=model(False),model(True)
            a=attention.Arguments(m0,rt.meter);b=attention.Arguments(m1,rt.meter)
            invoke(rt,m0)
            self.assertEqual((sum(a.counts.values()),sum(b.counts.values())),(1,0))
            b.close(1);a.close(0)

    def test_training_model_is_not_checked_against_other_eval_model(self):
        with mocked_runtime() as rt:
            m0,m1=model(True),model(False)
            a=attention.Arguments(m0,rt.meter);b=attention.Arguments(m1,rt.meter)
            invoke(rt,m0);invoke(rt,m1)
            self.assertEqual((sum(a.counts.values()),sum(b.counts.values())),(1,1))
            self.assertEqual(len(rt.calls),2)
            b.close(1);a.close(0)

    def test_wrong_actual_dropout_fails_before_mock_kernel(self):
        with mocked_runtime() as rt:
            m=model(False);a=attention.Arguments(m,rt.meter)
            with self.assertRaisesRegex(ValueError,'dropout'):
                invoke(rt,m,dropout=.1)
            self.assertEqual(len(rt.calls),0)
            a.close(0)

    def test_tracked_layer_cannot_silently_change_head_shape(self):
        with mocked_runtime() as rt:
            m=model(False);a=attention.Arguments(m,rt.meter)
            with self.assertRaisesRegex(ValueError,'attention shape'):
                invoke(rt,m,heads=1)
            a.close(0)

    def test_autograd_enabled_is_observed_separately_from_eval_mode(self):
        with mocked_runtime() as rt:
            m=model(False);a=attention.Arguments(m,rt.meter)
            invoke(rt,m)
            rt.torch.is_grad_enabled=lambda:False
            invoke(rt,m)
            self.assertEqual({k[4] for k in a.counts},{True,False})
            a.close(0)

    def test_hooks_are_removed_and_original_callable_restored(self):
        with mocked_runtime() as rt:
            original=rt.F.scaled_dot_product_attention
            m=model(False);a=attention.Arguments(m,rt.meter)
            a.close(0)
            self.assertIs(rt.F.scaled_dot_product_attention,original)
            self.assertFalse(any(block.qkv.hooks for block in m.blocks))

    def test_non_lifo_observer_teardown_is_rejected(self):
        with mocked_runtime() as rt:
            a=attention.Arguments(model(False),rt.meter)
            b=attention.Arguments(model(False),rt.meter)
            with self.assertRaisesRegex(ValueError,'mutation'):
                a.close(0)
            b.close(1);a.close(0)


if __name__=='__main__':
    unittest.main()
