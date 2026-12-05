"""Data-free aggregate contract checks; no neural or private imports."""
import csv
import importlib.util
import io
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('aggregate_renderer',ROOT/'tools/render_evidence_table.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class EvidenceContract(unittest.TestCase):
    def fixture(self,rows):
        stream=io.StringIO(newline='')
        w=csv.DictWriter(stream,fieldnames=module.FIELDS);w.writeheader();w.writerows(rows)
        payload=stream.getvalue();original=module.Path
        class InMemoryFixturePath:
            def __init__(self,*args,**kwargs):pass
            def open(self,*args,**kwargs):return io.StringIO(payload)
        self.addCleanup(setattr,module,'Path',original)
        module.Path=InMemoryFixturePath
        return 'in-memory-documentary-fixture.csv'
    def sample(self):
        return dict(metric='null',model='C0',evaluation_scope='C4_core',comparator='',
            support='8_anchors',horizon='registered',evidence_id='EV-TEST',unit='fraction',
            aggregation='fixed anchors',direction='lower',value='',comparator_value='',bound='',
            disposition='UNDEFINED',caveat='Different historical scope is not substituted')
    def test_native_surface_and_undefined(self):
        rows=module.load(ROOT/'results/AGGREGATE_EVIDENCE.csv')
        self.assertEqual(len(rows),189)
        native=[r for r in rows if r['evaluation_scope'].startswith(('TRUE_CODE_','FORECAST_H8_'))]
        self.assertEqual(len(native),63)
        missing=[r for r in native if r['model']=='C0' and r['metric']=='null_false_effect']
        self.assertEqual([(r['value'],r['disposition']) for r in missing],[('','UNDEFINED')])
    def test_missingness_is_not_zero(self):
        text=module.render(module.load(self.fixture([self.sample()])))
        self.assertIn('UNDEFINED',text)
        self.assertNotIn('| 0 |',text)
    def test_duplicates_rejected(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'):module.load(self.fixture([self.sample(),self.sample()]))
    def test_horizon_part_of_identity(self):
        a=self.sample();b=dict(a,horizon='32')
        self.assertEqual(len(module.load(self.fixture([a,b]))),2)
    def test_nonfinite_rejected(self):
        a=dict(self.sample(),value='nan',disposition='DESCRIPTIVE')
        with self.assertRaisesRegex(ValueError,'Nonfinite'):module.load(self.fixture([a]))
    def test_missing_value_requires_status(self):
        a=dict(self.sample(),disposition='PASS')
        with self.assertRaisesRegex(ValueError,'missingness'):module.load(self.fixture([a]))

if __name__=='__main__':unittest.main()
