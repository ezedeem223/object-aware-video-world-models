"""Render existing aggregate facts only; no model or new scientific scores."""
from pathlib import Path
import csv
import math

ROOT=Path(__file__).resolve().parents[1]


def main():
    with (ROOT/'results/HIGHLIGHTS.csv').open(encoding='utf-8',newline='') as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==13
    assert {r['gate'] for r in rows}=={'PASS','FAIL'}
    print('| Claim | Model / metric | Actual | Comparator | Bound | Individual status |')
    print('|---|---|---:|---:|---:|---|')
    for row in rows:
        assert all(math.isfinite(float(row[k])) for k in ['value','comparator_value','bound'])
        assert row['scope'] and row['units'] and row['support'] and row['evidence_id']
        print(f"| {row['claim_id']} | {row['model']} / {row['metric']} | {row['value']} | {row['comparator_value']} | {row['bound']} | {row['gate']} |")
    with (ROOT/'results/TEACHER_COUNTS.csv').open(encoding='utf-8',newline='') as stream:
        counts=list(csv.DictReader(stream))
    assert len(counts)==4
    print('\n| Claim | Native20 target class | C3 count | C4 count | Denominator | C3 / C4 accuracy |')
    print('|---|---|---:|---:|---:|---|')
    for row in counts:
        a,b,n=[int(row[k]) for k in ('C3_correct','C4_correct','denominator')]
        assert 0<=a<=n and 0<=b<=n and n>0
        print(f"| {row['claim_id']} | {row['metric']} | {a} | {b} | {n} | {100*a/n:.5f}% / {100*b/n:.5f}% |")
    print('\nScope: exposed TRAIN. Reconstruction, teacher prediction, forecasts and action effects are distinct. C4_COMPLETE_NOT_ADOPTED / NO_UPGRADE.')


if __name__=='__main__':main()
