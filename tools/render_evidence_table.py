"""Render explicit public aggregate evidence; standard library, no model/data route."""
import argparse
import csv
import math
from pathlib import Path

IDENTITY=('metric','model','evaluation_scope','comparator','support','horizon','evidence_id')
FIELDS=IDENTITY+('unit','aggregation','direction','value','comparator_value','bound','disposition','caveat')
MISSING={'UNDEFINED','NOT_APPLICABLE','NOT_RUN','NOT_MEASURED','RESTRICTED'}

def load(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if set(reader.fieldnames or ())!=set(FIELDS):
            raise ValueError('Explicit aggregate schema required')
        rows=list(reader)
    seen=set()
    for row in rows:
        key=tuple(row[k] for k in IDENTITY)
        if key in seen:raise ValueError('Duplicate composite evidence identity')
        seen.add(key)
        if not all(row[k] for k in ('metric','model','evaluation_scope','evidence_id','unit','aggregation','direction','disposition')):
            raise ValueError('Missing identity, scope or interpretation')
        if not row['value'] and row['disposition'] not in MISSING:
            raise ValueError('Absent value needs an explicit missingness disposition')
        for k in ('value','comparator_value','bound'):
            if row[k] and not math.isfinite(float(row[k])):
                raise ValueError('Nonfinite numeric evidence')
    if not rows:raise ValueError('Empty evidence surface')
    return rows

def display(value):
    if value=='':return '—'
    n=float(value)
    if n==int(n):return str(int(n))
    return format(n,'.8g')

def render(rows):
    lines=['# Aggregate evidence review','',
        'Documentary rendering of existing aggregates; not independent data, a new score or model execution.',
        '', '| Metric | Model / scope | Value | Unit | Comparator | Bound | Status | Support / H | Evidence |',
        '|---|---|---:|---|---|---:|---|---|---|']
    for r in rows:
        values=[r['metric'],r['model']+' / '+r['evaluation_scope'],
            display(r['value']) if r['value'] else r['disposition'],r['unit'],
            r['comparator']+(' '+display(r['comparator_value']) if r['comparator_value'] else ''),
            display(r['bound']),r['disposition'],r['support']+' / '+r['horizon'],r['evidence_id']]
        lines.append('| '+' | '.join(v.replace('|','/').replace('\n',' ') for v in values)+' |')
    lines+=['','Full precision, aggregation, direction and caveat remain in the input CSV. Missing fields are not zero.',
        'C4 is NOT_ADOPTED; exposed TRAIN does not establish held-out generalization.']
    return '\n'.join(lines)+'\n'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    if args.input.resolve()==args.output.resolve():raise ValueError('Preserve input bytes')
    rows=load(args.input)
    args.output.write_text(render(rows),encoding='utf-8')
    print(f'Rendered {len(rows)} existing aggregate rows; explicit missingness retained; new model calls 0.')

if __name__=='__main__':main()
