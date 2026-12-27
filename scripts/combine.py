"""Combine the pilot (Sonnet labels) and every scored run into layer17_labels.csv."""
import csv, json
from collections import Counter
from pathlib import Path
P=Path(__file__).resolve().parent.parent; rows=[]
for r in json.load(open(P/'pilot/results.json')):
    if r['model']=='sonnet':
        st='unclear' if r['type']=='unclear' else 'passed' if r['acc']>=.75 else 'failed'
        rows.append(dict(feature=r['feature'],label=r['label'],type=r['type'],confidence=r['confidence'],max_activation=r['max_act'],status=st,score=round(r['acc'],3),run='pilot'))
for p in sorted(P.glob('runs/*/features_labelled.csv')):
    rows+=[{**r,'run':p.parent.name} for r in csv.DictReader(open(p))]
assert len({int(r['feature']) for r in rows})==len(rows)
rows.sort(key=lambda r:-float(r['max_activation']))
with open(P/'layer17_labels.csv','w',newline='') as h: w=csv.DictWriter(h,rows[0]); w.writeheader(); w.writerows(rows)
print(len(rows),Counter(r['status'] for r in rows)); u=[r for r in rows if r['status'] not in('failed','unclear')]
print('usable',len(u),Counter(r['type'] for r in u))
