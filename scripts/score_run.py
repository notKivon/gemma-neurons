"""score_run.py RUN : score blind test, write runs/RUN/features_labelled.csv"""
import csv, json, sys
from collections import Counter
from pathlib import Path
from statistics import mean
P=Path(__file__).resolve().parent.parent/'runs'/sys.argv[1]; PASS=.75
F={f['feature']:f for f in json.load(open(P/'features.json'))}; key=json.load(open(P/'test_key.json'))
L={(r:=json.loads(l))['feature']:r for p in (P/'labels').glob('*.jsonl') for l in p.read_text().splitlines() if l.strip()}
ans={}
for p in (P/'test_out').glob('*.jsonl'):
    for l in p.read_text().splitlines():
        if l.strip(): r=json.loads(l); assert r['id'] not in ans; ans[r['id']]=set(r['match'])
print('missing',sorted(set(key)-set(ans)),'extra',sorted(set(ans)-set(key)))
R=[]
for q,k in key.items():
    if q not in ans: continue
    hit=[(i+1 in ans[q]) for i in range(8)]; r=lambda x: mean(h for h,t in zip(hit,k['kind']) if t==x)
    R.append(dict(feature=k['feature'],role=k['role'],tpr=r('pos'),fh=r('hard'),fr=r('rand'),acc=(r('pos')+1-(r('hard')+r('rand'))/2)/2))
def line(n,rs):
    if rs: print(f"{n:22s} n={len(rs):3d} acc={mean(x['acc'] for x in rs):.2f} hit={mean(x['tpr'] for x in rs):.2f} fp_hard={mean(x['fh'] for x in rs):.2f} fp_rand={mean(x['fr'] for x in rs):.2f} pass={sum(x['acc']>=PASS for x in rs)}/{len(rs)} = {mean(x['acc']>=PASS for x in rs):.0%}")
for role in('control','spot','test'): line(role,[x for x in R if x['role']==role])
T=[x for x in R if x['role']!='control']
for c in range(1,5): line(f'  confidence {c}',[x for x in T if L[x['feature']]['confidence']==c])
for t in('concept','grammar','formatting'): line(f'  {t} (conf<5)',[x for x in T if x['role']=='test' and L[x['feature']]['type']==t])
S={x['feature']:x for x in T}; out=[]
for f,l in L.items():
    if l['type']=='unclear': st='unclear'
    elif f in S: st='passed' if S[f]['acc']>=PASS else 'failed'
    else: st='untested (confidence 5)'
    out.append(dict(feature=f,label=l['label'],type=l['type'],confidence=l['confidence'],max_activation=F[f]['max_act'],status=st,score=S[f]['acc'] if f in S else ''))
out.sort(key=lambda r:(r['type'],-r['max_activation']))
with open(P/'features_labelled.csv','w',newline='') as h: w=csv.DictWriter(h,out[0]); w.writeheader(); w.writerows(out)
print(Counter(r['status'] for r in out)); print('usable by type',Counter(r['type'] for r in out if r['status'] not in('unclear','failed')))
print('confidence 5 failures:',[(f,L[f]['label']) for f,x in S.items() if x['role']=='spot' and x['acc']<PASS])
import random; c=[r for r in out if r['type']=='concept' and r['status'] not in('failed','unclear')]
for r in random.Random(3).sample(c,min(45,len(c))): print(f"  {r['feature']} [{r['max_activation']}] {r['status'][:8]} {r['label']}")
