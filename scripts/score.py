"""Score blind test. Balanced accuracy per label: 0.5 = useless, 1.0 = perfect."""
import json, sys
from pathlib import Path
from statistics import mean, median
P=Path(__file__).resolve().parent.parent/'pilot'; PASS=.75
feats={f['feature']:f for f in json.load(open(P/'features.json'))}; key=json.load(open(P/'test_key.json'))
lab={m:{(r:=json.loads(l))['feature']:r for p in sorted((P/f'labels/{m}').glob('*.jsonl')) for l in p.read_text().splitlines() if l.strip()} for m in('haiku','sonnet')}
ans={}
for p in sorted((P/'test_out').glob('*.jsonl')):
    for l in p.read_text().splitlines():
        if l.strip(): r=json.loads(l); assert r['id'] not in ans; ans[r['id']]=set(r['match'])
print('answered',len(ans),'missing',sorted(set(key)-set(ans))[:10],'extra',sorted(set(ans)-set(key))[:5])
R=[]
for q,k in key.items():
    if q not in ans: continue
    hit=[(j+1 in ans[q]) for j in range(len(k['y']))]
    r=lambda kind: mean(h for h,x in zip(hit,k['kind']) if x==kind)
    tpr,fh,fr=r('pos'),r('hard'),r('rand'); f=feats[k['feature']]
    d=dict(q=q,feature=k['feature'],model=k['model'],tpr=tpr,fh=fh,fr=fr,acc=(tpr+1-(fh+fr)/2)/2,group=f['group'],max_act=f['max_act'])
    if k['model']!='control': d.update({x:lab[k['model']][k['feature']][x] for x in('label','type','confidence')})
    R.append(d)
json.dump(R,open(P/'results.json','w'),indent=0,ensure_ascii=False)
def line(n,rs):
    if rs: print(f"{n:34s} n={len(rs):3d} acc={mean(r['acc'] for r in rs):.2f} med={median(r['acc'] for r in rs):.2f} hit={mean(r['tpr'] for r in rs):.2f} fp_hard={mean(r['fh'] for r in rs):.2f} fp_rand={mean(r['fr'] for r in rs):.2f} pass={mean(r['acc']>=PASS for r in rs):.0%} clear&pass={mean(r['acc']>=PASS and r.get('type')!='unclear' for r in rs):.0%}")
line('CONTROL wrong label',[r for r in R if r['model']=='control'])
for m in('haiku','sonnet'):
    M=[r for r in R if r['model']==m]; print(); line(m,M)
    for g in('hi','lo'): line(f'  {m} group {g}',[r for r in M if r['group']==g])
    for t in('concept','grammar','formatting','unclear'): line(f'  {m} {t}',[r for r in M if r['type']==t])
    for c in range(1,6): line(f'  {m} confidence {c}',[r for r in M if r['confidence']==c])
    for a,b in((0,2),(2,4),(4,6),(6,10),(10,20),(20,999)): line(f'  {m} max act {a}-{b}',[r for r in M if a<=r['max_act']<b])
h={r['feature']:r for r in R if r['model']=='haiku'}; s={r['feature']:r for r in R if r['model']=='sonnet'}
both=[f for f in h if f in s]; dif=[s[f]['acc']-h[f]['acc'] for f in both]; se=(sum((x-mean(dif))**2 for x in dif)/(len(dif)-1)/len(dif))**.5
print(f"\npaired sonnet-haiku {mean(dif):+.3f} ± {1.96*se:.3f}; sonnet better {sum(x>0 for x in dif)}, haiku better {sum(x<0 for x in dif)}, tie {sum(x==0 for x in dif)}")
P2=lambda r:r['acc']>=PASS and r['type']!='unclear'
print('clear&pass both',sum(P2(h[f]) and P2(s[f]) for f in both),'only sonnet',sum(P2(s[f]) and not P2(h[f]) for f in both),'only haiku',sum(P2(h[f]) and not P2(s[f]) for f in both),'neither',sum(not P2(h[f]) and not P2(s[f]) for f in both))
print('\nBest concepts');
for r in sorted((r for r in s.values() if r['type']=='concept' and P2(r)),key=lambda r:(-r['acc'],-r['max_act']))[:30]: print(f"  {r['feature']} acc={r['acc']:.2f} max={r['max_act']} {r['label']}")
print('\nConfident but failed')
for r in sorted((r for r in R if r['model']!='control' and r['confidence']>=4 and r['acc']<PASS),key=lambda r:r['acc'])[:14]: print(f"  {r['model']} {r['feature']} acc={r['acc']:.2f} hit={r['tpr']:.2f} {r['label']}")
