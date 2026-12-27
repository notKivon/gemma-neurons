"""prep_run_test.py RUN : blind test for clear labels with confidence<5, plus spot checks of confidence 5 and wrong-label controls."""
import json, random, sys
from collections import Counter
from pathlib import Path
P=Path(__file__).resolve().parent.parent/'runs'/sys.argv[1]; rng=random.Random(sys.argv[1]+'test')
AGENTS,SPOT,CTRL=int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
B=json.load(open(P/'meta.json'))['batch']
feats=json.load(open(P/'features.json')); L={}
for a in range(len(feats)//B):
    rows=[json.loads(l) for l in (P/f'labels/a{a:02d}.jsonl').read_text().splitlines() if l.strip()]
    want=[f['feature'] for f in feats[a*B:a*B+B]]; got=[r['feature'] for r in rows]
    assert got==want,(a,len(got),[(x,y) for x,y in zip(got,want) if x!=y][:3])
    for r in rows:
        assert r['type'] in('concept','grammar','formatting','unclear') and r['confidence'] in range(1,6),r
        L[r['feature']]=r
print(Counter(r['type'] for r in L.values()),sorted(Counter(r['confidence'] for r in L.values()).items()))
F={f['feature']:f for f in feats}; clear=[x for x in L.values() if x['type']!='unclear']
five=[r['feature'] for r in clear if r['confidence']==5]; rest=[r['feature'] for r in clear if r['confidence']<5]
spot=rng.sample(five,min(SPOT,len(five))); items=[(f,'test',L[f]['label']) for f in rest]+[(f,'spot',L[f]['label']) for f in spot]
picked=rest+spot; skipped=[f for f in five if f not in spot]
for f in rng.sample(skipped if len(skipped)>=CTRL else picked,CTRL):
    items.append((f,'control',L[rng.choice([g for g in five if g!=f])]['label']))
rng.shuffle(items); key={}; n=0
per=-(-len(items)//AGENTS); size=-(-per//6)
for a in range(AGENTS):
    for b in range(6):
        s=''
        for f,role,lab in items[a*per:a*per+per][b*size:b*size+size]:
            n+=1; k=f'Q{n:04d}'; it=F[f]['test_items'][:]; rng.shuffle(it)
            key[k]=dict(feature=f,role=role,y=[x['y'] for x in it],kind=[x['kind'] for x in it])
            s+=f'## {k}\nLABEL: {lab}\n'+''.join(f"{j+1}. {x['text']}\n" for j,x in enumerate(it))+'\n'
        (P/'test_in'/f't{a:02d}_{b}.txt').write_text(s)
json.dump(key,open(P/'test_key.json','w'))
print('clear',len(clear),'conf5',len(five),'tested',len(rest),'spot',len(spot),'control',CTRL,'| items',n,'per agent',per,'max bytes',max(p.stat().st_size for p in (P/'test_in').glob('*')))
