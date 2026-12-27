"""Check labels, then write blind test batches (label + shuffled snippets, no answers)."""
import json, random
from collections import Counter
from pathlib import Path
P=Path(__file__).resolve().parent.parent/'pilot'; rng=random.Random(99); PARTS=8
feats=json.load(open(P/'features.json'))[:PARTS*25]
labels={}
for m in ('haiku','sonnet'):
    labels[m]={}
    for i in range(PARTS):
        rows=[json.loads(l) for l in (P/f'labels/{m}/part{i:02d}.jsonl').read_text().splitlines() if l.strip()]
        want=[f['feature'] for f in feats[i*25:i*25+25]]
        assert [r['feature'] for r in rows]==want,(m,i)
        for r in rows:
            assert r['type'] in('concept','grammar','formatting','unclear') and 1<=r['confidence']<=5,(m,r)
            labels[m][r['feature']]=r
    print(m,Counter(r['type'] for r in labels[m].values()),'conf',Counter(r['confidence'] for r in labels[m].values()))
(P/'test_in').mkdir(exist_ok=True); (P/'test_out').mkdir(exist_ok=True)
key={}; n=0
# 4 testers; each sees 100 features once, labels alternating between models, plus 10 wrong-label controls
for a in range(4):
    chunk=feats[(a//2)*100:(a//2)*100+100]; items=[]
    for i,f in enumerate(chunk):
        m='haiku' if (i+a)%2 else 'sonnet'
        items.append((f,m,labels[m][f['feature']]['label'],False))
    other=feats[100:200] if a<2 else feats[:100]
    clear=[g for g in other if labels['sonnet'][g['feature']]['type']!='unclear']
    for f,g in zip(rng.sample(other,10),rng.sample(clear,10)):
        if f is not g: items.append((f,'control',labels['sonnet'][g['feature']]['label'],True))
    rng.shuffle(items); size=-(-len(items)//5)
    for b in range(5):
        s=''
        for f,m,lab,ctl in items[b*size:b*size+size]:
            n+=1; k=f'Q{n:03d}'
            it=f['test_items'][:]; rng.shuffle(it)
            key[k]=dict(feature=f['feature'],model=m,control=ctl,y=[x['y'] for x in it],kind=[x['kind'] for x in it])
            s+=f'## {k}\nLABEL: {lab}\n'+''.join(f"{j+1}. {x['text']}\n" for j,x in enumerate(it))+'\n'
        (P/'test_in'/f't{a}_{b}.txt').write_text(s)
json.dump(key,open(P/'test_key.json','w'))
print(n,'items; max file bytes',max(p.stat().st_size for p in (P/'test_in').glob('*.txt')))
