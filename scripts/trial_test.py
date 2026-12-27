"""trial_test.py build|score : compare labellers on run4's first 100 features with one shared blind test."""
import json, random, sys
from collections import Counter
from pathlib import Path
from statistics import mean
P=Path(__file__).resolve().parent.parent/'runs/run4'; T=P/'trial'; M=('sonnet','sol'); PASS=.75; FILES=6
feats=json.load(open(P/'features.json'))[:100]; F={f['feature']:f for f in feats}; L={}
for m in M:
    rows=[json.loads(l) for l in (T/f'{m}.jsonl').read_text().splitlines() if l.strip()]
    assert [r['feature'] for r in rows]==[f['feature'] for f in feats],m
    assert all(r['label'] and r['type'] in('concept','grammar','formatting','unclear') and r['confidence'] in range(1,6) for r in rows),m
    L[m]={r['feature']:r for r in rows}
if sys.argv[1]=='build':
    rng=random.Random(404); key={}; n=0; order=[f['feature'] for f in feats]; rng.shuffle(order)
    for m in M: print(m,dict(Counter(r['type'] for r in L[m].values())),sorted(Counter(r['confidence'] for r in L[m].values()).items()),'words',round(mean(len(r['label'].split()) for r in L[m].values()),1))
    # 2 judges, each sees every feature once, with labellers rotated; unclear labels count as failures so are not tested
    for a in range(len(M)):
        items=[]
        for i,f in enumerate(order):
            m=M[(i+a)%len(M)]
            if L[m][f]['type']!='unclear': items.append((f,m,L[m][f]['label']))
        shown=[f for f,_,_ in items]
        for f in rng.sample(shown,15):
            m=rng.choice(M); g=rng.choice([g for g in order if g!=f and L[m][g]['type']!='unclear']); items.append((f,'control',L[m][g]['label']))
        rng.shuffle(items); size=-(-len(items)//FILES); ids=[]
        for b in range(FILES):
            s=''
            for f,m,lab in items[b*size:b*size+size]:
                n+=1; q=f'Q{n:04d}'; ids.append(q); it=F[f]['test_items'][:]; rng.shuffle(it); key[q]=dict(feature=f,model=m,judge=a,y=[x['y'] for x in it],kind=[x['kind'] for x in it])
                s+=f'## {q}\nLABEL: {lab}\n'+''.join(f"{j+1}. {x['text']}\n" for j,x in enumerate(it))+'\n'
            (P/'trial/test_in'/f'trial{a}_{b}.txt').write_text(s)
        print('judge',a,ids[0],ids[-1],len(ids))
    json.dump(key,open(T/'key.json','w'))
else:
    key=json.load(open(T/'key.json')); tag=sys.argv[2] if len(sys.argv)>2 else 'trial'; ans={}
    for p in (P/'trial/test_out').glob(f'{tag}[0-9].jsonl'):
        for l in p.read_text().splitlines():
            if l.strip(): r=json.loads(l); assert r['id'] not in ans and all(1<=x<=8 for x in r['match']); ans[r['id']]=set(r['match'])
    print('missing',sorted(set(key)-set(ans)),'extra',sorted(set(ans)-set(key))); S={m:{} for m in M}; C=[]
    for q,k in key.items():
        h=[i+1 in ans[q] for i in range(8)]; t=mean(x for x,y in zip(h,k['y']) if y); fp=mean(x for x,y in zip(h,k['y']) if not y); d=dict(acc=(t+1-fp)/2,t=t,fp=fp)
        if k['model']=='control': C.append(d['acc'])
        else: S[k['model']][k['feature']]=d
    print('controls passing',sum(x>=PASS for x in C),'/',len(C)); good={}
    for m in M:
        s=S[m]; good[m]={f for f,d in s.items() if d['acc']>=PASS}; five=[f for f in s if L[m][f]['confidence']==5]
        print(f"{m:7s} usable {len(good[m])}/100 | clear {len(s)} pass {len(good[m])/len(s):.0%} acc {mean(d['acc'] for d in s.values()):.3f} hit {mean(d['t'] for d in s.values()):.2f} fp {mean(d['fp'] for d in s.values()):.2f} | conf5 {len(set(five)&good[m])}/{len(five)} | concepts usable {sum(L[m][f]['type']=='concept' for f in good[m])}")
    for m in M[1:]:
        both=[f for f in S[m] if f in S['sonnet']]; d=[S[m][f]['acc']-S['sonnet'][f]['acc'] for f in both]; mu=mean(d); se=(sum((x-mu)**2 for x in d)/(len(d)-1)/len(d))**.5
        print(f"{m} - sonnet: usable {len(good[m])-len(good['sonnet']):+d} (only {m} {len(good[m]-good['sonnet'])}, only sonnet {len(good['sonnet']-good[m])}); paired acc {mu:+.3f} ± {1.96*se:.3f}")
