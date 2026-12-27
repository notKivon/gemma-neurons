"""Sample features, dedupe examples, split into label/test sets, write labelling batches."""
import duckdb, json, random, re, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
P=Path(__file__).resolve().parent.parent; OUT=P/'pilot'; RAW=P/'data/raw/layer17_max_activations.parquet'
rng=random.Random(17); CUT=4.0
con=duckdb.connect(); con.execute(f"create view T as select * from read_parquet('{RAW}')")
mx=dict(con.execute("select feature,max(activation) from T group by 1").fetchall())
hi=sorted(f for f,m in mx.items() if m>=CUT); lo=sorted(f for f,m in mx.items() if m<CUT)
rng.shuffle(hi); rng.shuffle(lo)

def mark(toks,acts):
    """Wrap runs of tokens at >=50% of this context's peak in « »."""
    t=max(acts)*.5; s='';on=False
    for tok,a in zip(toks,acts):
        h=a>=t and a>0
        if h and not on:
            lead=tok[:len(tok)-len(tok.lstrip())]; s+=lead+'«'+tok[len(lead):]
        elif on and not h: s+='»'+tok
        else: s+=tok
        on=h
    return (s+('»' if on else '')).replace('\n',' ⏎ ').strip()
def shing(c):
    w=re.findall(r'\w+',c.lower()); return {tuple(w[i:i+4]) for i in range(max(1,len(w)-3))}
def load(fs):
    d={}
    for f,a,c,ta,ct in con.execute(f"select feature,activation,context,token_activations,context_tokens from T where feature in ({','.join(map(str,fs))}) order by feature,activation desc,context").fetchall():
        d.setdefault(f,[]).append((a,c,mark(json.loads(ct),json.loads(ta))))
    return d
def dedupe(ex):
    keep=[];sh=[]
    for e in ex:
        s=shing(e[1])
        if all(len(s&k)/max(1,min(len(s),len(k)))<.4 for k in sh): keep.append(e); sh.append(s)
    return keep
feats=[];dropped={'hi':0,'lo':0}
for name,pool,n in(('hi',hi,240),('lo',lo,60)):
    cand=pool[:n*2]; d=load(cand); got=0
    for f in cand:
        if got==n: break
        ex=dedupe(d[f])
        if len(ex)<12: dropped[name]+=1; continue
        k=8 if len(ex)>=16 else 5
        # held-out spread evenly over the activation ranking, never the very top example
        test={round(1+i*(len(ex)-2)/(k-1)) for i in range(k)}
        feats.append(dict(feature=f,group=name,max_act=round(mx[f],2),n_unique=len(ex),
            train=[(round(a,1),m) for i,(a,c,m) in enumerate(ex) if i not in test][:12],
            test=[(round(a,1),m,c) for i,(a,c,m) in enumerate(ex) if i in test])); got+=1
    print(name,'kept',got,'dropped for <12 unique examples',dropped[name],'of',got+dropped[name])
# negatives: half random, half moderately similar text (tf-idf rank 100-1000 of a 40k pool)
chosen={f['feature'] for f in feats}
pf=[f for f in hi[600:] if f not in chosen][:8000]; pd=load(pf)
pool=[(f,e) for f in pf for e in rng.sample(pd[f],5)]
V=TfidfVectorizer(sublinear_tf=True,min_df=2,max_features=60000); X=V.fit_transform([e[1] for _,e in pool])
for f in feats:
    n=len(f['test']); q=np.asarray(V.transform([' '.join(c for _,_,c in f['test'])]).todense()).ravel()
    order=np.argsort(-(X@q))
    own=[shing(c) for _,_,c in f['test']]; 
    ok=lambda i: all(not (shing(pool[i][1][1])&o) for o in own)
    hard=[i for i in rng.sample(list(order[100:1000]),60) if ok(i)][:n//2]
    rnd=[i for i in rng.sample(range(len(pool)),60) if ok(i) and i not in hard][:n-n//2]
    items=[dict(y=1,kind='pos',text=m) for _,m,_ in f['test']]+[dict(y=0,kind='hard',text=pool[i][1][2]) for i in hard]+[dict(y=0,kind='rand',text=pool[i][1][2]) for i in rnd]
    rng.shuffle(items); f['test_items']=items; f['test']=[(a,m) for a,m,_ in f['test']]
rng.shuffle(feats)
json.dump(feats,open(OUT/'features.json','w'),ensure_ascii=False)
(OUT/'label_in').mkdir(exist_ok=True)
for b in range(0,len(feats),25):
    s=''
    for f in feats[b:b+25]:
        s+=f"## FEATURE {f['feature']}\n"+''.join(f"[{a}] {m}\n" for a,m in f['train'])+'\n'
    p=OUT/'label_in'/f'part{b//25:02d}.txt'; p.write_text(s)
print(len(feats),'features; label chars',sum(p.stat().st_size for p in (OUT/'label_in').glob('*.txt')))
