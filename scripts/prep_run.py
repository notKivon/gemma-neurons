"""prep_run.py RUN N MIN_ACT [BATCH=100] [strongest] : lean batches (8 label examples, 4+4 test snippets), skipping features already used."""
import duckdb, json, random, re, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
P=Path(__file__).resolve().parent.parent; RAW=P/'data/raw/layer17_max_activations.parquet'
RUN,N,MIN=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); OUT=P/'runs'/RUN
BATCH=int(sys.argv[4]) if len(sys.argv)>4 else 100; STRONG='strongest' in sys.argv
assert not (OUT/'features.json').exists(),'run already prepared'
rng=random.Random(RUN); used={f['feature'] for p in [P/'pilot/features.json',*P.glob('runs/*/features.json')] for f in json.load(open(p))}
con=duckdb.connect(); con.execute(f"create table T as select * from read_parquet('{RAW}')")
mx=dict(con.execute("select feature,max(activation) from T group by 1").fetchall())
def mark(toks,acts):
    t=max(acts)*.5; s='';on=False
    for tok,a in zip(toks,acts):
        h=a>=t and a>0
        if h and not on: lead=tok[:len(tok)-len(tok.lstrip())]; s+=lead+'«'+tok[len(lead):]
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
spread=lambda n,k:{round(i*(n-1)/(k-1)) for i in range(k)}
cand=sorted(f for f,m in mx.items() if m>=MIN and f not in used); rng.shuffle(cand)
if STRONG: cand.sort(key=lambda f:-mx[f])
d=load(cand[:int(N*1.4)]); feats=[]; drop=[]
for f in cand[:int(N*1.4)]:
    if len(feats)==N: break
    ex=dedupe(d[f])
    if len(ex)<12: drop.append(f); continue
    test={1+i for i in spread(len(ex)-1,4)}
    rest=[e for i,e in enumerate(ex) if i not in test]; tr=[rest[i] for i in sorted(spread(len(rest),8))]
    feats.append(dict(feature=f,max_act=round(mx[f],2),train=[(round(a,1),m) for a,_,m in tr],test=[(c,m) for i,(_,c,m) in enumerate(ex) if i in test]))
print(len(cand),'available;',len(feats),'kept;',len(drop),'dropped as mostly duplicates')
rng.shuffle(feats)
chosen={f['feature'] for f in feats}|used
pf=[f for f,m in mx.items() if m>=4 and f not in chosen]; rng.shuffle(pf); pf=pf[:6000]; pd=load(pf)
pool=[(f,e) for f in pf for e in rng.sample(pd[f],5)]
V=TfidfVectorizer(sublinear_tf=True,min_df=2,max_features=60000); X=V.fit_transform([e[1] for _,e in pool])
S=X@V.transform([' '.join(c for c,_ in f['test']) for f in feats]).T; S=S.toarray()
for j,f in enumerate(feats):
    order=np.argsort(-S[:,j]); own=[shing(c) for c,_ in f['test']]
    ok=lambda i: all(not (shing(pool[i][1][1])&o) for o in own)
    hard=[i for i in rng.sample(list(order[75:750]),40) if ok(i)][:2]
    rnd=[i for i in rng.sample(range(len(pool)),40) if ok(i) and i not in hard][:2]
    f['test_items']=[dict(y=1,kind='pos',text=m) for _,m in f['test']]+[dict(y=0,kind='hard',text=pool[i][1][2]) for i in hard]+[dict(y=0,kind='rand',text=pool[i][1][2]) for i in rnd]
    del f['test']; assert len(f['test_items'])==8 and len(f['train'])==8
for x in('label_in','labels','test_in','test_out'): (OUT/x).mkdir(parents=True,exist_ok=True)
json.dump(dict(batch=BATCH),open(OUT/'meta.json','w'))
json.dump(feats,open(OUT/'features.json','w'),ensure_ascii=False)
for a in range(0,N,BATCH):
    for b in range(BATCH//25):
        s=''.join(f"## FEATURE {f['feature']}\n"+''.join(f"[{x}] {m}\n" for x,m in f['train'])+'\n' for f in feats[a+b*25:a+b*25+25])
        (OUT/'label_in'/f'a{a//BATCH:02d}_{b}.txt').write_text(s)
sz=[p.stat().st_size for p in (OUT/'label_in').glob('*')]; print(len(sz),'files, max bytes',max(sz))
