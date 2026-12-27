"""Write the static site data -> map/site/data/.   uv run --no-project --python 3.12 --with duckdb,numpy python scripts/map_data.py"""
import csv,json,re,shutil,numpy as np,duckdb
from pathlib import Path
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent.parent; OUT=P/'map/site/data'; z=np.load(P/'map/work/graph.npz'); lay=np.load(P/'map/work/layout3d.npz')
names=(P/'map/theme_names.txt').read_text().strip().split('\n'); f,E,c=[z[k] for k in('f','E','c')]; Y,Q,rad=[lay[k] for k in('Y','Q','rad')]; n=len(f); k=len(rad); assert len(names)==k,(len(names),k)
R={int(r['feature']):r for r in csv.DictReader(open(P/'layer17_labels.csv'))}; r2=lambda v:round(float(v),2)
cap=lambda s:s[0].upper()+s[1:]
# flat layout from map_graph.py, centred, with y pointing up like the 3D one
Y2,Q2,rad2=z['Y'],z['Q'],z['rad']; mid=((Q2-rad2[:,None]).min(0)+(Q2+rad2[:,None]).max(0))/2; Y2,Q2=[(v-mid)*[1,-1] for v in(Y2,Q2)]
# examples: matched part marked with « », emails and phone numbers masked
def mark(toks,acts):
    t=max(acts)*.5; s='';on=False
    for tok,a in zip(toks,acts):
        h=a>=t and a>0
        if h and not on: lead=tok[:len(tok)-len(tok.lstrip())]; s+=lead+'«'+tok[len(lead):]
        elif on and not h: s+='»'+tok
        else: s+=tok
        on=h
    return re.sub(r'\s*\n\s*',' ⏎ ',s+('»' if on else '')).strip()
M='[«»]*'
MAIL=re.compile(r'[\w.+«»-]+@[\w«»-]+(?:\.[\w«»-]+)+'); PHONE=re.compile(r'(?<![\w/.])(?:\+?[\d«»]{1,5}[\s.-]?)?\(?[\d«»]{3,6}\)?[\s.-][\d«»]{3,5}[\s.-][\d«»]{3,6}(?![\w/])'); PH2=re.compile(r'\+[\d«»][\d«»\s().-]{7,}\d'); SSN=re.compile(r'(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)')
stat=Counter()
def mask(s):
    def m1(m): stat['email']+=1; a,b=m[0].split('@',1); return re.sub(r'\w','•',a)+'@'+b
    def m2(m): stat['phone']+=1; return re.sub(r'\d','•',m[0])
    return SSN.sub(m2,PH2.sub(m2,PHONE.sub(m2,MAIL.sub(m1,s))))
def shing(t): q=re.findall(r'\w+',t.lower()); return {tuple(q[i:i+4]) for i in range(max(1,len(q)-3))}
con=duckdb.connect(); D=defaultdict(list)
for a,b,ctx,ta,ct in con.execute(f"select feature,activation,context,token_activations,context_tokens from read_parquet('{P}/data/raw/layer17_max_activations.parquet') where feature in (select unnest(?::int[])) order by feature,activation desc,context",[f.tolist()]).fetchall(): D[a].append((b,ctx,ta,ct))
shutil.rmtree(OUT,ignore_errors=True); (OUT/'examples').mkdir(parents=True); few=0; sh=defaultdict(dict)
for i,x in enumerate(f.tolist()):
    got=[];seen=[]
    for b,ctx,ta,ct in D[x]:
        s=shing(ctx)
        if any(len(s&t)/max(1,min(len(s),len(t)))>=.4 for t in seen): continue
        seen.append(s); got.append([round(b,1),mask(mark(json.loads(ct),json.loads(ta)))])
        if len(got)==5: break
    few+=len(got)<3; sh[int(c[i])][x]=got
for q,d in sh.items(): (OUT/f'examples/{q}.json').write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
ty=['concept','grammar','formatting']; pct=lambda r:round(float(r['score'])*100) if r['status']=='passed' else -1
# strongest theme-to-theme links: well above what theme size alone explains
L,lift=z['L'],z['lift']; tl={(min(a,int(b)),max(a,int(b))) for a in range(k) for b in np.argsort(-lift[a])[:4] if lift[a,b]>1.5}
cnt=np.zeros((k,k),int); np.add.at(cnt,(c[E[:,0]],c[E[:,1]]),1); cnt=cnt+cnt.T
J=dict(id=f.tolist(),x=[r2(v) for v in Y[:,0]],y=[r2(v) for v in Y[:,1]],z=[r2(v) for v in Y[:,2]],x2=[r2(v) for v in Y2[:,0]],y2=[r2(v) for v in Y2[:,1]],theme=c.tolist(),type=[ty.index(R[x]['type']) for x in f.tolist()],label=[cap(R[x]['label']) for x in f.tolist()],
 peak=[round(float(R[x]['max_activation']),1) for x in f.tolist()],score=[pct(R[x]) for x in f.tolist()],
 links=[[int(a),int(b),r2(co) if d else 0,int(s)] for (a,b),co,d,s in zip(E,z['cos'],z['isd'],z['sh'])],
 themes=[dict(name=nm,x=r2(q[0]),y=r2(q[1]),z=r2(q[2]),r=r2(r),x2=r2(p[0]),y2=r2(p[1]),r2=r2(s)) for nm,q,r,p,s in zip(names,Q,rad,Q2,rad2)],themeLinks=[[a,b,r2(lift[a,b]),int(cnt[a,b])] for a,b in sorted(tl)])
(OUT/'map.json').write_text(json.dumps(J,ensure_ascii=False,separators=(',',':')))
print(stat,'features with <3 examples',few,'theme links',len(tl),'map.json %.1fMB'%((OUT/'map.json').stat().st_size/1e6),'examples %.1fMB'%(sum(p.stat().st_size for p in OUT.glob('examples/*'))/1e6))
