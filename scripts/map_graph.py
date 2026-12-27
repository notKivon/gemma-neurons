"""Connection graph, themes and island layout -> map/work/graph.npz, clusters.txt, layout.png
uv run --no-project --python 3.12 --with duckdb,numpy,scipy,umap-learn,leidenalg,igraph,matplotlib,scikit-learn python scripts/map_graph.py"""
import csv,numpy as np,duckdb,igraph as ig,leidenalg as la
from pathlib import Path
from collections import Counter
P=Path(__file__).resolve().parent.parent; OUT=P/'map/work'; OUT.mkdir(parents=True,exist_ok=True)
R=[r for r in csv.DictReader(open(P/'layer17_labels.csv')) if r['status'] not in('failed','unclear')]
f=np.array([int(r['feature']) for r in R]); ix={x:i for i,x in enumerate(f)}; n=len(f)
W=np.fromfile(P/'data/raw/layer17_W_dec.f32','<f4').reshape(49152,1536)[f]; W/=np.linalg.norm(W,axis=1,keepdims=True)
S=W@W.T; np.fill_diagonal(S,-1)
# direction links: each feature's 8 nearest, if above the 99.9th percentile of all pairs
K=8; CUT=float(np.percentile(S[::10],99.9)); D=set()
for i in range(n):
    for j in np.argpartition(-S[i],K)[:K]:
        if S[i,j]>CUT: D.add((min(i,int(j)),max(i,int(j))))
# co-firing links: at least 2 of the 20 strongest snippets are the same text
con=duckdb.connect(); con.execute(f"create table C as select distinct feature,md5(context_tokens) h from read_parquet('{P}/data/raw/layer17_max_activations.parquet') where feature in (select unnest(?::int[]))",[f.tolist()])
T={(min(ix[a],ix[b]),max(ix[a],ix[b])):c for a,b,c in con.execute("select a.feature,b.feature,count(*) from C a join C b on a.h=b.h and a.feature<b.feature group by 1,2 having count(*)>=2").fetchall()}
E=sorted(D|set(T)); cos=np.array([S[a,b] for a,b in E]); sh=np.array([T.get(e,0) for e in E]); isd=np.array([e in D for e in E])
w=np.clip(np.clip((cos-.09)/.2,.02,None)+sh/8,.02,1.5); EL=E; E=np.array(E)
# themes: the model's links plus each label's 10 closest labels by meaning (used for grouping only, never drawn as links)
z=np.load(OUT/'emb.npz'); assert (z['f']==f).all(); M=z['X']@z['X'].T; np.fill_diagonal(M,-1); gw=dict(zip(EL,(w*.5).tolist()))
lo=np.percentile(M[::10],95)
for i in range(n):
    for j in np.argpartition(-M[i],10)[:10]:
        e=(min(i,int(j)),max(i,int(j))); gw[e]=max(gw.get(e,0),0)+float(np.clip((M[i,j]-lo)/(1-lo),.02,1))*.5
part=la.find_partition(ig.Graph(n=n,edges=list(gw)),la.RBConfigurationVertexPartition,weights=list(gw.values()),resolution_parameter=5,seed=7,n_iterations=6)
c=np.array(part.membership); deg=np.bincount(E.ravel(),minlength=n)
# fold tiny clusters into the theme they link to most; whatever is left is -1
MIN=12
for _ in range(3):
    size=Counter(c.tolist())
    for i in range(n):
        if size[c[i]]<MIN:
            v=Counter()
            for q in np.where((E==i).any(1))[0]:
                o=E[q].sum()-i
                if size[c[o]]>=MIN: v[int(c[o])]+=w[q]
            if v: c[i]=v.most_common(1)[0][0]
size=Counter(c.tolist()); keep=[k for k,v in size.most_common() if v>=MIN]; m={k:q for q,k in enumerate(keep)}; c=np.array([m.get(k,-1) for k in c]); k=len(keep)
print(f'cut {CUT:.3f} direction {len(D)} cofire {len(T)} both {len(D&set(T))} links {len(E)} unlinked {(deg==0).sum()} themes {k} outside themes {(c<0).sum()}')
# theme-to-theme links: weight relative to what theme sizes alone would give
L=np.zeros((k,k)); ok=(c[E]>=0).all(1)
np.add.at(L,(c[E[ok,0]],c[E[ok,1]]),w[ok]); L=L+L.T; tot=L.sum(1); lift=L/(np.outer(tot,tot)/tot.sum()); np.fill_diagonal(lift,0)
n_th=np.array([(c==q).sum() for q in range(k)]); rad=np.sqrt(n_th)*1.0
from sklearn.manifold import MDS
dist=1/(.15+np.minimum(lift,4)); np.fill_diagonal(dist,0)
Q=MDS(2,metric='precomputed' if 'metric_mds' in MDS().get_params() else True,**({} if 'metric_mds' in MDS().get_params() else {'dissimilarity':'precomputed'}),random_state=3,n_init=8,init='random').fit_transform(dist) if True else None
Q=(Q-Q.mean(0))/Q.std()*rad.sum()/9; Q[:,0]*=1.35
A=np.where(lift>1.3,np.minimum(lift,5),0)
for it in range(3000):
    d=Q[None]-Q[:,None]; r=np.sqrt((d**2).sum(2))+1e-9; need=rad[:,None]+rad[None]+3.2
    push=np.clip(need-r,0,None); np.fill_diagonal(push,0)
    pull=A*np.clip(r-need,0,None)*.0012*(1-it/3000)
    Q+=((pull-push*.25)[...,None]*d/r[...,None]).sum(1); Q-=Q*np.array([.0010,.0022])*(1-it/3000)
Y=np.zeros((n,2))
for q in range(k):
    mem=np.where(c==q)[0]; pos={int(x):y for y,x in enumerate(mem)}
    sel=(c[E[:,0]]==q)&(c[E[:,1]]==q); g=ig.Graph(n=len(mem),edges=[(pos[int(a)],pos[int(b)]) for a,b in E[sel]])
    import random; random.seed(q); ig.set_random_number_generator(random)
    y=np.array(g.layout_fruchterman_reingold(weights=np.maximum(w[sel],.05).tolist(),niter=600).coords); y-=np.median(y,0)
    r=np.hypot(*y.T); th=np.arctan2(y[:,1],y[:,0]); rk=np.empty(len(r)); rk[np.argsort(r)]=np.arange(len(r))
    y=np.c_[np.cos(th),np.sin(th)]*(np.sqrt((rk+.5)/len(r))*rad[q])[:,None]
    for _ in range(120):   # spread overlapping dots
        d=y[None]-y[:,None]; rr=np.sqrt((d**2).sum(2))+1e-9; p=np.clip(1.35-rr,0,None); np.fill_diagonal(p,0); y-=(p[...,None]*d/rr[...,None]).sum(1)*.25
        o=np.hypot(*y.T); y*=np.minimum(1,rad[q]/np.maximum(o,1e-9))[:,None]
    Y[mem]=y+Q[q]
# features outside every theme go in a band underneath
o=np.where(c<0)[0]; x0,x1=Y[c>=0,0].min(),Y[c>=0,0].max(); per=int((x1-x0)/1.7); base=Y[c>=0,1].max()+9
Y[o]=np.c_[x0+(np.arange(len(o))%per)*1.7,base+(np.arange(len(o))//per)*1.7]
np.savez(OUT/'graph.npz',f=f,E=E,cos=cos,sh=sh,isd=isd,w=w,c=c,Y=Y,Q=Q,rad=rad,L=L,lift=lift,cut=CUT)
from sklearn.feature_extraction.text import TfidfVectorizer
lab=[r['label'] for r in R]; V=TfidfVectorizer(stop_words='english',token_pattern=r'[a-zA-Z]{3,}'); X=V.fit_transform([' '.join(lab[i] for i in np.where(c==q)[0]) for q in range(k)]); voc=np.array(V.get_feature_names_out())
ins=np.zeros(n); sm=c[E[:,0]]==c[E[:,1]]; np.add.at(ins,E[sm].ravel(),np.repeat(w[sm],2)); rng=np.random.RandomState(1)
with open(OUT/'clusters.txt','w') as h:
    for q in range(k):
        mem=np.where(c==q)[0]; ty=Counter(R[i]['type'][0] for i in mem); core=mem[np.argsort(-ins[mem])[:6]]; rest=rng.permutation(np.setdiff1d(mem,core))[:6]
        h.write(f"#{q} n={len(mem)} {dict(ty)} | {', '.join(voc[np.argsort(-X[q].toarray()[0])[:9]])}\n"+''.join(f'  - {lab[i][:85]}\n' for i in core)+''.join(f'  ~ {lab[i][:85]}\n' for i in rest))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(16,11)); tc={'concept':'C0','grammar':'C1','formatting':'C2'}; ax.scatter(*Y.T,c=[tc[r['type']] for r in R],s=3)
for q in range(k): ax.text(*Q[q],str(q),fontsize=9,weight='bold',ha='center')
ax.invert_yaxis(); ax.set_aspect('equal'); fig.tight_layout(); fig.savefig(OUT/'layout.png',dpi=70)
