"""3D positions for the graph made by map_graph.py -> map/work/layout3d.npz
uv run --no-project --python 3.12 --with numpy,igraph python scripts/map_layout3d.py"""
import random,numpy as np,igraph as ig
from pathlib import Path
W=Path(__file__).resolve().parent.parent/'map/work'; z=np.load(W/'graph.npz'); E,w,c,lift=z['E'],z['w'],z['c'],z['lift']; n=len(c); k=len(lift)
size=np.bincount(c,minlength=k); rad=1.25*np.cbrt(size); GAP=6.5
def relax(Q,rad,A,gap,steps,pl):   # linked spheres pull together, overlapping ones push apart
    for it in range(steps):
        d=Q[None]-Q[:,None]; r=np.sqrt((d**2).sum(2))+1e-9; need=rad[:,None]+rad[None]+gap; cool=1-it/steps
        push=np.clip(need-r,0,None); np.fill_diagonal(push,0); pull=A*np.clip(r-need,0,None)*pl*cool
        Q=Q+((pull-push*.22)[...,None]*d/r[...,None]).sum(1); Q=Q-Q*.002*cool
    return Q
A=np.where(lift>1.3,np.minimum(lift,5),0); g=ig.Graph.Weighted_Adjacency(np.triu(np.maximum(lift,.05),1).tolist(),mode='upper')
top=np.argsort(-lift,1)[:,:4]; best=None   # keep the layout where most themes' 4 strongest links are among their 10 nearest neighbours
for s,pl in [(s,pl) for s in range(5) for pl in(.002,.006,.02)]:
    random.seed(s); ig.set_random_number_generator(random)
    Q=np.array(g.layout_fruchterman_reingold(dim=3,weights='weight',niter=1500).coords); Q-=Q.mean(0); Q*=62/np.sqrt((Q**2).sum(1)).mean()
    Q=relax(Q,rad,A,GAP,900,pl); d=np.sqrt(((Q[None]-Q[:,None])**2).sum(2)); nn=np.argsort(d+np.eye(k)*1e9,1)[:,:10]; score=-np.mean([len(set(top[q])&set(nn[q]))/4 for q in range(k)])
    if best is None or score<best[0]: best=(score,Q,s,pl)
Q=best[1]-best[1].mean(0); Y=np.zeros((n,3))
for q in range(k):
    m=np.where(c==q)[0]; pos={int(x):i for i,x in enumerate(m)}; s=(c[E[:,0]]==q)&(c[E[:,1]]==q)
    random.seed(q); ig.set_random_number_generator(random)
    y=np.array(ig.Graph(n=len(m),edges=[(pos[int(a)],pos[int(b)]) for a,b in E[s]]).layout_fruchterman_reingold(dim=3,weights=np.maximum(w[s],.05).tolist(),niter=500).coords)
    y-=np.median(y,0); r=np.sqrt((y**2).sum(1))+1e-9; rk=np.empty(len(r)); rk[np.argsort(r)]=np.arange(len(r)); y*=(np.cbrt((rk+.5)/len(r))*rad[q]/r)[:,None]
    for _ in range(100):       # spread dots evenly through the ball
        d=y[None]-y[:,None]; rr=np.sqrt((d**2).sum(2))+1e-9; p=np.clip(1.75-rr,0,None); np.fill_diagonal(p,0); y-=(p[...,None]*d/rr[...,None]).sum(1)*.2
        o=np.sqrt((y**2).sum(1)); y*=np.minimum(1,rad[q]/np.maximum(o,1e-9))[:,None]
    Y[m]=y+Q[q]
np.savez(W/'layout3d.npz',Y=Y,Q=Q,rad=rad); d=np.sqrt(((Q[None]-Q[:,None])**2).sum(2)); ov=(rad[:,None]+rad[None]-d); np.fill_diagonal(ov,-9)
near=np.argsort(d+np.eye(k)*1e9,1)[:,:6]; print('strongest links kept nearby %.0f%% (chance 12%%)'%(-best[0]*100),best[2:],'overlaps',(ov>0).sum()//2,'radius %.0f'%np.sqrt((Y**2).sum(1)).max())
nm=(W.parent/'theme_names.txt').read_text().strip().split('\n')
for q in(36,79,18,3): print(nm[q],'->',[nm[j] for j in near[q][:4]])
