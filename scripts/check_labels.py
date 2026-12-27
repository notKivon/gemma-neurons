"""check_labels.py RUN : report missing, malformed or misordered label batches."""
import json, sys
from collections import Counter
from pathlib import Path
P=Path(__file__).resolve().parent.parent/'runs'/sys.argv[1]; B=json.load(open(P/'meta.json'))['batch']
F=[f['feature'] for f in json.load(open(P/'features.json'))]; T=Counter(); C=Counter()
for a in range(len(F)//B):
    p=P/f'labels/a{a:02d}.jsonl'; want=F[a*B:a*B+B]
    if not p.exists(): print(f'a{a:02d} missing'); continue
    rows=[];bad=0
    for l in p.read_text().splitlines():
        try: r=json.loads(l); assert r['label'] and r['type'] in('concept','grammar','formatting','unclear') and r['confidence'] in range(1,6); rows.append(r)
        except Exception: bad+=bool(l.strip())
    got=[r['feature'] for r in rows]; t=Counter(r['type'] for r in rows); T+=t; C+=Counter(r['confidence'] for r in rows)
    print(f'a{a:02d}','OK ' if got==want and not bad else f'PROBLEM rows={len(got)} bad={bad} missing={sorted(set(want)-set(got))[:8]} extra={sorted(set(got)-set(want))[:8]} dup={len(got)-len(set(got))}',dict(t))
print(T,sorted(C.items()))
