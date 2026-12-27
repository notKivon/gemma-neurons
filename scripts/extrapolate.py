import json,duckdb
from pathlib import Path
P=Path(__file__).resolve().parent.parent
R=json.load(open(P/'pilot/results.json'))
con=duckdb.connect()
tot=con.execute(f"select count(*) filter(m<4),count(*) filter(m>=4 and m<6),count(*) filter(m>=6 and m<10),count(*) filter(m>=10) from (select max(activation) m from read_parquet('{P}/data/raw/layer17_max_activations.parquet') group by feature)").fetchone()
def wil(k,n,z=1.96):
    p=k/n;d=1+z*z/n;c=p+z*z/2/n;h=z*(p*(1-p)/n+z*z/4/n/n)**.5;return (c-h)/d,(c+h)/d
for (a,b),N in zip(((0,4),(4,6),(6,10),(10,1e9)),tot):
    for m in('haiku','sonnet'):
        r=[x for x in R if x['model']==m and a<=x['max_act']<b]; ok=[x for x in r if x['acc']>=.75 and x['type']!='unclear']; c=[x for x in ok if x['type']=='concept']
        print(a,b,'layer total',N,m,'n',len(r),'good',len(ok),f"{len(ok)/len(r):.0%}",[round(x,2) for x in wil(len(ok),len(r))],'concept',len(c),f"{len(c)/len(r):.0%}")
r=[x for x in R if x['model']=='sonnet' and x['max_act']>=6]; ok=[x for x in r if x['acc']>=.75 and x['type']!='unclear']; c=[x for x in ok if x['type']=='concept']
print('>=6',tot[2]+tot[3],len(r),len(ok),wil(len(ok),len(r)),'concept',len(c),wil(len(c),len(r)))
