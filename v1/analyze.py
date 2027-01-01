from lab import *
from pathlib import Path
import csv,sqlite3
from itertools import groupby
stages=['screen','refine','scale','tune','test','speechval','replicate','calibration','timed','followval','follow','long']
def groups(rows,fields):
    d=collections.defaultdict(list)
    for r in rows:d[tuple(r[f] for f in fields)].append(r)
    return d
def grouped(stage):
    return groups(read(stage),['name','net','k'])
def csvout(n,rows):
    if not rows:return
    with open(n+'.csv','w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summary(stage):
    data=read(stage)
    result=[]
    for (name,net,k,lr),g in groups(data,['name','net','k','lr']).items():
        z=dict(stage=stage,name=name,net=net,k=k,lr=lr,n=len(g),failed=sum(r.get('failed',False) for r in g))
        for field in ('test','test_loss','acc','loss','elapsed','steps','state','params'):
            data1=[r[field] for r in g if field in r]
            z[field]=float(np.mean(data1)) if data1 else None
            if field in ('test','elapsed','acc'):z[field+'_sd']=float(np.std(data1,ddof=1)) if len(data1)>1 else None
        result.append(z)
    return result
def estimates(a):
    x=np.array(a)*100
    n=len(x);assert n==8
    w=int(sum(x>1e-10));l=int(sum(x< -1e-10));m=w+l
    p=min(1.,2*sum(math.comb(m,i) for i in range(min(w,l)+1))/2**m)
    h=2.364624*np.std(x,ddof=1)/math.sqrt(n)
    return dict(mean=x.mean(),lo=x.mean()-h,hi=x.mean()+h,wins=w,losses=l,p=p)
def differences(stage,focus,comp,metric='test'):
    rows=read(stage)
    pairs=[]
    for (n,m),g in groups(rows,['name','net']).items():
        lookup={(r['seed'],'muon' if r['k']=='mu95' else r['k']):r[metric] for r in g}
        seeds=sorted(set(r['seed'] for r in g))
        pairs.append((n,m,[lookup[s,focus]-lookup[s,comp] for s in seeds]))
    if len(pairs)>1:pairs.append(('pooled','all',np.mean([p[2] for p in pairs],axis=0)))
    return [dict(stage=stage,name=n,net=m,focus=focus,comp=comp,**estimates(d)) for n,m,d in pairs]
def analyze():
    rows=[];summ=[];comparisons=[]
    con=sqlite3.connect('runs.sqlite')
    con.execute('DROP TABLE IF EXISTS trials')
    con.execute('CREATE TABLE trials(stage TEXT,name TEXT,net TEXT,k TEXT,lr REAL,seed INT,Ksteps INT,budget REAL,accuracy REAL,test REAL,test_loss REAL,elapsed REAL,record TEXT,PRIMARY KEY(stage,name,net,k,lr,seed))')
    for stage in stages:
        if not Path(stage+'.jsonl').exists():continue
        summ+=summary(stage)
        for r in read(stage):
            con.execute('INSERT INTO trials VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',tuple(r.get(f) for f in ('stage','name','net','k','lr','seed','K','limit','acc','test','test_loss','elapsed'))+(json.dumps(r),))
            rows.append({**{f:r.get(f) for f in ('stage','name','net','k','lr','seed','K','limit','steps','acc','loss','test','test_loss','elapsed','state','params','failed')},'curve':json.dumps(r.get('curve'))})
        if stage not in ['test','replicate','timed','follow','long']:continue
        kinds={r['k'] for r in read(stage)}
        for f in ('joint','input','adaptive_1'):
            if f not in kinds:continue
            for other in ['adamw','muon','input','joint']:
                if f!=other and (other in kinds or other=='muon'):
                    comparisons+=differences(stage,f,other)
    con.commit();con.close()
    for r in comparisons:r['holm_primary']=''
    pri=sorted([r for r in comparisons if r['stage']=='test' and r['name']=='pooled' and r['focus']=='joint' and r['comp'] in ('adamw','muon')],key=lambda r:r['p'])
    prev=0
    for i,r in enumerate(pri):
        prev=max(prev,min(1,r['p']*(len(pri)-i)));r['holm_primary']=prev
    csvout('summary',summ);csvout('contrasts',comparisons);csvout('trials',rows)
if __name__=='__main__':
    if len(sys.argv)>1:
        for stage in sys.argv[1:]:
            for a in summary(stage):
                print(a['name'],a['net'],a['k'],a['n'],*[f"{a[k]:.4f}" for k in ('test','test_loss','elapsed','steps') if a[k]!=None])
    else:analyze()
