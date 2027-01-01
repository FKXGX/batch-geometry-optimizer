from transfer import *
def retime():
    rates={k:[.001,.0025,.005,.01] for k in ['input','joint','adamw']}
    rates['muon']=[.01,.025,.05,.1,.2]
    for n,m in tasks:
        limit=float(np.median([r['elapsed'] for r in read('calibration') if (r['name'],r['net'])==(n,m)]))*.5
        print(n,m,limit,flush=True)
        batch('followval',n,m,rates,[401,402],20000,limit)
        winners={k:[s[2]] for s,k in rank('followval',n,m)}
        print(winners,flush=True)
        batch('follow',n,m,winners,range(501,509),20000,limit)
if __name__=='__main__':retime()
