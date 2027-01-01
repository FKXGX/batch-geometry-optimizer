from transfer import *
if __name__=='__main__':
    frozen=json.load(open('frozen.json'))
    for n,m in tasks:
        grid=frozen[n+'-'+m].copy()
        del grid['input']
        t=grid['joint'][0]
        pilot=[execute(dict(stage='calibration',name=n,net=m,k='joint',lr=t,seed=s,K=160,limit=0)) for s in (91,92,93)]
        with open('calibration.jsonl','a') as h:
            for a in pilot:print(json.dumps(a),file=h)
        budget=float(np.median([a['elapsed'] for a in pilot]))
        print(n,m,budget,flush=True)
        batch('timed',n,m,grid,range(301,309),20000,budget)
