from lab import *
tasks=[(n,m) for n in ('mnist','kmnist') for m in ('dense','conv')]
def tune():
    grid={k:[.001,.0025,.005,.01] for k in ['adamw','input','joint']}
    grid.update({k:[.01,.025,.05,.10] for k in ['muon','mu95']})
    for name,net in tasks:
        batch('tune',name,net,grid,[51,52],128,workers=2)
        print(name,net,flush=True)
        show('tune',name,net)
def select(name,net):
    chosen={}
    for (acc,neg,lr,dt),k in rank('tune',name,net):
        if k in ['muon','mu95'] and set(chosen)&{'muon','mu95'}:continue
        chosen[k]=[lr]
    return chosen
def test():
    out={n+'-'+m:select(n,m) for n,m in tasks}
    json.dump(out,open('frozen.json','w'),indent=2)
    for n,m in tasks:batch('test',n,m,out[n+'-'+m],range(101,109),160,workers=2)
if __name__=='__main__':
    if 'tune' in sys.argv:tune()
    if 'test' in sys.argv:test()
