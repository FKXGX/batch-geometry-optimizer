from lab import *
g={k:[.001,.0025,.005,.01] for k in ['input','joint','adaptive_1','adamw']}
g.update({k:[.01,.025,.05,.10] for k in ['muon','mu95']})
if __name__=='__main__':
    batch('speechval','isolet','speech',g,[81,82],128,workers=2)
    show('speechval')
    grid={}
    for (acc,neg,lr,dt),k in rank('speechval'):
        if k in ['muon','mu95'] and set(grid)&{'muon','mu95'}:continue
        grid[k]=[lr]
    json.dump(grid,open('speech_rates.json','w'),indent=2)
    batch('replicate','isolet','speech',grid,range(201,209),160,workers=2)
