from analyze import *
def verify_results():
    counts=dict(screen=78,refine=78,scale=64,tune=160,test=128,speechval=48,replicate=40,calibration=12,timed=96,followval=136,follow=128,long=40)
    for stage,n in counts.items():
        rows=read(stage)
        assert len(rows)==n
        for r in rows:
            if stage in ['test','replicate','timed','follow','long']:
                assert 0<r['test']<1 and np.isfinite(r['test_loss'])
            if r.get('limit',0) and not r.get('failed'):assert r['elapsed']>=r['limit']
            if r.get('failed'):assert stage=='screen' and r['k']=='residual'
        if stage in ['test','replicate','timed','follow','long']:
            for cell,z in groups(rows,['name','net','k']).items():assert len({r['seed'] for r in z})==8
    print('All stages passed, including',sum(counts.values()),'trials')
    analyze()
    db=sqlite3.connect('runs.sqlite')
    assert db.execute('select count(*) from trials').fetchone()[0]==sum(counts.values())
    print(db.execute('pragma integrity_check').fetchone())
if __name__=='__main__':verify_results()
