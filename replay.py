"""Reproduce selected frozen fixed-step results without appending to the archive."""
from lab import *
from pathlib import Path
def replay(all_runs=False):
    out=[]
    for stage in ['test','replicate','long'] if not all_runs else ['screen','refine','scale','tune','speechval','test','replicate','long']:
        for row in read(stage):
            if not all_runs and row['seed'] not in [101,201,601]:continue
            job={f:row[f] for f in ('stage','name','net','k','lr','seed','K','limit')}
            new=execute(job)
            assert new.get('failed')==row.get('failed'),job
            out.append(max(abs(row[k]-new[k]) for k in ('acc','loss','test','test_loss') if k in row))
    print(len(out),'rows, maximum absolute deviation',max(out),'above 1e-6',sum(v>1e-6 for v in out))
if __name__=='__main__':replay('--all' in sys.argv)
