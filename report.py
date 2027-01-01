from details import *
from results import *
from figures import budget_fig
from references import bibliography
def opening():
    title='Filtering minibatch updates by activation and error similarity'
    start('op',title)
    page(title,'Optimizer investigation III    /    Two image benchmarks and a held-out speaker test')
    h('Abstract')
    p('A layer-wise optimizer solves one small linear system on each minibatch before applying normalized momentum. The system penalizes directions shared by similar activations and similar error signals. In two larger image classifiers on MNIST and Kuzushiji-MNIST, mean accuracy after 160 updates improved by 2.60 percentage points over AdamW and differed by -0.08 points from Muon. In a separate equal-time study, it exceeded both baselines by 1.24 and 4.05 points, respectively. A second time budget tested the sensitivity of that result to retuning. The advantage concerns short-run CPU accuracy. The proposed error penalty was unnecessary for much of the gain, and it increased image cross-entropy.')
    h('Three views of the same four image tasks')
    rows=[]
    for s,l in [('test','160 steps'),('timed','Equal time'),('follow','Half time, retuned')]:
        rows.append([l]+[fmt(100*pooled(s,k)) for k in ['adamw','muon','joint']]+[fmt_delta(differences(s,'joint','muon')[-1])])
    table(['Protocol','AdamW','Muon','Joint','Joint minus Muon'],rows,[129,67,65,66,189])
    note('Percent accuracy, equal weighting of both datasets and both architectures, eight paired seeds per protocol. The final column gives percentage points with a nominal 95% paired interval. Each protocol uses fresh seeds.')
    h('Practical finding')
    p('On this CPU the coupled filter provided more accuracy per short training allowance than the tested AdamW and Muon implementations. For fixed-step image training, the simpler activation-only filter was at least as compelling. The joint method used half the persistent optimizer storage of AdamW. Muon used nearly the same persistent storage as the joint method.')
    note('Research status    Exploratory, single-host follow-up. Algorithmic priority and independent replication are unestablished. The source archive includes the original experiment records and a separate minimal implementation.')
if __name__=='__main__':
    opening()
    methodology()
    design()
    fixed()
    loss()
    timing()
    retuned()
    budget_fig()
    speech()
    appendix()
    bibliography()
    finish()
