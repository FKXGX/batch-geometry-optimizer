from layout import *
from transfer import tasks
import layout as t
def D(s):
    return {(r['name'],r['net'],r['k']):r for r in summary(s)}
def pooled(s,k,m='test'):
    return np.mean([r[m] for r in read(s) if r['k']==k])
def fmt_delta(r):
    return f"{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"
names={('mnist','dense'):'MNIST dense',('mnist','conv'):'MNIST CNN',('kmnist','dense'):'KMNIST dense',('kmnist','conv'):'KMNIST CNN'}
order=['adamw','muon','input','joint']
legend={'adamw':'AdamW','muon':'Muon','input':'Input only','joint':'Joint','adaptive_1':'Adaptive'}
def accuracy(stage,ks):
    d=D(stage)
    rows=[]
    for n,m in tasks:rows.append([names[n,m]]+[fmt(d[n,m,k]['test']*100) for k in ks])
    rows.append(['Mean']+[fmt(100*pooled(stage,k)) for k in ks])
    table(['Test accuracy %']+[legend[k] for k in ks],rows)
def chart_delta(stage,focus,comp,lo,hi,title):
    text(48,t.y,title,10,'b',ink)
    t.y-=24
    x=lambda v:167+235*(v-lo)/(hi-lo)
    line(x(0),t.y+9,x(0),t.y-95,slate,1)
    for r in differences(stage,focus,comp):
        k=r['name'],r['net']
        co=blue if r['name']=='pooled' else teal
        text(48,t.y-3,names.get(k,'Mean'),8.9,'b',ink)
        if r['lo']<lo or r['hi']>hi:print('chart outside',title,r)
        line(x(r['lo']),t.y,x(r['hi']),t.y,co,2)
        t.c.setFillColor(HexColor(co));t.c.circle(x(r['mean']),t.y,3,fill=1,stroke=0)
        text(562,t.y-3,fmt_delta(r),8.6,'b',co,'r');t.y-=21
    for v in [lo,0,hi]:text(x(v),t.y-3,str(v),8,'s',slate,'c')
    t.y-=25
def fixed():
    page('6    Accuracy after 160 updates','Eight paired seeds per cell. The first two columns are tuned comparators. Input only removes the error penalty. Values are percentages on official test images.')
    accuracy('test',order)
    chart_delta('test','joint','adamw',-1,8,'Figure 1    Joint minus AdamW in percentage points')
    chart_delta('test','joint','muon',-2,2,'Figure 2    Joint minus Muon in percentage points')
    note('Dots show paired means. Lines show nominal 95% t intervals. The vertical line denotes no change. Means are paired within seed across all four image cells.')
    p('Joint beat AdamW in all eight pooled pairs (Holm-adjusted p = .0156). It beat Muon in five of eight (adjusted p = .727). The point estimate against Muon was -0.08 percentage points. The data support a fixed-step improvement over this AdamW setup. They do not establish fixed-step superiority or equivalence to Muon.')
def loss():
    page('7    What the error term costs')
    data=D('test')
    rows=[[names[n,m]]+[f"{data[n,m,k]['test_loss']:.3f}" for k in order] for n,m in tasks]
    table(['Cross-entropy']+[legend[k] for k in order],rows+[['Mean']+[f"{pooled('test',k,'test_loss'):.3f}" for k in order]])
    p('The coupled rule’s mean cross-entropy was worse than either baseline even though it exceeded AdamW in accuracy. This pattern is consistent with overconfident errors. A calibration curve or proper decomposition would be needed to isolate the cause. The image data give no reason to favor the coupled version when probability quality is a priority.')
    chart_delta('test','joint','input',-2,2,'Figure 3    Effect of including the error penalty, percentage points')
    p('Removing the error term raised mean image accuracy by 0.15 points. The interval for the coupled advantage includes zero. On the convolutional KMNIST test, dropping the term improved both accuracy and loss. Evaluating only against AdamW would have obscured the strength of the simpler rule.')
    h('Training resources')
    rows=[]
    for k in order:
        rows.append([legend[k]]+sum([[fmt(data['mnist',m,k]['state']/1024),fmt(np.mean([data[n,m,k]['elapsed'] for n in ('mnist','kmnist')]))] for m in ['dense','conv']],[]))
    table(['Method','Dense KiB','Dense sec','CNN KiB','CNN sec'],rows)
    note('Persistent optimizer arrays and mean loop times over both datasets. Two training workers ran concurrently in fixed-step trials. Use the serial experiments for time comparisons. Input only still forms the unused B matrix in the benchmark. A lean implementation could omit it.')
def timing():
    page('8    Accuracy under equal CPU time','The same four cells were rerun serially on seeds 301–308, with rates fixed at their step-tuned values. The test compares complete training loops on this host.')
    accuracy('timed',['adamw','muon','joint'])
    h('Training steps completed')
    d=D('timed')
    table(['Cell','Budget (ms)','AdamW','Muon','Joint'],[[names[n,m],round(next(r['limit'] for r in read('timed') if r['name']==n and r['net']==m)*1000)]+[f"{d[n,m,k]['steps']:.1f}" for k in ['adamw','muon','joint']] for n,m in tasks])
    p('For each cell the allowance was the median of three serial 160-step joint trials on calibration seeds 91–93. Cosine progress followed elapsed training time. Each method could complete the final update. The clock included indexing, forward and backward passes and optimization, excluding setup, data loading and evaluation. Each run drew from the same seed-specific batch prefix until its budget ended.')
    h('Interpreting the difference')
    p('Joint averaged 87.31%, versus 86.07% for AdamW and 83.26% for Muon. Its mean paired advantages were +1.24 points [0.81, 1.68] and +4.05 [3.76, 4.34]. Joint won all eight pooled pairs against each baseline. The largest gain over AdamW came from the KMNIST CNN. Its dense KMNIST difference was only +0.02 points.')
    p('Muon completed substantially fewer updates. That observation is specific to these implementations and shapes. Matching time does not match data exposure. Conversely, in the fixed-step experiment Muon’s extra computation closed the accuracy gap. AdamW completed the most updates and achieved the best mean log loss here (.451, versus .544 for joint and .557 for Muon).')
    note('This is a secondary comparison. The elapsed-time figures exclude evaluation. Per-trial budgets, loss, test accuracy, completed steps and observed elapsed time are recorded in timed.jsonl.')
def retuned():
    page('9    A second time budget with local tuning','After the fixed-step study, a follow-up introduced a stricter time allowance, direct time-budget tuning, the input-only control and new paired seeds. It reuses the same image test sets.')
    accuracy('follow',order)
    d=D('follow')
    table(['Rate selected']+[legend[k] for k in order],[[names[n,m]]+[f"{d[n,m,k]['lr']:.4g}" for k in order] for n,m in tasks])
    p('Each cell received half its original calibration allowance. Validation used seeds 401–402 and testing used seeds 501–508. Muon kept momentum .90, which won the earlier tuning in every cell. Its rate grid also included .20. Other grids were unchanged. All trials in this round used serial time limits for training and selection.')
    h('Paired changes from each comparator')
    rows=[]
    for k in ['adamw','muon','input']:
        r=differences('follow','joint',k)[-1]
        rows.append([legend[k],fmt_delta(r),r['wins'],r['losses'],f"{r['p']:.4f}"])
    table(['Joint minus','Difference and 95% interval','Wins','Losses','Sign p'],rows,[110,189,62,70,85])
    note('Differences are in percentage points. Each pair averages the four image cells within the same seed. The exploratory p values are two-sided and unadjusted. No independent dataset has been added in this comparison.')
    p('Joint again led both baselines in all eight pooled pairs. The simpler input-only rule reached 84.85%, with mean cross-entropy .523 versus .628 for joint, .575 for AdamW and .704 for Muon. The joint rule did not beat the input-only control on average. The timing advantage over both standard baselines survived the change in horizon and rate selection, but attribution to the error penalty did not.')
def speech():
    page('10    Transfer to spoken letters')
    p('ISOLET [15] contains 617 speech features and 26 classes. Speaker groups 1 through 4 were used for development in their supplied order. The first 4,600 rows formed the training set and the last 1,538 the validation set, separated by a 100-row gap to avoid splitting speakers. The test set contains 1,559 records from group 5. Each feature was standardized using training statistics with a .01 standard deviation floor.')
    p('The dense network has widths 617, 160, 96 and 26, with 116,576 weights. The original grids and tuning horizon were retained with seeds 81–82. Alongside the two original variants, an adaptive version uses λ = b / max(b, tr(B²)). For trace b, this equals the participation ratio divided by batch size. A nearly rank-one error matrix then receives about 1/b weight. The intent is to soften excessive filtering when errors concentrate.')
    rows=[]
    for k in order+['adaptive_1']:
        row=[legend[k]]
        for stage in ['replicate','long']:
            r=D(stage)['isolet','speech',k]
            row.extend([fmt(100*r['test']),f"{r['test_loss']:.3f}"])
        rows.append(row)
    table(['Method','160 steps %','Loss','320 steps %','Loss'],rows)
    p('At 160 updates the joint rule reached 94.82%, a paired +0.78 points [0.38, 1.18] versus AdamW and +0.98 [0.45, 1.50] versus Muon. It won eight and seven of eight seed pairs respectively. The exact two-sided sign probabilities were .0078 and .0703. Adaptive achieved the lowest mean loss at this horizon. Rate .001 was the lower grid edge for all three filtered variants.')
    p('With 320 updates the advantage over Muon was +0.95 points [0.36, 1.55]. The advantage over AdamW shrank to +0.25 [-0.26, 0.76], and AdamW achieved lower loss. The longer run supports a short-horizon benefit in this domain but leaves the comparison with AdamW unresolved at 320 steps.')
    note('The longer round uses seeds 601–608 instead of 201–208. It doubles the schedule duration with the same rates. It is an exploratory stress test of the initial result. The test speakers are unchanged.')
def appendix():
    page('Reproducibility and scope')
    h('Implementation')
    p('Python 3.12.14 and NumPy 2.3.5 ran on an Intel Core i5-11300H under Linux. One BLAS thread per worker was used. All weights and stored optimizer arrays are float32. Validation and test scores are calculated after training with no gradient or parameter updates. No GPU or AMD hardware was available. The runtime evidence cannot be transferred directly to GPU kernels or even to another CPU library.')
    p('The supplied joint.py gives a minimal one-layer implementation. All backward errors must be computed with the unmodified weights. The filters change weight updates only. lab.py is the actual benchmark engine. For shared convolutional weights the patches are extracted before the clock starts. The larger image classifiers still process only a fraction of one nominal epoch in the primary trial.')
    h('Quality checks and provenance')
    p('Directional finite differences on each architecture had maximum error below 2 × 10⁻⁹. The compact implementation matched the harness on ten-step comparisons in three modes and two batch sizes. The raw alignment bounds, scale identity and first updates were also tested. The archived results include exact initial settings, dataset digests, raw records, code and statistical summaries.')
    p('A launcher filename initially shadowed a Python library module, causing redundant subprocesses and memory pressure. The launcher was removed from the workflow and the fixed-step test restarted. All 24 completed records from the interrupted run matched the clean run on every recorded non-timing outcome checked, including the checkpoint values. They are excluded from analysis. Serial timing took place after recovery.')
    h('Research integrity')
    p('The studies are small, short-horizon and exploratory. Fixed test sets were reused in follow-ups. Selection varied only a few hyperparameters. No test establishes general superiority, a wall-time guarantee or an independent replication. This manuscript and the code were prepared with automated assistance. Independent verification and venue-specific disclosure are required before submission.')
    note('The archive’s README identifies the run order, interpretation of raw fields, checks, citations and data acquisition steps. Sign tests use independent seeds as the unit of analysis. They do not model variation over new datasets or architectures.')
