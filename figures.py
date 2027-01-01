from results import *
def budget_fig():
    page('Accuracy differences by time allowance','Each dot compares joint to a baseline on a single image task. Horizontal bars show nominal paired 95% intervals. Each row uses eight matched runs. Rightward values favor joint.')
    for stage,head in [('timed','Figure 4    Original time allowance'),('follow','Figure 5    Half allowance, retuned')]:
        h(head)
        def X(v):return 196+22*v
        for a in range(-2,11,2):
            line(X(a),t.y+5,X(a),t.y-145,slate if a==0 else '#cad7de',1.1 if a==0 else .6)
            text(X(a),t.y-158,str(a),8.6,'s',slate,'c')
        for j,(n,m) in enumerate(tasks):
            text(48,t.y-38*j-11,names[n,m],9.1,'b')
            for i,(k,color) in enumerate([('adamw',teal),('muon',orange)]):
                v=differences(stage,'joint',k)[j]
                yy=t.y-38*j-15*i
                assert v['lo']>-2 and v['hi']<10
                line(X(v['lo']),yy,X(v['hi']),yy,color,1.8)
                t.c.setFillColor(HexColor(color));t.c.circle(X(v['mean']),yy,3.2,fill=1,stroke=0)
                text(561,yy-3,legend[k]+'    '+f"{v['mean']:+.2f}",8.7,'b',color,'r')
        t.y-=185
    p('The KMNIST CNN contributes the largest gain against AdamW in both experiments. On the first budget the dense KMNIST result is effectively tied with AdamW. The largest gains over Muon occur on KMNIST, where Muon trains on fewer samples before time expires.')
    note('Units are percentage points. The second experiment simultaneously changes rates, seeds and duration. The two budgets do not estimate the effect of time alone.')
