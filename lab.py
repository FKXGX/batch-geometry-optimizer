"""Single-thread array benchmark. weights stored as input x output."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np, json, time, sys, gzip, functools, math, collections,random
rng=np.random.default_rng
clock=time.perf_counter
@functools.lru_cache(maxsize=1)
def load(name,net,testing=False):
    if name=='isolet':
        import io,zipfile,subprocess
        def readiso(s):
            raw=zipfile.ZipFile('data/isolet.zip').read('isolet'+s+'.data.Z')
            rows=subprocess.run(['gzip','-dc'],input=raw,capture_output=True,check=True).stdout
            a=np.loadtxt(io.BytesIO(rows),delimiter=',',dtype='f')
            return a[:,:-1],a[:,-1].astype(int)-1
        x,y=readiso('1+2+3+4')
        assert x.shape==(6238,617)
        m=x[:4600].mean(0);sd=x[:4600].std(0).clip(.01)
        x=(x-m)/sd
        if testing:
            xx,yy=readiso('5')
            assert xx.shape==(1559,617)
            xx=(xx-m)/sd
        return (x[:4600],y[:4600]),(x[4700:],y[4700:]),(xx,yy) if testing else None
    if name=='fashion':
        def read(f,h):
            with gzip.open('data/'+f+'.gz') as stream:return np.frombuffer(stream.read()[h:],'u1')
        x=read('train',16).reshape(-1,784); y=read('labels',8)
        assert not testing
    elif name=='mnist':
        z=np.load('data/mnist.npz')
        x=z['x_train'].reshape(-1,784);y=z['y_train']
        if testing:X=z['x_test'].reshape(-1,784);Y=z['y_test']
    else:
        def read(f):return np.load('data/kmnist-'+f+'.npz')['arr_0']
        x=read('train-imgs').reshape(-1,784);y=read('train-labels')
        if testing:X=read('test-imgs').reshape(-1,784);Y=read('test-labels')
    assert len(x)==len(y)==60000
    ix=rng(1993).permutation(len(x))
    n=16000 if name=='fashion' else 32000
    tr=x[ix[:n]]
    mu,sd=float(tr.mean()),float(tr.std())
    def prep(a):
        if net=='proxy':a=a.reshape(-1,14,2,14,2).mean((2,4),dtype='f').reshape(-1,196)
        if net=='conv':a=a.reshape(-1,7,4,7,4).transpose(0,1,3,2,4).copy().reshape(-1,49,16)
        return (a.astype('f')-mu)/sd
    iv=ix[n:n+1500]
    return (prep(tr),y[ix[:n]]),(prep(x[iv]),y[iv]),(prep(X),Y) if testing else None
dims={'speech':[617,160,96,26],'proxy':[196,128,64,10],'dense':[784,160,96,10],'conv':[16,16,128,64,10]}
def init(net,seed):
    a=dims[net];gen=rng(seed)
    return [(gen.normal(size=(49*i if net=='conv' and j==1 else i,o))*np.sqrt(2/(49*i if net=='conv' and j==1 else i))).astype('f') for j,(i,o) in enumerate(zip(a,a[1:]))]
def model(w,x,y=None):
    B=len(x);conv=x.ndim==3
    a=[x.reshape(-1,16) if conv else x]
    for i,p in enumerate(w[:-1]):
        h=np.maximum(0,a[-1]@p)
        a.append(h.reshape(B,-1) if i==0 and conv else h)
    z=a[-1]@w[-1]
    if y is None:return z
    prob=np.exp(z-z.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
    idx=np.arange(B),y
    loss=-np.log(prob[idx]+1e-30).mean();prob[idx]-=1
    d=[prob/B]
    for i in range(len(w)-1,0,-1):
        err=(d[-1]@w[i].T)*(a[i]>0)
        d.append(err.reshape(-1,16) if conv and i==1 else err)
    return float(loss),list(zip(a,d[::-1]))
def assess(w,data):
    x,y=data;z=np.vstack([model(w,x[i:i+500]) for i in range(0,len(x),500)])
    z-=z.max(1,keepdims=True)
    return float((z.argmax(1)==y).mean()),float((np.log(np.exp(z).sum(1))-z[np.arange(len(y)),y]).mean())
def norm(x):return float(np.sqrt(np.vdot(x,x)+1e-24))
def polar(v,it=5):
    x=v if len(v)<=v.shape[1] else v.T
    x=x/(norm(x)+1e-7)
    for _ in range(it):
        a=x@x.T
        x=3.4445*x+(-4.775*a+2.0315*(a@a))@x
    return (x if len(v)<=v.shape[1] else x.T)*math.sqrt(max(1,v.shape[1]/v.shape[0]))
@functools.lru_cache(None)
def eye(n):return np.eye(n,dtype='f')
def direction(x,d,kind):
    if kind.startswith(('adaptive','mix','overlap','damped','split','contrast','novelty','gain')):
        if len(x)>256:return x.T@d
        n=len(x);a=x@x.T; a*=n/(np.trace(a)+1e-20)
        b=d@d.T;b*=n/(np.trace(b)+1e-20)
        name,z=kind.split('_');z=float(z)
        if name=='adaptive':
            k=eye(n)+a+z*n/max(n,float(np.vdot(b,b)))*b
        if name=='mix':k=eye(n)+a+z*b
        if name=='damped':k=eye(n)+z*a
        if name=='gain':k=eye(n)+z*(a+b)
        if name=='contrast':
            # split off uniform sample direction and suppress its coupling
            m=a.mean(0);c=a-m[None,:]-m[:,None]+m.mean()
            k=eye(n)+c+z*m.mean()
        if name=='split':
            # attenuate the error Gram only in the activation-residual subspace
            v=eye(n)-a/(norm(a)+1e-6)
            k=eye(n)+a+z*(v@b@v)
        if name=='overlap':
            # trace(A B) below null n indicates weak alignment
            rho=max(0.,float(np.vdot(a,b))/n-1)
            k=eye(n)+a+z*(rho/(1+rho))*b
        if name=='novelty':
            # error feedback restricted to activation-novel examples
            r=1/np.sqrt(1+(a*a).sum(0))
            k=eye(n)+a+z*((b*r)*r[:,None])
        return x.T@np.linalg.solve(k,d)
    if kind=='common':
        # damp common input direction
        m=x.mean(0);g=x.T@d
        return g-.95*np.outer(m,m@g)/(np.vdot(m,m)+1e-12)
    if kind in ('joint','input','error','balanced','residual','blend','kernel','product','jointmu'):
        if len(x)>256:return x.T@d
        n=len(x);a=x@x.T; a*=n/(np.trace(a)+1e-20)
        b=d@d.T;b*=n/(np.trace(b)+1e-20)
        k={'input':a,'error':b,'product':a*b}.get(kind)
        if k is None:k=a+b
        if kind=='kernel':k+=a*b
        if kind=='balanced':
            q=1/np.sqrt(k.diagonal()+1e-4);k=(k*q)*q[:,None]
        u=np.linalg.solve(eye(n)+k,d)
        if kind=='residual':
            # restore components that carry unusually little shared energy
            u=u+np.minimum(1,((u*u).sum(1,keepdims=True)/((d*d).sum(1,keepdims=True)+1e-15)))*u
        if kind=='blend':u=.8*u+.2*d
        return x.T@u
    return x.T@d
def state(w,k):
    return [np.zeros_like(p) for p in w],{i:np.zeros_like(p) for i,p in enumerate(w) if k=='adamw' or (k in ('muon','jointmu','mu95') and i==len(w)-1)}
def update(w,factors,mem,k,t,lr):
    m,v=mem
    for i,((x,d),p,h) in enumerate(zip(factors,w,m)):
        rate=lr
        g=direction(x,d,k)
        if i in v:
            if k!='adamw':rate*=.1
            h*=.9;h+=.1*g
            v[i]*=.999;v[i]+=.001*g*g
            u=(h/(1-.9**t))/(np.sqrt(v[i]/(1-.999**t))+1e-8)
        elif k in ('muon','jointmu','mu95'):
            beta=.95 if k=='mu95' else .9
            h*=beta;h+=g
            u=polar(g+beta*h)
        else:
            h*=.9;h+=.1*g
            z=.7*h+.3*g
            u=z/np.sqrt((z*z).mean(0)+1e-16)
        p*=1-rate*.01;p-=rate*u
def trial(stage,name,net,k,lr,seed,K,limit=0):
    testing=stage in ('test','timed','replicate','long','audit','follow')
    (x,y),val,test=load(name,net,testing)
    w=init(net,seed);mem=state(w,k)
    batches=rng(7000+seed).integers(len(x),size=(K,64))
    elapsed=0.;curve=[]
    steps=0
    for t,b in enumerate(batches,1):
        st=clock()
        frac=elapsed/limit if limit else (t-1)/(K-1)
        rate=lr*(.55+.45*math.cos(math.pi*frac))
        loss,f=model(w,x[b],y[b])
        if not math.isfinite(loss) or loss>45:raise FloatingPointError
        update(w,f,mem,k,t,rate)
        elapsed+=clock()-st;steps=t
        if not limit and t%(K//4)==0:curve.append([t,*assess(w,val),elapsed])
        if limit and elapsed>=limit:break
    if limit:assert elapsed>=limit
    if limit:curve.append([t,*assess(w,val),elapsed])
    pars=sum(p.size for p in w)
    out=dict(steps=steps,elapsed=elapsed,curve=curve,acc=curve[-1][1],loss=curve[-1][2],params=pars,state=sum(p.nbytes for p in [*mem[0],*mem[1].values()]))
    if testing:out['test'],out['test_loss']=assess(w,test)
    return out
def execute(job):
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            out=trial(**job)
    except (FloatingPointError,np.linalg.LinAlgError):
        out=dict(failed=True,acc=0.,loss=50.)
    return {**job,**out}
def batch(stage,name,net,grid,seeds,K,limit=0,workers=1):
    jobs=[dict(stage=stage,name=name,net=net,k=k,lr=float(lr),seed=seed,K=K,limit=limit) for seed in seeds for k,rates in grid.items() for lr in rates]
    random.Random(331+seeds[0]).shuffle(jobs)
    if workers>1:
        import multiprocessing as mp
        pool=mp.get_context('fork').Pool(workers)
        it=pool.imap(execute,jobs)
    else:it=map(execute,jobs)
    with open(stage+'.jsonl','a') as h:
        for i,row in enumerate(it):
            print(json.dumps(row,allow_nan=False),file=h,flush=True)
    if workers>1:pool.close();pool.join()
def read(stage):
    return [json.loads(l) for l in open(stage+'.jsonl')]
def rank(stage,name=None,net=None):
    rows=collections.defaultdict(list)
    for r in read(stage):
        if (not name or name==r['name']) and (not net or net==r['net']):
            rows[r['k'],r['lr']].append([r['acc'],r['loss'],r.get('elapsed',0)])
    out=collections.defaultdict(list)
    for (k,lr),a in rows.items():
        score,loss,dt=np.mean(a,axis=0)
        out[k].append((float(score),-float(loss),lr,float(dt)))
    return sorted([(max(a),k) for k,a in out.items()],reverse=True)
def show(stage,name=None,net=None):
    for (acc,neg,lr,dt),k in rank(stage,name,net):print('%12s %.5f %.4f %.5g %.3f'%(k,acc,-neg,lr,dt))
if __name__=='__main__':
    grid={k:[.0015,.004,.01] for k in ['prior','input','joint','balanced','error','common','kernel','product','residual','blend','adamw']}
    for k in ['muon','jointmu']:grid[k]=[.015,.04,.10]
    batch('screen','fashion','proxy',grid,[11,12],120,workers=2)
    show('screen')
