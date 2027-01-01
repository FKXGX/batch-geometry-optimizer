from lab import *
def verify():
    for net in dims:
        w=[p.astype('d') for p in init(net,1234)]
        gen=rng(613)
        x=gen.normal(size=(5,49,16) if net=='conv' else (5,dims[net][0]))
        y=gen.integers(10,size=5)
        loss,f=model(w,x,y)
        worst=0
        for p,(a,d) in zip(w,f):
            z=gen.normal(size=p.shape);z/=norm(z)
            p+=1e-6*z
            hi=model(w,x,y)[0]
            p-=2e-6*z
            lo=model(w,x,y)[0]
            p+=1e-6*z
            err=abs((hi-lo)/2e-6-np.vdot(z,a.T@d))
            worst=max(worst,err)
        print(net,'max derivative error',worst)
        assert worst<1e-5
    gen=rng(1234);worst=0.
    for i in range(200):
        n=gen.integers(3,30)
        x=gen.normal(size=(n,gen.integers(2,35)))*gen.lognormal(size=(n,1))
        d=gen.normal(size=(n,gen.integers(2,35)))*gen.lognormal(size=(n,1))
        a=x@x.T*n/np.vdot(x,x); b=d@d.T*n/np.vdot(d,d)
        g=x.T@d;u=direction(x,d,'joint')
        dot=np.vdot(g,u);s=np.vdot(g,g)
        assert s/((1+np.linalg.norm(a,2))*(1+np.linalg.norm(b,2)))-1e-7<=dot<=s+1e-6
        expected=np.linalg.solve(np.eye(x.shape[1])+x.T@x*n/np.vdot(x,x),g)
        assert np.allclose(expected,direction(x,d,'input'))
        err=norm(u-direction(x*7,d/2,'joint')/3.5)
        worst=max(worst,err)
    print('200 raw direction bounds and primal identities passed. Max scale deviation',worst)
    assert worst<1e-8
    for k in ('adamw','muon','mu95','input','joint','adaptive_1'):
        w=init('dense',88)
        mem=state(w,k)
        x=gen.normal(size=(64,784)).astype('f')
        y=gen.integers(10,size=64)
        _,f=model(w,x,y)
        old=w[0].copy()
        g=direction(*f[0],k)
        if k=='adamw':u=g/(abs(g)+1e-8)
        elif k in ('muon','mu95'):u=polar((1.95 if k=='mu95' else 1.9)*g)
        else:
            q=.37*g;u=q/np.sqrt((q*q).mean(0)+1e-16)
        update(w,f,mem,k,1,.005)
        assert np.allclose(w[0],old*.99995-.005*u,atol=2e-6)
    print('Six first update checks passed')
if __name__=='__main__':verify()

def standalone():
    from joint import joint_step
    gen=rng(600)
    for k,g in [('input',0.),('joint',1.),('adaptive_1','adaptive')]:
        for b in (64,300):
            w=gen.normal(size=(64,32)).astype('f')
            v=gen.normal(size=w.shape).astype('f')
            w2=w.copy();v2=v.copy()
            for t in range(1,11):
                x=gen.normal(size=(b,64)).astype('f')
                d=gen.normal(size=(b,32)).astype('f')
                joint_step(w,v,x,d,.001,error_weight=g)
                update([w2],[(x,d)],([v2],{}),k,t,.001)
            assert np.allclose(w,w2,atol=2e-6) and np.allclose(v,v2,atol=2e-5)
    print('Standalone update versus benchmark passed for 3 modes, 2 batch sizes and 10 steps each')
if __name__=='__main__':standalone()
