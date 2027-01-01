from lab import *
def check():
    def key(r):return tuple(r[f] for f in ('name','net','seed','k','lr'))
    fresh={key(r):r for r in read('test')}
    errors=[]; interrupted=read('interrupted')
    for row in interrupted:
        new=fresh[key(row)]
        errors.extend(abs(row[k]-new[k]) for k in ('acc','loss','test','test_loss'))
        for p,q in zip(row['curve'],new['curve']):
            errors.extend(abs(a-b) for a,b in zip(p[:3],q[:3]))
    print(len(interrupted),'paired interrupted runs. Max absolute deviation',max(errors))
    assert max(errors)<1e-6
if __name__=='__main__':check()
