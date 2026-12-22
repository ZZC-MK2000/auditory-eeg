"""Linear RCMA kernel via Cholesky or the equivalent smaller dual system."""
from common import *
import torch,time,json
from rcma import fit_metric,transform
DEV='cuda'
torch.set_num_threads(2)

def gram(z,x,n):
    # A common scale cancels under trace-relative ridge regularization.
    if z.shape[-1]<=z.shape[0]*z.shape[1]:
        l=fit_metric(z)
        a=transform(x.flatten(0,1),l).reshape(x.shape)
        return a@a[:,:n].mT
    z=(z-z.mean(1,keepdim=True)).flatten(0,1)
    h=z@z.T
    alpha=h.trace()/z.size(1)
    h.diagonal().add_(alpha)
    l=torch.linalg.cholesky(h)
    v=torch.linalg.solve_triangular(l,z@x.flatten(0,1).T,upper=False).T.reshape(*x.shape[:2],-1)
    return (x@x[:,:n].mT-v@v[:,:n].mT)*(len(z)/alpha)

def compute(name):
    # The two duet groups share their donor pool as in the earlier comparison.
    names=['NH','CI'] if name=='NH' else [name]
    ds={n:meta(n) for n in names}
    ids={n:groups(n,d)[1] for n,d in ds.items()}
    source=[]
    for n,d in ds.items():
        for i,row in enumerate(ids[n]):
            a=row[~d['query'][row]]
            tr=np.stack([a[d['trial'][a]==t] for t in np.unique(d['trial'][a])])
            source.append((n,i,i%4,tr))
    info={}
    for key in ['P','C']:
        t=time.time()
        x={n:torch.tensor(with_controls(n,key,ds[n]),device=DEV,dtype=torch.double) for n in names}
        pool=torch.stack([x[n][tr] for n,i,fold,tr in source])
        info[key]=pool.shape[-1]
        for fold in range(4):
            fit=[j for j,u in enumerate(source) if u[2]!=fold]
            target=[u for u in source if u[2]==fold]
            assert set(fit).isdisjoint(j for j,u in enumerate(source) if u[2]==fold)
            inp=torch.stack([x[n][extended(ids[n][i:i+1],ds[n],key in ['T','PTS','Z'])[0]] for n,i,_,_ in target])
            result=gram(pool[fit].flatten(0,1),inp,ids[name].shape[1])
            assert torch.isfinite(result).all()
            for a,(n,i,_,_) in zip(result.cpu().numpy(),target):
                np.save(WORK/n/f'{key}_{i}_gram.npy',a)
            del inp,result
        del x,pool
        print(name,key,info[key],round(time.time()-t,1),flush=True)
    for n in names:
        (WORK/n/'dims.json').write_text(json.dumps(info))

if __name__=='__main__':
    for name in sys.argv[1:] or ['musin','NH','dtu','nmedt']:
        compute(name)
