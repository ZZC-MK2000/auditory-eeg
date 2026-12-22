"""One nested set of participant indices per repetition, shared across all arms."""
from common import *
import pandas as pd

def sample(n,i,d,ids):
    rng=np.random.default_rng([20261219,TASKS.index(n),i])
    q=np.flatnonzero(d['query'][ids])
    avail=np.flatnonzero(~d['query'][ids])
    y=d['label'][ids]
    r=d['route'][ids]
    strata=[avail[(r[avail]==v)&(y[avail]==u)] for v in np.unique(r) for u in np.unique(y)]
    assert GRIDS[n][-2]<=len(strata)*min(map(len,strata))
    draws=[]
    for rep in range(10):
        order=np.stack([rng.permutation(c)[:min(map(len,strata))] for c in strata],axis=1).ravel()
        for k in GRIDS[n][:-1]:
            ix=order[:k]
            assert len(ix)==k and len(set(ix))==k and not set(ix)&set(q)
            assert len(set(np.bincount(y[ix])))==1
            draws.append((k,rep,ix))
    draws.append((len(avail),0,avail))
    return draws,q

def scores(z,y,trial,q):
    # z: models x 3 interventions x query rows x classes
    correct=z.argmax(-1)==y[q]
    ba=np.stack([correct[:,:,y[q]==c].mean(-1) for c in np.unique(y)]).mean(0)
    rec=np.stack([z[:,:,trial[q]==t,:].mean(2).argmax(-1)==y[q[trial[q]==t][0]]
                  for t in np.unique(trial[q])]).mean(0)
    assert np.isfinite(z).all()
    return np.column_stack([ba,rec])

COLS='dataset person budget draw model window shift swap recording rec_shift rec_swap'.split()

def plain(n):
    import torch
    torch.set_num_threads(2)
    d=meta(n)
    people,ids=groups(n,d)
    rows=[];man=[]
    for key in ['C','Z','P','S','T','PTS']:
        ctrl=key in ('T','Z','PTS')
        x=torch.tensor(with_controls(n,key,d),dtype=torch.double,device='cuda')
        ext=extended(ids,d,ctrl)
        for i,(p,row) in enumerate(zip(people,ids)):
            draws,q=sample(n,i,d,row)
            y,trial=d['label'][row],d['trial'][row]
            t=torch.eye(y.max()+1,dtype=torch.double,device='cuda')[y]
            test=np.r_[q,len(row)+np.arange(len(q)*2)] if ctrl else q
            target=x[ext[i,test]]
            for k in GRIDS[n]:
                a=np.stack([u for budget,rep,u in draws if k==budget])
                train=x[row[a]]
                m=train.mean(1,keepdim=True)
                v=train.var(1,correction=0,keepdim=True)
                sd=(v+.1*v.mean(-1,keepdim=True)+1e-8).sqrt()
                h=(train-m)/sd
                gram=h@h.mT
                diag=gram.diagonal(dim1=-2,dim2=-1)
                diag.add_(.1*diag.mean(1,keepdim=True).clamp_min(1e-8))
                u=t[a]
                bias=u.mean(1,keepdim=True)
                z=(((target-m)/sd)@h.mT)@torch.linalg.solve(gram,u-bias)+bias
                result=z.cpu().numpy().reshape(len(a),-1,len(q),t.shape[1])
                if not ctrl: result=result.repeat(3,axis=1)
                for j,vv in enumerate(scores(result,y,trial,q)):
                    rows.append((n,p,k,j,key+'_ridge',*vv))
                    if key=='C':
                        man.append((n,p,k,j,' '.join(map(str,row[a[j]]))))
            del train,h,gram
        del x
        print(n,key,flush=True)
    df=pd.DataFrame(rows,columns=COLS)
    ref=pd.read_csv(ROOT/'paper/p0/listeners.csv',dtype={'person':str})
    for key in ['P','S','T','PTS']:
        orig=ref[(ref.dataset==n)&(ref.arm==key)].set_index('person').sort_index()
        new=df[(df.budget==GRIDS[n][-1])&(df.model==key+'_ridge')].set_index('person').sort_index()
        assert orig.index.equals(new.index)
        np.testing.assert_allclose(orig[['window','recording']],new[['window','recording']],atol=1e-10)
    df.to_csv(WORK/n/'ridge.csv',index=False)
    pd.DataFrame(man,columns=COLS[:4]+['indices']).to_csv(WORK/n/'support.csv',index=False)
    print(n,'matched P0',flush=True)
if __name__=='__main__':
    for task in sys.argv[1:] or TASKS:plain(task)
