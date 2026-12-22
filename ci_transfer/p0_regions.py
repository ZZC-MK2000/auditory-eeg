"""Sensor interventions before all PTS paths, and the all-global CSP control."""
import argparse
import gc
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy import signal
from threadpoolctl import threadpool_limits

from attention_data import CHANNELS, bandpass
from complete_spatial_model import CompleteSpatialDecoder
from evaluate import REPO, MusicCaptionEncoder, montage, _make_interpolation_matrix
from instrument_spatial import BROAD, FULL, MIRROR, cov_features
from joint_four_train import DATA, DEVICE, MUSIC, NAMES, tensor
from joint_known_listeners import time_split
from p0_evaluate import MODEL, OUT, TMP, read, sha, scores
from p0_global_csp import ROOT as GLOBAL
from p0_features import blocks
from unified_music import locate, acoustic_bank

WORK = GLOBAL.parent
CTRL = MODEL.parents[1]/'global_csp_control'
REGIONS = dict(frontal=list(range(7)),central=[8,9,10],temporal=[7,11],
               parietal=[12,13,14,15,16],occipital=[17,18])
DRAWS = 20
SEED = 20261215


def designs(groups):
    count = sum(map(len,groups.values()))
    all_ids = set(range(count))
    assert sorted(sum(groups.values(),[]))==list(range(count)) and set(groups)==set(REGIONS)
    yield 'full', sorted(all_ids)
    for key,ids in groups.items():
        yield 'only_'+key,sorted(ids)
        yield 'drop_'+key,sorted(all_ids-set(ids))
    # Share the same control masks for groups of identical size.
    for size in sorted(set(map(len,groups.values()))):
        rng = np.random.default_rng([SEED,count,size])
        exclude = {tuple(sorted(x)) for x in groups.values()}
        for j in range(DRAWS):
            while True:
                removed = tuple(sorted(rng.choice(count,size,replace=False).tolist()))
                if removed not in exclude:
                    break
            exclude.add(removed)
            yield f'random_{size}_{j:02}',sorted(all_ids.difference(removed))


def reconstruction(xyz, keep):
    # Common-mode offsets of the retained signals are removed by re-referencing.
    mat=np.zeros((len(xyz),len(xyz)))
    mat[:,keep]=_make_interpolation_matrix(xyz[keep],xyz)
    mat[keep,:]=np.eye(len(xyz))[keep]
    mat-=mat.mean(0)
    assert not mat[:,np.setdiff1d(np.arange(len(xyz)),keep)].any()
    return tensor(mat)


def build_model(path,swap_path=None):
    state=torch.load(path,map_location=DEVICE,weights_only=True)
    assert state['complete_spatial'] and state['native_pioneer']
    model=CompleteSpatialDecoder(state['model']['encoder.spatial_filters']).to(DEVICE)
    model.load_state_dict(state['model'])
    if swap_path is not None:
        control=torch.load(swap_path,map_location=DEVICE,weights_only=True)
        bank=control['model']['encoder.spatial_filters']
        torch.testing.assert_close(bank[:16],model.encoder.spatial_filters[:16])
        model.encoder.spatial_filters.copy_(bank)
    model.eval().requires_grad_(False)
    training=[]
    for n in NAMES:
        with np.load(DATA/f'{n}.npz') as z:
            x=z['raw'][time_split(n,z)[0]]
        training.append(torch.cat([model.encoder.band_features(tensor(x[i:i+128])) for i in range(0,len(x),128)]))
    mean=torch.stack([x.mean((0,1)) for x in training]).mean(0)
    std=torch.stack([((x-mean)**2).mean((0,1)) for x in training]).mean(0).clamp_min(1e-5).sqrt()
    return model,mean,std


def music_setup(n,d,dataset):
    run,cache,m=locate(n)
    raw=np.load(cache/'eeg.npy',mmap_mode='r')
    order=m.get('electrode_order',[f'E{i+1}' for i in range(raw.shape[1])])
    net=montage('GSN-HydroCel-128')
    xyz=np.array([net[k] for k in order])
    common=montage('standard_1005')
    proj=tensor(_make_interpolation_matrix(xyz,np.array([common[k] for k in CHANNELS])))
    ckpt=torch.load(run/'regional_csp_s0.pt',map_location=DEVICE,weights_only=True)
    enc=MusicCaptionEncoder(ckpt['state_dict']['spatial_filters'],**ckpt['model']).to(DEVICE)
    enc.load_state_dict(ckpt['state_dict'])
    enc.eval().requires_grad_(False)
    songs=np.array([c['song'] for c in m['clips']])
    catalog=np.stack([np.flatnonzero(songs==s) for s in np.unique(songs)])
    take=catalog.T[d['slot']]
    rows=np.load(cache/'targets.npz')['rows']
    np.testing.assert_array_equal(take[np.arange(len(rows)),d['label']],rows[:,1])
    np.testing.assert_array_equal(np.asarray(m['subjects'])[rows[:,0]],d['person'])
    lag=tensor(acoustic_bank(m,dataset))
    return raw,order,xyz,m['region_indices'],enc,proj,lag,torch.as_tensor(take,device=DEVICE)


class Inputs:
    def __init__(self,n,d,dataset):
        self.music=n in MUSIC
        if self.music:
            raw,self.order,self.xyz,self.groups,self.enc,self.proj,self.lag,self.take=music_setup(n,d,dataset)
            self.down=tensor(signal.resample_poly(np.eye(1000),1,2,axis=-1))
            freq=np.fft.rfftfreq(1000,.005)
            edges=np.geomspace(1,45,23)
            bank=np.stack([(freq>=a)&(freq<b) for a,b in zip(edges,edges[1:])],1)
            self.bank=tensor(bank/(1000*bank.sum(0)))
        else:
            raw=d['raw']
            self.order=list(CHANNELS)
            self.xyz=np.array([montage('standard_1005')[c] for c in CHANNELS])
            self.groups=REGIONS
        self.x=torch.empty(raw.shape,device=DEVICE)
        for i in range(0,len(raw),128):
            self.x[i:i+128].copy_(torch.from_numpy(np.array(raw[i:i+128])))
        self.audio=torch.nn.functional.normalize(tensor(d['audio']),dim=-1)
        self.route=tensor(d['route'])
        self.original_time=tensor(d['timing'])
        # Represent the linear operations as matrices on the 500 time samples.
        eye=np.eye(500)
        self.slow=tensor(bandpass(signal.resample_poly(eye,1,4,axis=-1),25,(1,4))[:,12:113].copy())
        self.filt=tensor(np.stack([bandpass(eye,100,b) for b in BROAD]))
        mirror=np.arange(19)
        for a,b in MIRROR:
            i,j=CHANNELS.index(a),CHANNELS.index(b)
            mirror[i],mirror[j]=j,i
        idx=np.empty((19,19),int)
        ij=np.triu_indices(19)
        idx[ij]=idx.T[ij]=np.arange(190)
        self.mirror=idx[mirror[ij[0]],mirror[ij[1]]]
        if not self.music:
            self.slow_std=self.slow_wave(self.x).std((1,2),correction=0).clamp_min(1e-6)

    def slow_wave(self,x):
        y=x@self.slow
        return y-y.mean(-1,keepdim=True)

    def covariance(self,x):
        filtered=x[:,None]@self.filt
        filtered-=filtered.mean(2,keepdim=True)
        filtered-=filtered.mean(-1,keepdim=True)
        cov=filtered@filtered.mT
        return cov

    def spatial(self,matrix,pool):
        # A channel projection commutes with the fixed temporal filters.
        if self.music:
            proj=self.proj if matrix is None else self.proj@matrix
            cov=torch.cat([self.covariance((proj@x)@self.down) for x in self.x.split(128)])
        else:
            if not hasattr(self,'cov'):
                self.cov=torch.cat([self.covariance(x) for x in self.x.split(128)])
            cov=self.cov.clone() if matrix is None else matrix@self.cov@matrix.T
        cov/=cov.diagonal(dim1=-1,dim2=-2).mean(-1).clamp_min(1.e-12)[...,None,None]
        full=np.concatenate(list(pool.map(lambda a:cov_features(a,FULL,'tangent'),
                                          np.array_split(cov.cpu().numpy(),24))))
        lat=(full-full[...,self.mirror])/2
        return tensor(lat.reshape(-1,950)),tensor(full.reshape(-1,950))

    def features(self,sl,matrix,model,mean,std,space,global_bands=None):
        a=self.x[sl]
        if matrix is not None:
            a=matrix@a
        if self.music:
            band=self.enc.standardize(self.enc.band_features(a)) if global_bands is None else global_bands[sl]
            power=torch.fft.rfft(a).abs().square()@self.bank
            native=[(power+1e-12).log().flatten(1)]
            x=(self.proj@a)@self.down
            x-=x.mean(1,keepdim=True)
            slow=self.slow_wave(x)
            slow/=slow.std((1,2),correction=0,keepdim=True).clamp_min(1e-6)
            timing=(slow[:,None]@self.lag[self.take[sl]]/101).flatten(2)
        else:
            x=a
            band=((model.encoder.band_features(x)-mean)/std).clamp(-8,8)
            native=[]
            timing=self.original_time[sl]
            if matrix is not None:
                # Lagged cross-products are linear in the EEG before the scalar RMS normalization.
                denom=self.slow_wave(x).std((1,2),correction=0).clamp_min(1e-6)
                timing=(matrix@timing.unflatten(-1,(19,36))).flatten(2)
                timing=timing*(self.slow_std[sl]/denom)[:,None,None]
        return [band,space[0][sl],timing,self.audio[sl],self.route[sl],*native,space[1][sl]]


def represent(model,n,inp):
    _,z=model(n,*inp)
    b,s,t,_,route=inp[:5]
    token=model.encoder.encode_tokens(b)
    if n in MUSIC:
        spectral=torch.cat([b.flatten(1),inp[5]],1)
        rawtime=t.flatten(1)
        full=inp[-1]
    else:
        spectral=b.flatten(1)
        s=s*route[:,None]
        full=inp[-1]*route[:,None]
        rawtime=torch.cat([t[:,1]-t[:,0],t[:,1]+t[:,0]],1)
    return torch.cat([spectral,token.flatten(1),s,rawtime,z,full],1)


def classify(n,d,X):
    tr,va,te=time_split(n,d)
    y=d['label']
    results=[]
    for person in np.unique(d['person']):
        own=d['person']==person
        support=np.r_[tr[own[tr]],va[own[va]]]
        q=te[own[te]]
        assert not np.intersect1d(support,q).size
        # Same dual system as p0_evaluate.operator, solve on the few RHS labels.
        x=X[support].double()
        mu=x.mean(0)
        var=x.var(0,correction=0)
        scale=(var+.1*var.mean()+1e-8).sqrt()
        x=(x-mu)/scale
        query=(X[q].double()-mu)/scale
        gram=x@x.T
        energy=gram.diagonal().mean().clamp_min(1e-8)
        gram.diagonal().add_(.1*energy)
        target=np.eye(int(y.max()+1))[y[support]]
        bias=target.mean(0)
        pred=(query@x.T).cpu().numpy()@np.linalg.solve(gram.cpu().numpy(),target-bias)+bias
        w,r=scores(pred,y[q],d['trial'][q])
        results.append(dict(person=str(person),window=w,recording=r))
    return results


def run(n,model,mean,std,args,pool):
    start=time.monotonic()
    with np.load(DATA/f'{n}.npz') as z:
        d={k:z[k] for k in z.files}
    inputs=Inputs(n,d,args.dataset)
    target=WORK/((args.global_csp+'_'+n) if args.global_csp else n)
    target.mkdir(exist_ok=True,parents=True)
    global_bands=None
    if args.global_csp and n in MUSIC:
        with np.load(GLOBAL/f'{n}.npz') as z:
            global_bands=tensor(z['bands'])
    designs_list=list(designs(inputs.groups))
    if args.global_csp:
        designs_list=designs_list[:1]
    for arm,keep in designs_list:
        file=target/(arm+'.json')
        if file.exists() and args.resume and arm!='full':
            obj=json.loads(file.read_text())
            assert obj['keep']==keep and obj['checkpoint']==args.digest
            continue
        matrix=None if arm=='full' else reconstruction(inputs.xyz,keep)
        space=inputs.spatial(matrix,pool)
        chunks=[]
        probes={'Pioneer':[],'P':[]} if args.global_csp else {}
        for i in range(0,len(inputs.x),128):
            batch=inputs.features(slice(i,i+128),matrix,model,mean,std,space,global_bands)
            chunks.append(represent(model,n,batch))
            if probes:
                for k,v in blocks(model,n,batch,list(probes)).items():
                    probes[k].append(v)
        X=torch.cat(chunks)
        del chunks
        assert torch.isfinite(X).all()
        results=classify(n,d,X)
        if not args.global_csp and arm=='full':
            archived=np.load(TMP/n/'PTS.npy',mmap_mode='r')
            diff=np.abs(archived-X.cpu().numpy())
            print(n,'feature MAE/max',diff.mean(),diff.max(),flush=True)
            assert diff.mean()<1e-4
            del diff,archived
        del X
        record=dict(dataset=n,arm=arm,keep=keep,channels=inputs.order,checkpoint=args.digest,rows=results)
        for k,v in probes.items():
            record[k]=classify(n,d,tensor(np.concatenate(v)))
        file.with_suffix('.part').write_text(json.dumps(record,allow_nan=False))
        file.with_suffix('.part').replace(file)
        print(n,arm,round(np.mean([a['window'] for a in results])*100,3),round(time.monotonic()-start,1),flush=True)
        if args.baseline:
            break


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,default=REPO/'raw/dataset')
    parser.add_argument('--names',nargs='+',choices=NAMES,default=['NH','CI','dtu','musin','nmedt'])
    parser.add_argument('--global-csp',choices=['global','swap'])
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--baseline',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    control=GLOBAL/'complete_spatial/model.pt'
    if not control.exists():
        control=CTRL/'model.pt'
    path=control if args.global_csp=='global' else MODEL
    args.digest=sha(path)
    if args.global_csp!='global':
        assert args.digest==json.loads((OUT/'run.json').read_text())['checkpoint_sha256']
    model,mean,std=build_model(path,control if args.global_csp=='swap' else None)
    for n in args.names:
        with ThreadPoolExecutor(6) as pool:
            run(n,model,mean,std,args,pool)
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
