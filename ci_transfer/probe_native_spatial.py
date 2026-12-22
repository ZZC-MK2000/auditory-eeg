"""Audit full native-electrode and native-CSP covariance on validation windows only."""
import argparse, os
from pathlib import Path
import hashlib
import json
from collections import defaultdict

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

from attention_data import CHANNELS, bandpass
from instrument_spatial import BROAD
from joint_four_train import DATA, LOCATION
from joint_known_listeners import time_split
from known_listener_rich_readout import classify_grid
from unified_music import locate
from evaluate import REPO

CACHE=DATA.parent/'native_covariance'


def covariance_features(cov):
    channels=cov.shape[-1]
    cov=cov/np.maximum(np.trace(cov,axis1=-2,axis2=-1)[...,None,None]/channels,1e-12)
    eig,basis=np.linalg.eigh(cov+.1*np.eye(channels))
    result=(basis*np.log(eig)[...,None,:])@basis.swapaxes(-2,-1)
    i,j=np.triu_indices(channels)
    return (result[...,i,j]*np.where(i==j,1,np.sqrt(2))).astype('float32')


def chunks(name,d):
    if name!='dtu':
        _,cache,manifest=locate(name)
        raw=np.load(cache/'eeg.npy',mmap_mode='r')
        rows=np.load(cache/'targets.npz')['rows']
        np.testing.assert_array_equal(np.asarray(manifest['subjects'])[rows[:,0]],d['person'])
        with np.load(DATA.parent/'native_pioneer'/f'{name}.npz') as a:
            filters=a['filters'].astype('float64')
        for start in range(0,len(raw),32):
            ids=np.arange(start,min(start+32,len(raw)))
            yield ids,np.array(raw[ids],dtype='float64'),200,filters
    else:
        for p in np.unique(d['person']):
            source=loadmat(Path(os.environ['DTU_PREPROC'])/f'{p}_data_preproc.mat',squeeze_me=True,struct_as_record=False)['data']
            channels=[str(c).upper() for c in source.dim.chan.eeg[0]]
            picks=[i for i,c in enumerate(channels) if not c.startswith('EXG')]
            assert len(picks)==64
            own=np.flatnonzero(d['person']==p)
            for offset in range(0,len(own),32):
                ids=own[offset:offset+32]
                raw=np.stack([source.eeg[int(d['trial'][i])][(2+int(d['slot'][i])*5)*64:(7+int(d['slot'][i])*5)*64,picks].T for i in ids])
                if offset==0:
                    common=resample_poly(raw[:,[channels.index(c) for c in CHANNELS]],25,16,axis=-1)
                    common-=common.mean(1,keepdims=True)
                    np.testing.assert_allclose(common,d['raw'][ids],rtol=3e-4,atol=3e-4)
                yield ids,raw.astype('float64'),64,None


def prepare(name,d):
    folder=CACHE/name
    manifest=folder/'manifest.json'
    row_hash=hashlib.sha256(np.c_[d['trial'],d['slot']].astype('<i8').tobytes()).hexdigest()
    if manifest.exists():
        meta=json.loads(manifest.read_text())
        if meta['row_hash']!=row_hash:
            raise ValueError(f'Native covariance window order changed for {name}')
        return {k:np.load(folder/f'{k}.npy',mmap_mode='r') for k in meta['shapes']}
    folder.mkdir(parents=True,exist_ok=True)
    outputs={}
    completed=np.zeros(len(d['label']),bool)
    for ids,raw,rate,filters in chunks(name,d):
        raw-=raw.mean(1,keepdims=True)
        values=defaultdict(list)
        for band in BROAD:
            # The final broad band is limited to the native Nyquist frequency.
            high=min(band[1],rate/2-.5)
            x=bandpass(raw,rate,(band[0],high))
            x-=x.mean(-1,keepdims=True)
            covariance=x@x.transpose(0,2,1)
            values['native_full'].append(covariance_features(covariance))
            if filters is not None:
                values['native_csp'].append(covariance_features(filters@covariance@filters.T))
        for key,bands in values.items():
            value=np.concatenate(bands,axis=1)
            if key not in outputs:
                outputs[key]=np.lib.format.open_memmap(folder/f'{key}.npy',mode='w+',dtype='float32',shape=(len(d['label']),value.shape[1]))
            outputs[key][ids]=value
        completed[ids]=True
    assert completed.all()
    for array in outputs.values():
        array.flush()
    metadata=dict(dataset=name,shapes={k:list(v.shape) for k,v in outputs.items()},
        row_hash=row_hash,
        bands=BROAD,normalization='Within each window: common average reference, covariance trace normalization and 0.1 identity shrinkage. No fitted test statistics.')
    manifest.write_text(json.dumps(metadata,indent=2))
    print('Prepared',name,metadata['shapes'],flush=True)
    return outputs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('datasets',nargs='+',choices=('nmedt','musin','dtu'))
    args=parser.parse_args()
    dest=LOCATION/'known_listeners/native_spatial_probe'
    dest.mkdir(parents=True,exist_ok=True)
    for name in args.datasets:
        with np.load(DATA/f'{name}.npz') as a:
            d={k:a[k] for k in ('person','trial','slot','label','raw')}
        variants=prepare(name,d)
        train,valid,_=time_split(name,d)
        results=defaultdict(list)
        for p in np.unique(d['person']):
            early=train[d['person'][train]==p]
            query=valid[d['person'][valid]==p]
            y=d['label']
            for draw in (-1,0,1,2):
                if draw==-1:
                    support=early
                else:
                    rng=np.random.default_rng(3127+draw)
                    labels=rng.permutation(np.unique(y[early]))
                    support=np.concatenate([rng.choice(early[y[early]==c],48//len(labels)+int(i<48%len(labels)),False) for i,c in enumerate(labels)])
                for kind,x in variants.items():
                    for bandwidth,alpha,scores in classify_grid(np.asarray(x[support],dtype='float64'),y[support],np.asarray(x[query],dtype='float64'),int(y.max())+1,(0.,2.),(.01,.1,1.)):
                        pred=scores.argmax(1)
                        value=np.mean([np.mean(pred[y[query]==c]==c) for c in np.unique(y[query])])
                        results[kind,'full_early' if draw==-1 else 'four_minute',alpha,bandwidth,p].append(float(value))
        rows=[dict(kind=k,budget=b,alpha=a,bandwidth=w,person=p,validation=float(np.mean(v))) for (k,b,a,w,p),v in results.items()]
        report={}
        for kind in variants:
            for budget in ('four_minute','full_early'):
                options=defaultdict(list)
                for r in rows:
                    if (r['kind'],r['budget'])==(kind,budget):
                        options[r['alpha'],r['bandwidth']].append(r['validation'])
                choice=max(options,key=lambda k:np.mean(options[k]))
                report[kind+'_'+budget]=dict(alpha=choice[0],bandwidth=choice[1],validation=float(np.mean(options[choice])))
        (dest/f'{name}.json').write_text(json.dumps(dict(note='Validation-only native electrode/CSP spatial diagnostic; no late-window test scores.',summary=report,rows=rows),indent=2))
        print(name,report,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
