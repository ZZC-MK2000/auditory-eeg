"""Validation-only check for information discarded by lateral-only covariance.

This is a feature diagnostic, not an evaluated jointly trained network. The late
test windows are never classified here. Native/common electrodes are unchanged.
"""
import json
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from attention_data import bandpass
from instrument_spatial import BROAD, FULL, cov_features
from joint_four_train import DATA, LOCATION
from joint_known_listeners import time_split
from probe_joint_calibration import classify


def prepare(name,d):
    path=DATA.parent/'full_spatial'/f'{name}.npz'
    if path.exists():
        with np.load(path) as a:
            np.testing.assert_array_equal(a['person'],d['person'])
            np.testing.assert_array_equal(a['slot'],d['slot'])
            return a['full']
    values=[]
    for start in range(0,len(d['label']),64):
        raw=d['raw'][start:start+64]
        bands=[]
        for band in BROAD:
            x=bandpass(raw,100,band)
            x-=x.mean(1,keepdims=True)
            x-=x.mean(-1,keepdims=True)
            cov=x@x.transpose(0,2,1)
            cov/=np.maximum(np.trace(cov,axis1=-2,axis2=-1)[:,None,None]/19,1e-12)
            bands.append(cov_features(cov,FULL,'tangent'))
        values.append(np.concatenate(bands,axis=1).astype('float32'))
    result=np.concatenate(values)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,full=result,person=d['person'],slot=d['slot'])
    return result


def main():
    dest=LOCATION/'known_listeners'/'full_spatial_probe'
    dest.mkdir(parents=True,exist_ok=True)
    for name in ('dtu','NH','CI'):
        with np.load(DATA/f'{name}.npz') as a:
            d={k:a[k] for k in ('person','slot','label','raw','space')}
        train,valid,_=time_split(name,d)
        full=prepare(name,d).astype('float64')
        variants={'full_covariance':full,'lateral_covariance':d['space'].astype('float64')}
        results=defaultdict(list)
        for p in np.unique(d['person']):
            early=train[d['person'][train]==p]
            query=valid[d['person'][valid]==p]
            for draw in (-1,0,1,2):
                if draw==-1:
                    support=early
                else:
                    rng=np.random.default_rng(3127+draw)
                    support=np.concatenate([rng.choice(early[d['label'][early]==c],24,False) for c in (0,1)])
                for kind,x in variants.items():
                    for alpha in (.01,.1,1.):
                        for bandwidth in (0.,2.):
                            scores=classify(x[support],d['label'][support],x[query],2,True,bandwidth,alpha)
                            pred=scores.argmax(1)
                            value=np.mean([np.mean(pred[d['label'][query]==c]==c) for c in (0,1)])
                            results[kind,'full_early' if draw==-1 else 'four_minute',alpha,bandwidth,p].append(float(value))
        rows=[dict(kind=k,budget=b,alpha=a,bandwidth=w,person=p,validation=float(np.mean(v)))
              for (k,b,a,w,p),v in results.items()]
        report={}
        for kind in variants:
            for budget in ('full_early','four_minute'):
                options=defaultdict(list)
                for r in rows:
                    if r['kind']==kind and r['budget']==budget:
                        options[r['alpha'],r['bandwidth']].append(r['validation'])
                choice=max(options,key=lambda k:np.mean(options[k]))
                report[kind+'_'+budget]=dict(alpha=choice[0],bandwidth=choice[1],validation=float(np.mean(options[choice])))
        (dest/f'{name}.json').write_text(json.dumps(dict(note='Validation-only feature diagnostic; no test scores.',summary=report,rows=rows),indent=2))
        print(name,report,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
