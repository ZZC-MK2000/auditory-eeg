"""Choose personal classifier regularization on source-validation listeners only."""
import argparse
import json
from collections import defaultdict

import numpy as np
import torch
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from joint_adaptation import (
    OUTPUT, ResidualAdaptationDecoder, embed, episodes, prepare_residual,
)
from joint_four_train import DATA, DEVICE, NAMES, features, split


def classify(support,labels,query,classes,standardize,bandwidth,alpha):
    mean=support.mean(0)
    support=support-mean
    query=query-mean
    if standardize:
        variance=support.var(0)
        scale=np.sqrt(variance+.1*variance.mean()+1e-8)
        support=support/scale
        query=query/scale
    size=max(float(np.mean(np.sum(support**2,axis=1))),1e-8)
    support=support/np.sqrt(size)
    query=query/np.sqrt(size)
    if bandwidth:
        gram=np.exp(-cdist(support,support,'sqeuclidean')/bandwidth)
        cross=np.exp(-cdist(query,support,'sqeuclidean')/bandwidth)
    else:
        gram=support @ support.T
        cross=query @ support.T
    target=np.eye(classes)[labels]
    bias=target.mean(0)
    gram.flat[::len(gram)+1]+=alpha
    return cross @ solve(gram,target-bias,assume_a='pos')+bias


def run(fold,data):
    folder=OUTPUT/'residual'
    state=torch.load(folder/f'development_fold_{fold}.pt',map_location=DEVICE,weights_only=True)
    splits={n:split(d,fold) for n,d in data.items()}
    model=ResidualAdaptationDecoder(state['model']['encoder.spatial_filters']).to(DEVICE)
    feat=features(model,data,splits)
    prepare_residual(data,feat,splits,model)
    model.load_state_dict(state['model'])
    model.eval().requires_grad_(False)
    people={n:np.unique(data[n]['person'][splits[n][1]]) for n in NAMES}
    results=defaultdict(list)
    for name,person,draw,support,query in episodes(data,people,923,draws=8):
        with torch.no_grad():
            x=embed(model,name,feat,np.r_[support,query]).cpu().numpy().astype('float64')
        truth=data[name]['label']
        for scale in (False,True):
            for bandwidth in (0.,.5,2.):
                for alpha in (.01,.1,1.):
                    score=classify(x[:len(support)],truth[support],x[len(support):],
                                   int(truth.max())+1,scale,bandwidth,alpha)
                    pred=score.argmax(1)
                    accuracy=np.mean([np.mean(pred[truth[query]==c]==c) for c in np.unique(truth[query])])
                    results[name,scale,bandwidth,alpha,person].append(float(accuracy))
    rows=[dict(dataset=n,standardize=s,bandwidth=b,alpha=a,person=p,accuracy=float(np.mean(v)))
          for (n,s,b,a,p),v in results.items()]
    chosen={}
    for name in NAMES:
        group=defaultdict(list)
        for row in rows:
            if row['dataset']==name:
                group[row['standardize'],row['bandwidth'],row['alpha']].append(row['accuracy'])
        best=max(group,key=lambda k:np.mean(group[k]))
        chosen[name]=dict(standardize=best[0],bandwidth=best[1],alpha=best[2],
                          validation_accuracy=float(np.mean(group[best])))
    (folder/f'classifier_probe_fold_{fold}.json').write_text(json.dumps(
        dict(fold=fold,epoch=state['epoch'],selection=chosen,rows=rows),indent=2))
    print('fold',fold,chosen,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folds',type=int,nargs='+',default=[0,1,2,3])
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    data={}
    for name in NAMES:
        with np.load(DATA/f'{name}.npz') as archive:
            data[name]={k:archive[k] for k in archive.files}
    with threadpool_limits(limits=2):
        for fold in args.folds:
            run(fold,data)
