"""Train shared branches through a differentiable personal ridge classifier.

Development uses the archived source-training and source-validation listeners.
Outer test listeners are excluded from this optimization run.
"""
import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from joint_four_train import (
    DATA, DEVICE, LOCATION, MUSIC, NAMES, SEED, JointDecoder, features,
    pooled_csp, split,
)
from unified_music import locate
from eval_nmedt_trial_baselines import log_bandpower

OUTPUT = LOCATION / 'adaptation_v2'


def caption_contrastive_loss(prediction,target,songs):
    same=songs[:,None]==songs[None,:]
    identical=(target[:,None,:]==target[None,:,:]).all(-1)&same
    identical.fill_diagonal_(True)
    logits=prediction @ target.T/.07
    loss=(logits.masked_fill(~same,-torch.inf).logsumexp(1)-
          logits.masked_fill(~identical,-torch.inf).logsumexp(1)).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError('Caption contrastive loss is nonfinite')
    return loss


class AdaptationDecoder(JointDecoder):
    def __init__(self, filters):
        super().__init__(filters)
        self.spectral_readout = nn.Sequential(nn.LayerNorm(800), nn.Linear(800,128),nn.GELU())
        self.register_buffer('timing_scale',torch.ones(684))
        self.register_buffer('space_mean',torch.zeros(950))
        self.register_buffer('space_scale',torch.ones(950))
        self.block_weight = nn.Parameter(torch.zeros(4))

    def representation(self,name,band,space,time,audio,route):
        task='song' if name in MUSIC else ('attention' if 'attention' in self.encoder.moe.gates else 'caption')
        tokens=self.encoder.encode_tokens(band)
        routed,_=self.encoder.moe.route(tokens,task)
        spectral=self.spectral_readout(self.encoder.standardize(band).flatten(1))
        spatial=self.space((space-self.space_mean)/self.space_scale)
        temporal=self.temporal[:2]((time/self.timing_scale).clamp(-8,8))
        if name in MUSIC:
            timing=temporal.flatten(1)
            hidden=routed.flatten(1)
        else:
            # Convert lateral EEG features to a common instrument orientation.
            spectral=spectral*route[:,None]
            spatial=spatial*route[:,None]
            hidden=routed.mean(1)*route[:,None]
            timing=temporal[:,1]-temporal[:,0]
        blocks=(spectral,hidden,spatial,timing)
        weights=self.block_weight.softmax(0)
        return torch.cat([F.layer_norm(x,(x.shape[-1],))*weights[i].sqrt()/np.sqrt(x.shape[-1])
                          for i,x in enumerate(blocks)],dim=-1)


class ResidualAdaptationDecoder(AdaptationDecoder):
    """Preserve spectral and candidate timing information alongside learned features."""
    def __init__(self,filters):
        super().__init__(filters)
        self.description=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,512))
        for name,width in (('nmedt',1804),('musin',2816)):
            self.register_buffer(f'{name}_native_mean',torch.zeros(width))
            self.register_buffer(f'{name}_native_scale',torch.ones(width))
        self.residual_weights=nn.Parameter(torch.zeros(4))

    def representation(self,name,band,space,time,audio,route,native=None):
        trained=super().representation(name,band,space,time,audio,route)
        lateral=(space/self.space_scale).clamp(-8,8)
        timing=(time/self.timing_scale).clamp(-8,8)
        if name in MUSIC:
            spectral=((native-getattr(self,f'{name}_native_mean'))/
                      getattr(self,f'{name}_native_scale')).clamp(-8,8)
            timing=timing.flatten(1)
        else:
            # Retain both common acoustic drive and the difference between the candidates.
            spectral=self.encoder.standardize(band).flatten(1)
            lateral=lateral*route[:,None]
            timing=torch.cat((timing[:,1]-timing[:,0],timing[:,1]+timing[:,0]),dim=-1)
        blocks=(trained,spectral,lateral,timing)
        weights=self.residual_weights.softmax(0)
        return torch.cat([x*weights[i].sqrt()/(1 if i==0 else np.sqrt(x.shape[-1]))
                          for i,x in enumerate(blocks)],dim=-1)

    def describe(self,band):
        tokens=self.encoder.encode_tokens(band)
        routed,_=self.encoder.moe.route(tokens,'song')
        return F.normalize(self.description(routed.mean(1)),dim=-1)


def prepare_residual(data,feat,splits,model):
    texts={}
    for name in MUSIC:
        if name not in data:
            continue
        _,cache,manifest=locate(name)
        raw=np.load(cache/'eeg.npy',mmap_mode='r')
        native=np.concatenate([log_bandpower(raw[i:i+96]) for i in range(0,len(raw),96)])
        feat[name].append(torch.as_tensor(native,device=DEVICE))
        with torch.no_grad():
            source=feat[name][-1][splits[name][0]]
            getattr(model,f'{name}_native_mean').copy_(source.mean(0))
            getattr(model,f'{name}_native_scale').copy_(source.std(0).clamp_min(.01))
        target=np.load(cache/'targets.npz')
        people,clips=target['rows'].T
        np.testing.assert_array_equal(np.asarray(manifest['subjects'])[people],data[name]['person'])
        texts[name]=F.normalize(torch.as_tensor(target['text'][clips],device=DEVICE),dim=-1)
    return texts


def description_validation(model,feat,data,people,targets):
    name='nmedt'
    d=data[name]
    ids=np.flatnonzero(np.isin(d['person'],people[name]))
    rows=[]
    with torch.no_grad():
        predictions=torch.cat([model.describe(feat[name][0][batch]) for batch in np.array_split(ids,16)])
        text=targets[name][ids]
        for p in people[name]:
            for song in np.unique(d['label']):
                positions=np.flatnonzero((d['person'][ids]==p)&(d['label'][ids]==song))
                # Each ordered pair has its reversed counterpart, with ties receiving half credit.
                a,b=np.meshgrid(positions,positions,indexing='ij')
                a,b=a.ravel(),b.ravel()
                distinct=(text[a]-text[b]).norm(dim=-1)>1e-5
                a,b=a[distinct.cpu().numpy()],b[distinct.cpu().numpy()]
                if not len(a):
                    continue
                margins=(predictions[a]*(text[a]-text[b])).sum(-1)
                score=((margins>0).float()+.5*(margins==0)).mean().item()
                rows.append(dict(person=p,song=int(song),accuracy=score,pairs=len(a)))
    return rows


def ridge_prediction(support,labels,query,classes,alpha=.1):
    mean=support.mean(0)
    centered=support-mean
    target=F.one_hot(labels,classes).float()
    bias=target.mean(0)
    gram=centered @ centered.T
    regularizer=alpha*gram.diagonal().mean().clamp_min(1e-6)
    dual=torch.linalg.solve(gram+regularizer*torch.eye(len(support),device=DEVICE),target-bias)
    return (query-mean) @ centered.T @ dual+bias


def episodes(data,people,seed,draws=4):
    rng=np.random.default_rng(seed)
    for name in data:
        d=data[name]
        for person in people[name]:
            own=np.flatnonzero(d['person']==person)
            labels=d['label']
            trial=d['trial']
            slots=d['slot']
            for draw in range(draws):
                if name in MUSIC:
                    early=own[slots[own]<(slots.max()+1)*3//4]
                    classes=np.unique(labels[early])
                    support=np.concatenate([rng.choice(early[labels[early]==c],48//len(classes)+int(j<48%len(classes)),False)
                                            for j,c in enumerate(rng.permutation(classes))])
                    query=own[slots[own]>=(slots.max()+1)*7//8]
                elif name=='dtu':
                    selected=np.concatenate([rng.choice(np.unique(trial[own][labels[own]==c]),3,False) for c in (0,1)])
                    support=own[np.isin(trial[own],selected)]
                    query=own[~np.isin(trial[own],selected)]
                else:
                    group,half=draw%4,(draw//4)%2
                    available=own[(trial[own]%4!=group)&(trial[own]//8==half)]
                    selected=[rng.choice(np.unique(trial[available][labels[available]==c])) for c in (0,1)]
                    support=available[np.isin(trial[available],selected)]
                    query=own[(trial[own]%4==group)&(trial[own]//8!=half)]
                    assert not set(trial[support])&set(trial[query])
                    assert np.all(d['route'][support]==-d['route'][query][0])
                assert not np.intersect1d(support,query).size
                yield name,person,draw,support,query


def embed(model,name,feat,indices):
    return model.representation(name,*[v[indices] for v in feat[name]])


def validate(model,feat,data,people,seed):
    model.eval()
    rows=[]
    with torch.no_grad():
        for name,person,draw,support,query in episodes(data,people,seed,draws=8):
            x=embed(model,name,feat,np.r_[support,query])
            y=torch.as_tensor(data[name]['label'],device=DEVICE)
            scores=ridge_prediction(x[:len(support)],y[support],x[len(support):],int(y.max())+1)
            prediction=scores.argmax(1).cpu().numpy()
            truth=y[query].cpu().numpy()
            accuracy=np.mean([np.mean(prediction[truth==c]==c) for c in np.unique(truth)])
            rows.append(dict(dataset=name,person=person,draw=draw,accuracy=float(accuracy)))
    means={n:float(np.mean([r['accuracy'] for r in rows if r['dataset']==n])) for n in data}
    return means,rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fold',type=int,default=0)
    parser.add_argument('--epochs',type=int,default=12)
    parser.add_argument('--residual',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(SEED+args.fold)
    data={}
    for n in NAMES:
        with np.load(DATA/f'{n}.npz') as archive:
            data[n]={k:archive[k] for k in archive.files}
    splits={n:split(d,args.fold) for n,d in data.items()}
    training={n:np.unique(d['person'][splits[n][0]]) for n,d in data.items()}
    valid={n:np.unique(d['person'][splits[n][1]]) for n,d in data.items()}
    decoder=ResidualAdaptationDecoder if args.residual else AdaptationDecoder
    model=decoder(pooled_csp(data,splits)).to(DEVICE)
    feat=features(model,data,splits)
    texts=prepare_residual(data,feat,splits,model) if args.residual else {}
    with torch.no_grad():
        space=torch.cat([feat[n][1][splits[n][0]] for n in NAMES])
        model.space_mean.copy_(space.mean(0))
        model.space_scale.copy_(space.std(0).clamp_min(.01))
        scales=[feat[n][2][splits[n][0]].square().mean((0,1)) for n in NAMES]
        model.timing_scale.copy_(torch.stack(scales).mean(0).sqrt().clamp_min(.01))
    opt=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.01)
    destination=OUTPUT/'residual' if args.residual else OUTPUT
    destination.mkdir(parents=True,exist_ok=True)
    log=[]
    best=-np.inf
    rng=np.random.default_rng(SEED+args.fold)
    for epoch in range(args.epochs+1):
        if epoch:
            model.train()
            tasks=list(episodes(data,training,SEED+epoch,draws=8))
            pools={n:[e for e in tasks if e[0]==n] for n in NAMES}
            for step in range(32):
                opt.zero_grad(set_to_none=True)
                for name in NAMES:
                    _,_,_,support,query=pools[name][rng.integers(len(pools[name]))]
                    query=rng.choice(query,min(48,len(query)),False)
                    x=embed(model,name,feat,np.r_[support,query])
                    labels=torch.as_tensor(data[name]['label'],device=DEVICE)
                    scores=ridge_prediction(x[:len(support)],labels[support],x[len(support):],int(labels.max())+1)
                    loss=F.cross_entropy(scores*5,labels[query])
                    if args.residual and name in MUSIC:
                        indices=rng.choice(splits[name][0],64,False)
                        prediction=model.describe(feat[name][0][indices])
                        target=texts[name][indices]
                        songs=data[name]['label'][indices]
                        song_tensor=torch.as_tensor(songs,device=DEVICE)
                        loss=loss+.2*caption_contrastive_loss(prediction,target,song_tensor)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Nonfinite {name} episode loss')
                    (loss*(.125 if name in ('NH','CI') else .25)).backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                opt.step()
        means,rows=validate(model,feat,data,valid,923)
        value=np.mean([means['nmedt'],means['musin'],means['dtu'],(means['NH']+means['CI'])/2])
        log.append(dict(epoch=epoch,mean=float(value),scores=means))
        if args.residual:
            description=description_validation(model,feat,data,valid,texts)
            log[-1]['description_same_song']=float(np.mean([r['accuracy'] for r in description]))
        print('epoch',epoch,means,flush=True)
        if value>best:
            best=value
            torch.save(dict(model=model.state_dict(),fold=args.fold,epoch=epoch),destination/f'development_fold_{args.fold}.pt')
            (destination/f'validation_fold_{args.fold}.json').write_text(json.dumps(rows,indent=2))
            if args.residual:
                (destination/f'description_fold_{args.fold}.json').write_text(json.dumps(description,indent=2))
        (destination/f'history_fold_{args.fold}.json').write_text(json.dumps(log,indent=2))
    (destination/f'split_fold_{args.fold}.json').write_text(json.dumps(
        {n:dict(training=training[n].tolist(),validation=valid[n].tolist(),
                excluded_test=np.unique(d['person'][splits[n][2]]).tolist()) for n,d in data.items()},indent=2))


if __name__=='__main__':
    main()
