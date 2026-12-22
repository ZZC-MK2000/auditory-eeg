"""Fit one shared three-branch checkpoint per outer fold on all four datasets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import DEVICE, MusicCaptionEncoder
from joint_four_data import DATA
from train_music_caption_alignment import regularized_csp
from unified_benchmark import OUT, TMP
from summarize_branch_ablation import interval
from instrument_encoding import write_csv
import instrument_encoding as encoding

NAMES = ('nmedt','musin','dtu','NH','CI')
MUSIC = NAMES[:2]
LOCATION = OUT/'joint_four'
if DATA.parent==TMP/'full_musin':
    LOCATION=LOCATION/'musin_full'
SEED = 812


def split(data, fold):
    people = np.unique(data['person'])
    test = people[np.arange(len(people))%4 == fold]
    available = np.setdiff1d(people,test)
    valid = available[fold % len(available)::max(5,len(available)//2)]
    source = np.setdiff1d(available,valid)
    assert len(source) and len(valid) and not set(source)&set(test)
    return tuple(np.flatnonzero(np.isin(data['person'],group)) for group in (source,valid,test))


def pooled_csp(data, splits, names=MUSIC):
    covs = []
    for name in names:
        idx = splits[name][0]
        x = data[name]['raw'][idx,:,::5].astype('f4')
        x -= x.mean(-1,keepdims=True)
        c = x @ x.transpose(0,2,1)
        c /= np.maximum(c.trace(axis1=1,axis2=2),1e-12)[:,None,None]
        pulse = data[name]['pulse'][idx]
        high = pulse>np.median(pulse)
        covs.append([c[~high].mean(0,dtype='f8'),c[high].mean(0,dtype='f8')])
    low,high = np.mean(covs,axis=0)
    filters = [regularized_csp(low,high,16)]
    # Channel indices follow attention_data.CHANNELS. Sixteen local filters in total.
    for group,count in [([0,1,2,3,4,5,6],5),([8,9,10],3),([7,11],2),([12,13,14,15,16],4),([17,18],2)]:
        ix=np.ix_(group,group)
        projected=np.zeros((count,19))
        projected[:,group]=regularized_csp(low[ix],high[ix],count)
        filters.append(projected)
    w=np.concatenate(filters)
    return torch.tensor(w/np.linalg.norm(w,axis=1,keepdims=True),dtype=torch.float32)


def task_name(name):
    return 'duet' if name in ('NH','CI') else name


class JointDecoder(nn.Module):
    def __init__(self, filters):
        super().__init__()
        # The second Pioneer routing slot is trained from scratch on attention labels.
        self.encoder = MusicCaptionEncoder(filters,100,5,architecture='moe',tasks=('song','caption'))
        self.space = nn.Sequential(nn.LayerNorm(950),nn.Linear(950,64),nn.GELU())
        self.temporal = nn.Sequential(nn.Linear(684,32),nn.GELU(),nn.Linear(32,1))
        self.outputs = nn.ModuleDict({name:nn.Linear(192,n) for name,n in [('nmedt',10),('musin',12),('dtu',1),('duet',1)]})
        self.mix = nn.Parameter(torch.ones(3))

    def forward(self, name, band, space, time, audio, route, details=False):
        task = 'song' if name in MUSIC else 'caption'
        tokens = self.encoder.encode_tokens(band)
        routed,_ = self.encoder.moe.route(tokens,task)
        hidden = routed.mean(1)
        projected = F.normalize(self.encoder.heads[task](hidden),dim=-1)
        clap = 10*(projected[:,None,:]*audio).sum(-1)
        spatial = self.space(space)
        identity = self.outputs[task_name(name)](torch.cat([hidden,spatial],dim=-1))
        if name not in MUSIC:
            identity = torch.cat((-identity,identity),dim=-1)*route[:,None]
        temporal_hidden = self.temporal[:2](time)
        timing = self.temporal[2](temporal_hidden).squeeze(-1)
        logits = self.mix[0]*identity + self.mix[1]*clap + self.mix[2]*timing
        components=torch.stack([identity,clap,timing],dim=-1)
        if details:
            contribution=spatial[:,None,:]*self.outputs[task_name(name)].weight[:,hidden.shape[-1]:]
            if name not in MUSIC:
                contribution=torch.cat((-contribution,contribution),dim=1)*route[:,None,None]
            candidate=torch.cat((projected[:,None,:]*audio,contribution,temporal_hidden,components),dim=-1)
            return logits,hidden,spatial,components,candidate-candidate.mean(1,keepdim=True)
        return logits,hidden,spatial,components


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32,device=DEVICE)


def features(model,data,splits,normalization_names=None):
    features={}
    with torch.no_grad():
        for name,d in data.items():
            bands=torch.cat([model.encoder.band_features(tensor(d['raw'][i:i+128])) for i in range(0,len(d['label']),128)])
            features[name]=[bands,tensor(d['space']),tensor(d['timing']),F.normalize(tensor(d['audio']),dim=-1),tensor(d['route'])]
        names=features if normalization_names is None else normalization_names
        if names:
            training=[features[n][0][splits[n][0]] for n in names]
            mean=torch.stack([bands.mean((0,1)) for bands in training]).mean(0)
            std=torch.stack([((bands-mean)**2).mean((0,1)) for bands in training]).mean(0).clamp_min(1e-5).sqrt()
            model.encoder.feature_mean.copy_(mean)
            model.encoder.feature_std.copy_(std)
    return features


def forward(model,name,features,ids,details=False):
    return model(name,*[x[ids] for x in features[name]],details=details)


def validation(model,data,features,splits):
    model.eval()
    result={}
    with torch.no_grad():
        for name in data:
            idx=splits[name][1]
            pred=np.concatenate([forward(model,name,features,b)[0].argmax(1).cpu().numpy()
                                 for b in np.array_split(idx,max(1,int(np.ceil(len(idx)/128))))])
            result[name]=float(np.mean(pred==data[name]['label'][idx]))
    return result


def train(fold,data,splits):
    torch.manual_seed(SEED+fold)
    rng=np.random.default_rng(SEED+fold)
    model=JointDecoder(pooled_csp(data,splits)).to(DEVICE)
    feats=features(model,data,splits)
    opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.01)
    labels={n:torch.as_tensor(d['label'],device=DEVICE,dtype=torch.long) for n,d in data.items()}
    best=-np.inf
    history=[]
    path=LOCATION/f'fold_{fold}.pt'
    schedules={n:np.concatenate([rng.permutation(splits[n][0])
                    for _ in range(int(np.ceil(8192/len(splits[n][0]))))]) for n in NAMES}
    for epoch in range(8):
        model.train()
        for step in range(32):
            opt.zero_grad(set_to_none=True)
            for name in NAMES:
                start=(epoch*32+step)*32
                batch=schedules[name][start:start+32]
                scores=forward(model,name,feats,batch)[0]
                loss=F.cross_entropy(scores,labels[name][batch])
                (loss*(.125 if name in ('NH','CI') else .25)).backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        values=validation(model,data,feats,splits)
        criterion=np.mean([values['nmedt'],values['musin'],values['dtu'],(values['NH']+values['CI'])/2])
        history.append(dict(epoch=epoch+1,score=float(criterion),by_dataset=values))
        covered=(epoch+1)*1024>=max(len(splits[n][0]) for n in NAMES)
        if covered and criterion>best:
            best=criterion
            torch.save(dict(model=model.state_dict(),epoch=epoch+1,fold=fold),path)
        print('fold',fold,'epoch',epoch+1,'validation',round(criterion,3),flush=True)
    checkpoint=torch.load(path,map_location=DEVICE,weights_only=True)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest={n:{role:np.unique(data[n]['person'][i]).tolist() for role,i in zip(('train','validation','test'),parts)}
              for n,parts in splits.items()}
    (LOCATION/f'fold_{fold}.json').write_text(json.dumps(dict(sha256=digest,best_epoch=checkpoint['epoch'],
        participants=manifest,history=history,steps=256,seed=SEED+fold),indent=2))
    return model,feats,digest


def personal_ridge(x,y,query):
    mu=x.mean(0)
    scale=np.maximum(x.std(0),.15*np.sqrt(np.mean(x.var(0)))+1e-6)
    train=(x-mu)/scale
    test=(query-mu)/scale
    target=y-y.mean(0)
    gram=train @ train.T
    gram.flat[::len(train)+1]+=len(train)*2.
    return test @ train.T @ np.linalg.solve(gram,target) + y.mean(0)


def evaluate(name,d,ids,model,features,fold,digest,audit_partitions=False):
    from itertools import product
    rows=[]
    with torch.no_grad():
        batches=[forward(model,name,features,i,details=True) for i in np.array_split(ids,int(np.ceil(len(ids)/128)))]
        logits,hidden,space,components,candidate=[torch.cat(list(v)).cpu().numpy() for v in zip(*batches)]
    rawspace=d['space'][ids]
    band=features[name][0][ids].mean(1).cpu().numpy()
    person,trial,y,slot,route=[d[k][ids] for k in ('person','trial','label','slot','route')]

    if name in MUSIC:
        learned = np.column_stack((hidden,space,components.reshape(len(ids),-1)))
    else:
        learned = np.column_stack((hidden,space*route[:,None],components[:,1]-components[:,0]))

    def assess(p,protocol,draw,cal,test):
        assert not np.intersect1d(cal,test).size and len(cal) and len(test)
        if protocol not in ('within_playback','within_4min','within_full'):
            assert not set(trial[cal])&set(trial[test])
        if protocol=='cross_ear':
            assert set(route[cal])=={-route[test][0]} and len(np.unique(route[test]))==1
        partitions={}
        if audit_partitions:
            partitions={key:hashlib.sha256(ids[index].astype('<i8').tobytes()).hexdigest()
                        for key,index in (('calibration_rows',cal),('test_rows',test))}
        original=logits[test]
        if protocol in ('within_4min','within_full'):
            targets=np.eye(logits.shape[1])[y[cal]]
            adapted=personal_ridge(learned[cal],targets,learned[test])
        elif protocol=='known_catalogue':
            # One candidate-shared correction trained on the personal calibration songs.
            # A missing catalogue class never receives a fitted individual intercept.
            c=components-components.mean(1,keepdims=True)
            targets=np.eye(logits.shape[1])[y[cal]]
            correction=personal_ridge(c[cal].reshape(-1,3),targets.ravel()-logits[cal].ravel(),c[test].reshape(-1,3))
            adapted=original+correction.reshape(original.shape)
        elif name in MUSIC:
            x=np.column_stack((band,hidden,space,rawspace,components.reshape(len(ids),-1)))
            # Fit one classifier, directly on frozen features.
            adapted=personal_ridge(x[cal],np.eye(logits.shape[1])[y[cal]],x[test])
        else:
            x=np.column_stack((hidden,band,space*route[:,None],rawspace*route[:,None],components[:,1]-components[:,0]))
            delta=logits[:,1]-logits[:,0]
            z=personal_ridge(x[cal],(2*y[cal]-1)-delta[cal],x[test])+delta[test]
            adapted=np.stack((-z,z),axis=-1)
        arms=[('zero',original),('personal',adapted)]
        if protocol in ('known_catalogue','held_trials','cross_ear'):
            if name not in MUSIC:
                targets=np.eye(logits.shape[1])[y[cal]]
                arms.append(('direct_ridge',personal_ridge(learned[cal],targets,learned[test])))
            width=candidate.shape[-1]
            targets=np.eye(logits.shape[1])[y[cal]]
            correction=personal_ridge(candidate[cal].reshape(-1,width),targets.ravel()-logits[cal].ravel(),
                                      candidate[test].reshape(-1,width))
            arms.append(('candidate_ridge',original+correction.reshape(original.shape)))
        if protocol=='within_4min' and name not in MUSIC:
            # Shuffle instructions across complete recordings, preserving class counts per routing.
            fake=y.copy()
            rng=np.random.default_rng(41009+draw)
            for side in np.unique(route[test]):
                recordings=np.unique(trial[test][route[test]==side])
                values=np.array([y[test][trial[test]==t][0] for t in recordings])
                for t,v in zip(recordings,rng.permutation(values)):
                    fake[(person==p)&(trial==t)]=v
            arms.append(('permuted_trial_labels',personal_ridge(learned[cal],np.eye(2)[fake[cal]],learned[test])))
        if protocol in ('within_4min','within_full') and name in MUSIC:
            selected=band if name=='nmedt' else np.column_stack((band,hidden))
            arms.append(('spectral_readout',personal_ridge(selected[cal],targets,selected[test])))
        for variant,pred in arms:
            truth=fake if variant=='permuted_trial_labels' else y
            for metric in ('window','trial'):
                if metric=='trial':
                    targets=np.array([truth[test][trial[test]==t][0] for t in np.unique(trial[test])])
                    s=np.stack([pred[trial[test]==t].mean(0) for t in np.unique(trial[test])])
                else:
                    targets,s=truth[test],pred
                recalls=[np.mean(s.argmax(1)[targets==c]==c) for c in np.unique(targets)]
                rows.append(dict(dataset=name,fold=fold,checkpoint=digest,person=p,protocol=protocol,draw=draw,
                                 cal_windows=len(cal),test_windows=len(test),metric=metric,variant=variant,
                                 correct=float(np.mean(s.argmax(1)==targets)),macro_recall=float(np.mean(recalls)),
                                 **partitions))

    for p in np.unique(person):
        own=np.flatnonzero(person==p)
        w=int(slot.max()+1)
        end_train,start_test=(16,19) if name in ('NH','CI') else (w*3//4,w*7//8)
        early=own[slot[own]<end_train]
        late=own[slot[own]>=start_test]
        assess(p,'within_full',0,early,late)
        classes=np.unique(y[early])
        for draw in range(10):
            rng=np.random.default_rng(3127+draw)
            selection=[rng.choice(early[y[early]==label],48//len(classes)+int(j<48%len(classes)),False)
                       for j,label in enumerate(rng.permutation(classes))]
            cal=np.concatenate(selection)
            assert len(cal)==len(np.unique(cal))==48
            assess(p,'within_4min',draw,cal,late)
        if name in MUSIC or name=='dtu':
            assess(p,'within_playback',0,own[slot[own]<w*3//4],own[slot[own]>=w*7//8])
        if name in MUSIC:
            n=logits.shape[1]
            for draw in range(n):
                target=(y[own]-draw)%n < 4
                cal=np.concatenate([own[(y[own]==s)&(slot[own]<12)] for s in np.unique(y[own][target])])
                assert len(cal)==48
                assess(p,'known_catalogue',draw,cal,own[~target])
        elif name=='dtu':
            for draw in range(10):
                rng=np.random.default_rng(992+draw)
                choices=np.concatenate([rng.choice(np.unique(trial[own][y[own]==c]),3,False) for c in (0,1)])
                select=np.isin(trial[own],choices)
                assess(p,'held_trials',draw,own[select],own[~select])
        else:
            for group in range(4):
                for half in (0,1):
                    avail=own[(trial[own]%4!=group)&(trial[own]//8==half)]
                    tests=own[(trial[own]%4==group)&(trial[own]//8!=half)]
                    for i,(a,b) in enumerate(product(*(np.unique(trial[avail][y[avail]==c]) for c in (0,1)))):
                        assess(p,'cross_ear',group*18+half*9+i,avail[np.isin(trial[avail],(a,b))],tests)
    return rows


def summarize(rows):
    summary=[]
    for n,protocol,metric in sorted({(r['dataset'],r['protocol'],r['metric']) for r in rows}):
        local=[r for r in rows if (r['dataset'],r['protocol'],r['metric'])==(n,protocol,metric)]
        def means(arm):
            return np.array([np.mean([r['macro_recall'] for r in local if r['person']==p and r['variant']==arm])
                             for p in sorted({r['person'] for r in local})])
        a,b=means('zero'),means('personal')
        spectral=means('spectral_readout').mean() if any(r['variant']=='spectral_readout' for r in local) else ''
        extra={arm:means(arm).mean() if any(r['variant']==arm for r in local) else ''
               for arm in ('candidate_ridge','direct_ridge','permuted_trial_labels')}
        summary.append(dict(dataset=n,protocol=protocol,metric=metric,listeners=len(a),zero=a.mean(),personal=b.mean(),spectral_readout=spectral,
                            **extra,
                            **{f'delta_{k}':v for k,v in interval(b-a).items()}))
    encoding.OUT=LOCATION
    write_csv('summary.csv',summary)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--evaluate-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    LOCATION.mkdir(parents=True,exist_ok=True)
    data={}
    for n in NAMES:
        with np.load(DATA/f'{n}.npz') as f:
            data[n]={k:f[k] for k in f.files}
    rows=[]
    for fold in range(4):
        splits={n:split(d,fold) for n,d in data.items()}
        if args.evaluate_only:
            path=LOCATION/f'fold_{fold}.pt'
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest==json.loads(path.with_suffix('.json').read_text())['sha256']
            checkpoint=torch.load(path,map_location=DEVICE,weights_only=True)
            model=JointDecoder(checkpoint['model']['encoder.spatial_filters']).to(DEVICE)
            feat=features(model,data,splits)
            model.load_state_dict(checkpoint['model'])
            model.eval().requires_grad_(False)
        else:
            model,feat,digest=train(fold,data,splits)
        predictions=[]
        for n in NAMES:
            predictions.extend(evaluate(n,data[n],splits[n][2],model,feat,fold,digest))
        encoding.OUT=LOCATION
        write_csv(f'fold_{fold}_results.csv',predictions)
        rows.extend(predictions)
        del model,feat
    summarize(rows)


if __name__=='__main__':
    main()
