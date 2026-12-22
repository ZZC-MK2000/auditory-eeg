"""Jointly train all listeners' early windows, freeze, and calibrate personal heads."""
import argparse
import hashlib
import json
from collections import defaultdict
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from joint_adaptation import ResidualAdaptationDecoder, prepare_residual, caption_contrastive_loss
from joint_four_train import DATA, DEVICE, LOCATION, MUSIC, NAMES, features, pooled_csp
from probe_joint_calibration import classify
from unified_music import locate
import instrument_encoding as encoding

DESTINATION=LOCATION/'known_listeners'


def normalize_listeners(data,feat,splits,model,destination):
    statistics={}
    with torch.no_grad():
        for n,d in data.items():
            for p in np.unique(d['person']):
                all_rows=np.flatnonzero(d['person']==p)
                train=splits[n][0][d['person'][splits[n][0]]==p]
                columns=(0,1,5) if n in MUSIC else (0,1)
                for column in columns:
                    values=feat[n][column]
                    mean=values[train].mean(0)
                    variance=values[train].var(0,unbiased=False)
                    scale=(variance+.1*variance.mean()+1e-6).sqrt()
                    values[all_rows]=((values[all_rows]-mean)/scale).clamp(-8,8)
                    key=f'{n}_{p}_{column}'
                    statistics[key+'_mean']=mean.cpu().numpy()
                    statistics[key+'_scale']=scale.cpu().numpy()
            if n in MUSIC:
                native=feat[n][5][splits[n][0]]
                getattr(model,f'{n}_native_mean').copy_(native.mean(0))
                getattr(model,f'{n}_native_scale').copy_(native.std(0).clamp_min(.01))
        bands=torch.cat([feat[n][0][splits[n][0]] for n in data])
        model.encoder.feature_mean.copy_(bands.mean((0,1)))
        model.encoder.feature_std.copy_(bands.std((0,1)).clamp_min(.01))
    destination.mkdir(parents=True,exist_ok=True)
    np.savez(destination/'listener_normalization.npz',**statistics)


def time_split(name,d):
    n=d['slot'].max()+1
    end,start=(16,19) if name in ('NH','CI') else (n*3//4,n*7//8)
    slot=d['slot']
    return np.flatnonzero(slot<end),np.flatnonzero((slot>=end)&(slot<start)),np.flatnonzero(slot>=start)


def cross_ear_split(d,group,half):
    """Exclude held recordings in both cohorts from shared training and calibration."""
    available=(d['trial']%4!=group)&(d['trial']//8==half)
    train=np.flatnonzero(available&(d['slot']<16))
    valid=np.flatnonzero(available&(d['slot']>=16)&(d['slot']<19))
    test=np.flatnonzero((d['trial']%4==group)&(d['trial']//8!=half))
    assert not set(d['trial'][np.r_[train,valid]])&set(d['trial'][test])
    assert len(np.unique(d['route'][train]))==len(np.unique(d['route'][test]))==1
    assert d['route'][train[0]]==-d['route'][test[0]]
    return train,valid,test


def checkpoint_splits(state,data):
    splits={n:time_split(n,d) for n,d in data.items()}
    if state.get('duet_both_sides',False):
        from joint_cross_ear_training import held_record_split
        for n in ('NH','CI'):
            if n in data:
                splits[n]=held_record_split(data[n],state['duet_held_group'],state.get('train_all_slots',False),
                                             state.get('validation_holdout',True))
        return splits
    group,half=state.get('duet_held_group'),state.get('duet_source_half')
    assert (group is None)==(half is None)
    if group is not None:
        for n in ('NH','CI'):
            if n in data:
                splits[n]=cross_ear_split(data[n],group,half)
    return splits


class KnownListenerDecoder(ResidualAdaptationDecoder):
    def __init__(self,filters,native=False,separate_attention=False):
        super().__init__(filters)
        self.native=native
        self.separate_attention=separate_attention
        if native:
            self.encoder.moe.experts['attention']=deepcopy(self.encoder.moe.experts['shared'])
            self.encoder.moe.gates['attention']=nn.Linear(128,2)
        heads=(('nmedt',10),('musin',12),('speech',2),('instrument',2)) if separate_attention else (('nmedt',10),('musin',12),('attention',2))
        self.embeddings=nn.ModuleDict({n:nn.Sequential(nn.LazyLinear(256),nn.GELU(),nn.Dropout(.2),
                                                      nn.Linear(256,128)) for n,_ in heads})
        self.classifiers=nn.ModuleDict({n:nn.Linear(128,c) for n,c in heads})
        self.audio_projection=nn.Linear(128,512)

    def task_for(self,name):
        if name in MUSIC:
            return name
        return ('speech' if name=='dtu' else 'instrument') if self.separate_attention else 'attention'

    def forward(self,name,*inputs):
        z=super().representation(name,*inputs)
        task=self.task_for(name)
        hidden=self.embeddings[task](z)
        return self.classifiers[task](hidden),hidden

    def describe(self,band):
        if self.native:
            return self.encoder.task_output(self.encoder.encode_tokens(band),'caption')[2]
        return super().describe(band)


def split_attention_state(state):
    result={}
    for key,value in state.items():
        if key.startswith(('embeddings.attention.','classifiers.attention.')):
            for task in ('speech','instrument'):
                result[key.replace('.attention.',f'.{task}.',1)]=value
        else:
            result[key]=value
    return result


def native_features(model,feat):
    run,_,_=locate('musin')
    state=torch.load(run/'regional_csp_s0.pt',map_location=DEVICE,weights_only=True)['state_dict']
    # Native music bands are computed with the original 200 Hz tokenizer.
    # The 100 Hz mask remains necessary only for extracting attention EEG bands.
    excluded=('spatial_filters','feature_mean','feature_std','tokenizer.band_mask')
    shared={k:v for k,v in state.items() if k not in excluded}
    incompatible=model.encoder.load_state_dict(shared,strict=False)
    assert not incompatible.unexpected_keys
    assert all(k in excluded or 'attention' in k for k in incompatible.missing_keys)
    model.encoder.moe.experts['attention'].load_state_dict(model.encoder.moe.experts['shared'].state_dict())
    teachers={}
    for name in feat:
        if name in MUSIC:
            with np.load(DATA.parent/'native_pioneer'/f'{name}.npz') as cache:
                feat[name][0]=torch.as_tensor(cache['bands'],device=DEVICE)
                teachers[name]=torch.as_tensor(cache['song'],device=DEVICE)
        else:
            feat[name][0]=model.encoder.standardize(feat[name][0])
    model.encoder.feature_mean.zero_()
    model.encoder.feature_std.fill_(1)
    return teachers


def infer(model,name,feat,ids):
    with torch.no_grad():
        result=[model(name,*[x[batch] for x in feat[name]])
                for batch in np.array_split(ids,max(1,int(np.ceil(len(ids)/128))))]
        return [torch.cat([r[i] for r in result]).cpu().numpy() for i in (0,1)]


def calibrate(name,d,source_scores,hidden,splits,phase):
    train,valid,test=splits
    query=valid if phase=='validation' else test
    labels=d['label']
    classes=int(labels.max())+1
    rows=[]
    for p in np.unique(d['person']):
        early=train[d['person'][train]==p]
        held=query[d['person'][query]==p]
        for draw in range(10):
            rng=np.random.default_rng(3127+draw)
            order=rng.permutation(np.unique(labels[early]))
            support=np.concatenate([rng.choice(early[labels[early]==c],48//len(order)+int(i<48%len(order)),False)
                                    for i,c in enumerate(order)])
            for alpha in (.01,.1,1.,10.):
                predictions=classify(hidden[support],labels[support],hidden[held],classes,True,0.,alpha)
                for mix in (0.,.5,1.):
                    # Both terms have a normalized class scale.
                    prior=torch.softmax(torch.tensor(source_scores[held]),dim=-1).numpy()
                    scores=(1-mix)*predictions+mix*prior
                    guess=scores.argmax(1)
                    score=np.mean([np.mean(guess[labels[held]==c]==c) for c in np.unique(labels[held])])
                    trial=d['trial'][held]
                    trial_score=np.mean([scores[trial==t].mean(0).argmax()==labels[held][trial==t][0]
                                         for t in np.unique(trial)])
                    rows.append(dict(dataset=name,person=p,draw=draw,alpha=alpha,mix=mix,window=float(score),
                                     trial=float(trial_score),cal_windows=len(support),
                                     calibration_rows=hashlib.sha256(support.astype('<i8').tobytes()).hexdigest(),
                                     query_rows=hashlib.sha256(held.astype('<i8').tobytes()).hexdigest()))
    return rows


def main(argv=None, *, destination=DESTINATION, fit_csp=pooled_csp, prepare_native=native_features,
         training_only=False):
    DESTINATION=destination
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=24)
    parser.add_argument('--subject-normalize',action='store_true')
    parser.add_argument('--native-pioneer',action='store_true')
    parser.add_argument('--duet-held-group',type=int,choices=range(4))
    parser.add_argument('--duet-source-half',type=int,choices=(0,1))
    args=parser.parse_args(argv)
    if args.subject_normalize:
        DESTINATION=DESTINATION/'subject_normalized'
    if args.native_pioneer:
        assert not args.subject_normalize
        DESTINATION=DESTINATION/'native_pioneer_finite'
    strict=args.duet_held_group is not None
    assert strict==(args.duet_source_half is not None)
    if strict:
        DESTINATION=DESTINATION/'strict_duet'/f'group_{args.duet_held_group}_half_{args.duet_source_half}'
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(2026)
    rng=np.random.default_rng(2026)
    data={}
    for n in NAMES:
        with np.load(DATA/f'{n}.npz') as archive:
            data[n]={k:archive[k] for k in archive.files}
    splits={n:time_split(n,d) for n,d in data.items()}
    if strict:
        for n in ('NH','CI'):
            splits[n]=cross_ear_split(data[n],args.duet_held_group,args.duet_source_half)
    for n,(train,valid,test) in splits.items():
        assert not set(train)&set(valid) and not set(train)&set(test) and not set(valid)&set(test)
        if not (strict and n in ('NH','CI')):
            assert len(train)+len(valid)+len(test)==len(data[n]['label'])
    model=KnownListenerDecoder(fit_csp(data,splits),native=args.native_pioneer).to(DEVICE)
    feat=features(model,data,splits)
    texts=prepare_residual(data,feat,splits,model)
    teachers=prepare_native(model,feat) if args.native_pioneer else {}
    if args.subject_normalize:
        normalize_listeners(data,feat,splits,model,DESTINATION)
    with torch.no_grad():
        source=torch.cat([feat[n][1][splits[n][0]] for n in NAMES])
        model.space_mean.copy_(source.mean(0))
        model.space_scale.copy_(source.std(0).clamp_min(.01))
        energy=[feat[n][2][splits[n][0]].square().mean((0,1)) for n in NAMES]
        model.timing_scale.copy_(torch.stack(energy).mean(0).sqrt().clamp_min(.01))
        for n in NAMES:
            model(n,*[x[splits[n][0][:2]] for x in feat[n]])
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
    targets={n:torch.as_tensor(d['label'],device=DEVICE) for n,d in data.items()}
    best=-np.inf
    history=[]
    DESTINATION.mkdir(parents=True,exist_ok=True)
    manifest={n:{role:dict(windows=len(ids),indices_sha256=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest())
                 for role,ids in zip(('train','validation','test'),parts)} for n,parts in splits.items()}
    (DESTINATION/'splits.json').write_text(json.dumps(manifest,indent=2))
    for epoch in range(args.epochs):
        model.train()
        sums=defaultdict(float)
        for step in range(75):
            opt.zero_grad(set_to_none=True)
            for n in NAMES:
                ids=rng.choice(splits[n][0],64,False)
                logits,z=model(n,*[x[ids] for x in feat[n]])
                loss=F.cross_entropy(logits,targets[n][ids])
                if n in MUSIC:
                    audio=feat[n][3][ids,targets[n][ids]]
                    loss=loss+.1*(1-(F.normalize(model.audio_projection(z),dim=-1)*audio).sum(-1)).mean()
                    if args.native_pioneer:
                        aligned=model.encoder.task_output(model.encoder.encode_tokens(feat[n][0][ids]),'song')[2]
                        loss=loss+.3*(1-(aligned*teachers[n][ids]).sum(-1)).mean()
                    caption=model.describe(feat[n][0][ids])
                    target=texts[n][ids]
                    loss=loss+.1*caption_contrastive_loss(caption,target,targets[n][ids])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite {n} loss')
                (loss*(.125 if n in ('NH','CI') else .25)).backward()
                sums[n]+=loss.item()/75
            nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
        model.eval()
        accuracies={}
        for n in NAMES:
            ids=splits[n][1]
            logits,_=infer(model,n,feat,ids)
            accuracies[n]=float(np.mean(logits.argmax(1)==data[n]['label'][ids]))
        criterion=np.mean([accuracies['nmedt'],accuracies['musin'],accuracies['dtu'],
                           (accuracies['NH']+accuracies['CI'])/2])
        history.append(dict(epoch=epoch+1,loss=dict(sums),validation=accuracies))
        if criterion>best:
            best=criterion
            torch.save(dict(model=model.state_dict(),epoch=epoch+1,subject_normalize=args.subject_normalize,
                            native_pioneer=args.native_pioneer,duet_held_group=args.duet_held_group,
                            duet_source_half=args.duet_source_half),DESTINATION/'model.pt')
        (DESTINATION/'history.json').write_text(json.dumps(history,indent=2,allow_nan=False))
        print('epoch',epoch+1,accuracies,flush=True)
    if training_only:
        return
    state=torch.load(DESTINATION/'model.pt',map_location=DEVICE,weights_only=True)
    model.load_state_dict(state['model'])
    model.eval().requires_grad_(False)
    report={}
    for n in NAMES:
        logits,z=infer(model,n,feat,np.arange(len(data[n]['label'])))
        candidates=calibrate(n,data[n],logits,z,splits[n],'validation')
        scores=defaultdict(list)
        for r in candidates:
            scores[r['alpha'],r['mix']].append(r['window'])
        chosen=max(scores,key=lambda k:np.mean(scores[k]))
        result=[r for r in calibrate(n,data[n],logits,z,splits[n],'test') if (r['alpha'],r['mix'])==chosen]
        encoding.OUT=DESTINATION
        encoding.write_csv(f'{n}_personal.csv',result)
        report[n]=dict(alpha=chosen[0],mix=chosen[1],validation=float(np.mean(scores[chosen])),
                       test_window=float(np.mean([r['window'] for r in result])),
                       test_trial=float(np.mean([r['trial'] for r in result])))
    (DESTINATION/'summary.json').write_text(json.dumps(dict(epoch=state['epoch'],tasks=report,
        duet_protocol='held_recordings_cross_ear' if strict else 'within_playback',
        duet_held_group=args.duet_held_group,duet_source_half=args.duet_source_half),indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
