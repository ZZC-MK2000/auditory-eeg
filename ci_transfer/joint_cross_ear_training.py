"""Train both ear mappings; calibrate on one mapping and test new opposite-ear trials.

One recording group is held for testing and another for validation across all
NH/CI listeners. Shared fitting uses only early windows of the other two groups.
Personal adaptation episodes explicitly cross ear mappings during training.
"""
import argparse
import hashlib
import json
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import instrument_encoding as encoding
from attention_data import CHANNELS
from instrument_spatial import MIRROR
from joint_adaptation import caption_contrastive_loss, prepare_residual
from joint_four_train import DATA, DEVICE, LOCATION, MUSIC, NAMES, features, pooled_csp
from joint_known_listeners import KnownListenerDecoder, calibrate, infer, native_features, time_split
from joint_personal_objective import personal_ridge


def canonical_ear_data(data):
    """Align EEG and lag features to the same instrument-to-ear mapping."""
    order=np.arange(len(CHANNELS))
    for left,right in MIRROR:
        i,j=CHANNELS.index(left),CHANNELS.index(right)
        order[i],order[j]=j,i
    assert np.array_equal(order[order],np.arange(len(order)))
    aligned=dict(data)
    for name in ('NH','CI'):
        if name not in data:
            continue
        original=data[name]
        flipped=original['route']==-1
        d=dict(original)
        d['raw']=original['raw'].copy()
        d['raw'][flipped]=original['raw'][flipped][:,order]
        d['space']=original['space']*original['route'][:,None]
        d['timing']=original['timing'].copy()
        lag_shape=(*d['timing'].shape[:2],len(order),-1)
        timing=d['timing'].reshape(lag_shape)
        timing[flipped]=timing[flipped][:,:,order]
        d['route']=np.ones_like(original['route'])
        aligned[name]=d
    return aligned


def held_record_split(d,group,all_slots=False,validation_holdout=True):
    """Hold one recording group for testing in both cohorts.

    validation_holdout=True keeps a second recording group out of shared training
    for readout selection. With False the selection windows are late slots of the
    training recordings, so shared training sees twelve instead of eight
    recordings per listener while the test group stays untouched.
    """
    valid_group=(group+1)%4
    role=d['trial']%4
    if validation_holdout:
        eligible=(role!=group)&(role!=valid_group)
        if not all_slots:
            eligible&=d['slot']<16
        train=np.flatnonzero(eligible)
        valid=np.flatnonzero(role==valid_group)
    else:
        eligible=role!=group
        if not all_slots:
            eligible&=d['slot']<16
        train=np.flatnonzero(eligible)
        valid=np.flatnonzero(eligible&(d['slot']>=16)&(d['slot']<19))
    test=np.flatnonzero(role==group)
    assert not set(d['trial'][train])&set(d['trial'][test])
    assert not set(d['trial'][valid])&set(d['trial'][test])
    assert set(d['route'][train])=={-1,1}
    return train,valid,test


def direction_split(d,splits,half):
    train,valid,test=splits
    return (train[d['trial'][train]//8==half],
            valid[d['trial'][valid]//8!=half],test[d['trial'][test]//8!=half])


def training_episode(d,train,rng):
    p=rng.choice(np.unique(d['person'][train]))
    half=int(rng.integers(2))
    own=train[d['person'][train]==p]
    source=own[d['trial'][own]//8==half]
    other=own[d['trial'][own]//8!=half]
    support=np.concatenate([rng.choice(source[d['label'][source]==c],24,False) for c in (0,1)])
    query=rng.choice(other,min(32,len(other)),False)
    assert not set(d['trial'][support])&set(d['trial'][query])
    assert np.all(d['route'][support]==-d['route'][query][0])
    return support,query


def validation_personal(d,z,splits):
    results=[]
    y=d['label']
    for half in (0,1):
        train,valid,_=direction_split(d,splits,half)
        for p in np.unique(d['person']):
            source=train[d['person'][train]==p]
            query=valid[d['person'][valid]==p]
            for draw in range(2):
                rng=np.random.default_rng(3127+draw)
                support=np.concatenate([rng.choice(source[y[source]==c],24,False) for c in (0,1)])
                with torch.no_grad():
                    scores=personal_ridge(torch.as_tensor(z[support],device=DEVICE),torch.as_tensor(y[support],device=DEVICE),
                        torch.as_tensor(z[query],device=DEVICE),2)
                pred=scores.argmax(1).cpu().numpy()
                results.append(np.mean([np.mean(pred[y[query]==c]==c) for c in (0,1)]))
    return float(np.mean(results))


def calibrated_results(name,d,logits,z,splits,phase):
    if name not in ('NH','CI'):
        return calibrate(name,d,logits,z,splits,phase)
    rows=[]
    for half in (0,1):
        for row in calibrate(name,d,logits,z,direction_split(d,splits,half),phase):
            rows.append(dict(row,source_half=half,query_half=1-half))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--group',type=int,choices=range(4),default=0)
    parser.add_argument('--epochs',type=int,default=18)
    parser.add_argument('--personal-weight',type=float,default=1.)
    parser.add_argument('--separate-attention',action='store_true')
    parser.add_argument('--canonical-ear',action='store_true')
    parser.add_argument('--train-all-slots',action='store_true')
    parser.add_argument('--tag',default='')
    parser.add_argument('--no-validation-holdout',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(2026)
    rng=np.random.default_rng(2026)
    data={}
    for n in NAMES:
        with np.load(DATA/f'{n}.npz') as a:
            data[n]={k:a[k] for k in a.files}
    splits={n:held_record_split(d,args.group,args.train_all_slots,not args.no_validation_holdout) if n in ('NH','CI') else time_split(n,d) for n,d in data.items()}
    dest=LOCATION/'known_listeners'/'both_ear_training'/f'group_{args.group}_weight_{args.personal_weight:g}'
    if args.separate_attention:
        dest=dest.with_name(dest.name+'_separate')
    if args.canonical_ear:
        dest=dest.with_name(dest.name+'_canonical')
    if args.train_all_slots:
        dest=dest.with_name(dest.name+'_allslots')
    if args.tag:
        dest=dest.with_name(dest.name+'_'+args.tag)
    dest.mkdir(parents=True,exist_ok=True)
    # No checkpoint previously exposed to duet recordings is loaded here.
    model=KnownListenerDecoder(pooled_csp(data,splits),native=True,separate_attention=args.separate_attention).to(DEVICE)
    feat=features(model,canonical_ear_data(data) if args.canonical_ear else data,splits)
    text=prepare_residual(data,feat,splits,model)
    teachers=native_features(model,feat)
    with torch.no_grad():
        source=torch.cat([feat[n][1][splits[n][0]] for n in NAMES])
        model.space_mean.copy_(source.mean(0))
        model.space_scale.copy_(source.std(0).clamp_min(.01))
        energy=[feat[n][2][splits[n][0]].square().mean((0,1)) for n in NAMES]
        model.timing_scale.copy_(torch.stack(energy).mean(0).sqrt().clamp_min(.01))
        for n in NAMES:
            model(n,*[a[splits[n][0][:2]] for a in feat[n]])
    target={n:torch.as_tensor(d['label'],device=DEVICE) for n,d in data.items()}
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
    history=[]
    best=-np.inf
    manifest={n:{role:dict(rows=len(ids),sha256=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
                    trials=np.unique(data[n]['trial'][ids]).tolist()) for role,ids in zip(('train','validation','test'),parts)} for n,parts in splits.items()}
    (dest/'splits.json').write_text(json.dumps(manifest,indent=2))
    for epoch in range(args.epochs):
        model.train()
        losses=defaultdict(float)
        for step in range(60):
            opt.zero_grad(set_to_none=True)
            for n in NAMES:
                ids=rng.choice(splits[n][0],64,False)
                logits,z=model(n,*[a[ids] for a in feat[n]])
                loss=F.cross_entropy(logits,target[n][ids])
                if n in MUSIC:
                    audio=feat[n][3][ids,target[n][ids]]
                    loss+=.1*(1-(F.normalize(model.audio_projection(z),dim=-1)*audio).sum(-1)).mean()
                    aligned=model.encoder.task_output(model.encoder.encode_tokens(feat[n][0][ids]),'song')[2]
                    loss+=.3*(1-(aligned*teachers[n][ids]).sum(-1)).mean()
                    loss+=.1*caption_contrastive_loss(model.describe(feat[n][0][ids]),text[n][ids],target[n][ids])
                elif n in ('NH','CI'):
                    support,query=training_episode(data[n],splits[n][0],rng)
                    rows=np.r_[support,query]
                    _,hidden=model(n,*[a[rows] for a in feat[n]])
                    scores=personal_ridge(hidden[:48],target[n][support],hidden[48:],2)
                    loss+=args.personal_weight*F.cross_entropy(scores*5,target[n][query])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite {n} objective')
                (loss*(.125 if n in ('NH','CI') else .25)).backward()
                losses[n]+=loss.item()/60
            nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
        model.eval()
        values={}
        for n in NAMES:
            if n in ('NH','CI'):
                _,z=infer(model,n,feat,np.arange(len(data[n]['label'])))
                values[n]=validation_personal(data[n],z,splits[n])
            else:
                logits,_=infer(model,n,feat,splits[n][1])
                values[n]=float(np.mean(logits.argmax(1)==data[n]['label'][splits[n][1]]))
        criterion=np.mean([values['nmedt'],values['musin'],values['dtu'],(values['NH']+values['CI'])/2])
        history.append(dict(epoch=epoch+1,loss=dict(losses),validation=values))
        if criterion>best:
            best=criterion
            torch.save(dict(model=model.state_dict(),epoch=epoch+1,native_pioneer=True,
                duet_both_sides=True,duet_held_group=args.group,personal_weight=args.personal_weight,
                separate_attention=args.separate_attention,canonical_ear=args.canonical_ear,
                train_all_slots=args.train_all_slots,validation_holdout=not args.no_validation_holdout),dest/'model.pt')
        (dest/'history.json').write_text(json.dumps(history,indent=2,allow_nan=False))
        print('both-ear epoch',epoch+1,values,flush=True)
    state=torch.load(dest/'model.pt',map_location=DEVICE,weights_only=True)
    model.load_state_dict(state['model'])
    model.eval().requires_grad_(False)
    report={}
    for n in NAMES:
        logits,z=infer(model,n,feat,np.arange(len(data[n]['label'])))
        choices=defaultdict(list)
        for r in calibrated_results(n,data[n],logits,z,splits[n],'validation'):
            choices[r['alpha'],r['mix']].append(r['window'])
        choice=max(choices,key=lambda k:np.mean(choices[k]))
        rows=[r for r in calibrated_results(n,data[n],logits,z,splits[n],'test') if (r['alpha'],r['mix'])==choice]
        encoding.OUT=dest
        encoding.write_csv(f'{n}_personal.csv',rows)
        report[n]=dict(alpha=choice[0],mix=choice[1],validation=float(np.mean(choices[choice])),
            test_window=float(np.mean([r['window'] for r in rows])),test_trial=float(np.mean([r['trial'] for r in rows])))
    (dest/'summary.json').write_text(json.dumps(dict(epoch=state['epoch'],tasks=report,
        protocol='Both source mappings; whole-recording validation and test; one-mapping personal calibration; opposite-mapping query.'),indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
