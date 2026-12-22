"""Continue joint training with the same personal ridge operation used at inference.

Only early windows enter gradients. Middle windows choose the checkpoint and
classifier; late-window scores are development results, not a new blind test.
"""
import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

import instrument_encoding as encoding
from joint_adaptation import caption_contrastive_loss, prepare_residual
from joint_four_train import DATA, DEVICE, MUSIC, NAMES, features
from joint_known_listeners import (DESTINATION, KnownListenerDecoder, calibrate,
                                  infer, native_features, time_split, split_attention_state)


def personal_ridge(support, labels, query, classes, alpha=.1):
    """Differentiable counterpart of probe_joint_calibration.classify (linear)."""
    mean=support.mean(0)
    centered=support-mean
    variance=centered.square().mean(0)
    scale=(variance+.1*variance.mean()+1e-8).sqrt()
    centered=centered/scale
    query=(query-mean)/scale
    size=centered.square().sum(1).mean().clamp_min(1e-8).sqrt()
    centered=centered/size
    query=query/size
    target=F.one_hot(labels,classes).to(centered)
    bias=target.mean(0)
    gram=centered@centered.T+alpha*torch.eye(len(support),device=support.device)
    return (query@centered.T)@torch.linalg.solve(gram,target-bias)+bias


def source_episode(d, train, rng):
    person=rng.choice(np.unique(d['person'][train]))
    own=train[d['person'][train]==person]
    boundary=(d['slot'][own].max()+1)*2//3
    early=own[d['slot'][own]<boundary]
    later=own[d['slot'][own]>=boundary]
    labels=rng.permutation(np.unique(d['label'][early]))
    support=np.concatenate([rng.choice(early[d['label'][early]==c],
        48//len(labels)+int(i<48%len(labels)),False) for i,c in enumerate(labels)])
    query=rng.choice(later,min(32,len(later)),False)
    assert not np.intersect1d(support,query).size
    assert np.isin(np.r_[support,query],train).all()
    return support,query


def validation(model,data,feat,splits):
    rows={}
    model.eval()
    for n in NAMES:
        _,z=infer(model,n,feat,np.arange(len(data[n]['label'])))
        predictions=[]
        for person in np.unique(data[n]['person']):
            early=splits[n][0][data[n]['person'][splits[n][0]]==person]
            held=splits[n][1][data[n]['person'][splits[n][1]]==person]
            y=data[n]['label']
            for draw in range(2):
                rng=np.random.default_rng(3127+draw)
                classes=rng.permutation(np.unique(y[early]))
                support=np.concatenate([rng.choice(early[y[early]==c],48//len(classes)+int(i<48%len(classes)),False)
                                        for i,c in enumerate(classes)])
                with torch.no_grad():
                    scores=personal_ridge(torch.as_tensor(z[support],device=DEVICE),
                        torch.as_tensor(y[support],device=DEVICE),torch.as_tensor(z[held],device=DEVICE),int(y.max())+1)
                pred=scores.argmax(1).cpu().numpy()
                predictions.append(np.mean([np.mean(pred[y[held]==c]==c) for c in np.unique(y[held])]))
        rows[n]=float(np.mean(predictions))
    return rows


@torch.no_grad()
def geometry_teacher(data,features,splits,targets,names):
    """Out-of-time predictions from a covariance classifier fitted entirely on early windows."""
    predictions={}
    for name in names:
        train=splits[name][0]
        d=data[name]
        cov=features[name][-1]
        labels=targets[name]
        classes=int(labels.max())+1
        result=torch.full((len(cov),classes),float('nan'),device=DEVICE)
        for person in np.unique(d['person'][train]):
            own=train[d['person'][train]==person]
            for slots in np.array_split(np.unique(d['slot'][own]),3):
                is_query=np.isin(d['slot'][own],slots)
                support,query=own[~is_query],own[is_query]
                scores=personal_ridge(cov[support],labels[support],cov[query],classes,alpha=.01)
                result[query]=scores
        assert torch.isfinite(result[train]).all()
        predictions[name]=result
    return predictions


def main(argv=None, *, destination=DESTINATION, prepare_native=native_features, training_only=False):
    DESTINATION=destination
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=18)
    parser.add_argument('--steps',type=int,default=40)
    parser.add_argument('--complete-spatial',action='store_true')
    parser.add_argument('--source-directory',type=Path)
    parser.add_argument('--source-personal',action='store_true')
    parser.add_argument('--separate-attention',action='store_true')
    parser.add_argument('--waveform',action='store_true')
    parser.add_argument('--native-distillation',type=float,default=0.)
    parser.add_argument('--native-geometry',action='store_true')
    parser.add_argument('--geometry-teacher',action='store_true')
    args=parser.parse_args(argv)
    torch.set_num_threads(2)
    # Full float32 makes the small ridge systems and contrastive logits reproducible.
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(8127)
    rng=np.random.default_rng(8127)
    source=(args.source_directory or DESTINATION/'native_pioneer_finite')/'model.pt'
    assert not args.source_personal or args.complete_spatial
    dest=DESTINATION/('source_personal' if args.source_personal else ('complete_spatial' if args.complete_spatial else 'personal_objective'))
    if args.separate_attention:
        dest=DESTINATION/('separate_attention_personal' if args.source_personal else 'separate_attention')
    if args.waveform:
        assert args.complete_spatial and args.separate_attention and not args.source_personal
        dest=DESTINATION/'waveform_temporal'
    if args.native_distillation:
        assert args.native_distillation>0 and not args.waveform and not args.source_personal
        dest=DESTINATION/f'native_retained_{args.native_distillation:g}'
    if args.native_geometry:
        assert args.complete_spatial and args.separate_attention
        assert not any((args.source_personal,args.waveform,args.native_distillation))
        dest=DESTINATION/('native_geometry_teacher' if args.geometry_teacher else 'native_geometry')
    elif args.geometry_teacher:
        parser.error('--geometry-teacher requires --native-geometry')
    assert source.parent.resolve()!=dest.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    state=torch.load(source,map_location=DEVICE,weights_only=True)
    data={}
    for n in NAMES:
        with np.load(DATA/f'{n}.npz') as a:
            data[n]={k:a[k] for k in a.files}
    splits={n:time_split(n,d) for n,d in data.items()}
    decoder=KnownListenerDecoder
    extra=dict(separate_attention=args.separate_attention)
    if args.complete_spatial:
        from complete_spatial_model import CompleteSpatialDecoder, prepare_full_features
        decoder=CompleteSpatialDecoder
    if args.source_personal:
        from source_personal_model import SourcePersonalDecoder
        decoder=SourcePersonalDecoder
        extra['listener_counts']={n:len(np.unique(d['person'])) for n,d in data.items()}
    if args.waveform:
        from waveform_temporal_model import WaveformTemporalDecoder, prepare_wave_features
        decoder=WaveformTemporalDecoder
    if args.native_geometry:
        from native_geometry_model import NativeGeometryDecoder, NATIVE_WIDTHS, prepare_native_geometry
        decoder=NativeGeometryDecoder
    model=decoder(state['model']['encoder.spatial_filters'],native=True,**extra).to(DEVICE)
    feat=features(model,data,splits)
    texts=prepare_residual(data,feat,splits,model)
    teachers=prepare_native(model,feat)
    initial=split_attention_state(state['model']) if args.separate_attention else state['model']
    incompatible=model.load_state_dict(initial,strict=not args.complete_spatial)
    if args.complete_spatial:
        assert not incompatible.unexpected_keys
        assert all(k.startswith('full_space') or (args.source_personal and k.startswith('listener_classifiers'))
                   or (args.waveform and k.startswith('wave_'))
                   or (args.native_geometry and k.startswith('native_geometry')) for k in incompatible.missing_keys)
        prepare_full_features(data,feat,splits,model)
    if args.waveform:
        prepare_wave_features(data,feat)
    if args.source_personal:
        model.initialize_listener_heads()
    if args.native_geometry:
        prepare_native_geometry(data,feat,splits,model)
        model.requires_grad_(False)
        model.native_geometry.requires_grad_(True)
    people={n:torch.as_tensor(np.searchsorted(np.unique(d['person']),d['person']),device=DEVICE) for n,d in data.items()}
    target={n:torch.as_tensor(d['label'],device=DEVICE) for n,d in data.items()}
    parameters=[parameter for parameter in model.parameters() if parameter.requires_grad]
    opt=torch.optim.AdamW(parameters,lr=.00035 if args.native_geometry else .00007,weight_decay=.01)
    training_names=tuple(NATIVE_WIDTHS) if args.native_geometry else NAMES
    covariance_teacher=geometry_teacher(data,feat,splits,target,training_names) if args.geometry_teacher else {}
    chosen_adapters={}
    history=[]
    best=-np.inf
    for epoch in range(args.epochs+1):
        losses=defaultdict(float)
        alignment=defaultdict(float)
        if epoch:
            if args.native_geometry:
                model.eval()
                model.native_geometry.train()
            else:
                model.train()
            for step in range(args.steps):
                opt.zero_grad(set_to_none=True)
                for n in training_names:
                    support,query=source_episode(data[n],splits[n][0],rng)
                    ids=np.r_[support,query]
                    logits,z=model(n,*[a[ids] for a in feat[n]])
                    scores=personal_ridge(z[:len(support)],target[n][support],z[len(support):],int(target[n].max())+1)
                    loss=F.cross_entropy(scores*5,target[n][query])+.2*F.cross_entropy(logits,target[n][ids])
                    if args.geometry_teacher:
                        teacher=covariance_teacher[n][query]
                        loss=loss+2*F.mse_loss(scores,teacher)
                    if args.source_personal:
                        loss=.5*loss+F.cross_entropy(model.listener_logits(n,z,people[n][ids]),target[n][ids])
                    if n in MUSIC and not args.native_geometry:
                        description=model.describe_wave(feat[n][0][ids],feat[n][-1][ids]) if args.waveform else model.describe(feat[n][0][ids])
                        loss=loss+.1*caption_contrastive_loss(description,texts[n][ids],target[n][ids])
                        if args.native_distillation:
                            aligned=model.encoder.task_output(model.encoder.encode_tokens(feat[n][0][ids]),'song')[2]
                            teacher_loss=(1-(aligned*teachers[n][ids]).sum(-1)).mean()
                            loss=loss+args.native_distillation*teacher_loss
                            alignment[n]+=teacher_loss.item()/args.steps
                        if args.waveform:
                            # Audio is a training target only for the EEG-only description path.
                            audio=feat[n][3][ids,target[n][ids]]
                            loss=loss+.1*(1-(description*audio).sum(-1)).mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Nonfinite personal objective {n}')
                    (loss*(.125 if n in ('NH','CI') else .25)).backward()
                    losses[n]+=loss.item()/args.steps
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                opt.step()
        values=validation(model,data,feat,splits)
        criterion=np.mean([values['nmedt'],values['musin'],values['dtu'],(values['NH']+values['CI'])/2])
        history.append(dict(epoch=epoch,loss=dict(losses),native_teacher_loss=dict(alignment),validation=values))
        payload=dict(model=model.state_dict(),epoch=epoch,native_pioneer=True,
            complete_spatial=args.complete_spatial,source_personal=args.source_personal,
            separate_attention=args.separate_attention,waveform_temporal=args.waveform,
            native_distillation=args.native_distillation,
            native_geometry=args.native_geometry,
            listener_counts=extra.get('listener_counts'),objective='personal_ridge')
        if criterion>best:
            best=criterion
            torch.save(payload,dest/'model.pt')
        if args.geometry_teacher:
            for name in training_names:
                if name not in chosen_adapters or values[name]>chosen_adapters[name]['validation']:
                    chosen_adapters[name]=dict(epoch=epoch,validation=values[name],
                                               weights=deepcopy(model.native_geometry[name].state_dict()))
        if epoch==args.epochs:
            torch.save(dict(payload,selection='Final epoch, retained for diagnostics; not selected for test evaluation.'),dest/'last.pt')
        (dest/'history.json').write_text(json.dumps(history,indent=2,allow_nan=False))
        print('personal epoch',epoch,values,flush=True)
    if args.geometry_teacher:
        # These adapters share no trainable parameters. Select each epoch using
        # its own dataset's middle windows, then write one combined checkpoint.
        for name,adapter in chosen_adapters.items():
            model.native_geometry[name].load_state_dict(adapter['weights'])
        torch.save(dict(payload,model=model.state_dict(),
                        adapter_epochs={name:adapter['epoch'] for name,adapter in chosen_adapters.items()}),dest/'model.pt')
    if training_only:
        return
    state=torch.load(dest/'model.pt',map_location=DEVICE,weights_only=True)
    model.load_state_dict(state['model'])
    model.eval().requires_grad_(False)
    report={}
    for n in NAMES:
        logits,z=infer(model,n,feat,np.arange(len(data[n]['label'])))
        choices=defaultdict(list)
        for r in calibrate(n,data[n],logits,z,splits[n],'validation'):
            choices[r['alpha'],r['mix']].append(r['window'])
        chosen=max(choices,key=lambda k:np.mean(choices[k]))
        result=[r for r in calibrate(n,data[n],logits,z,splits[n],'test') if (r['alpha'],r['mix'])==chosen]
        encoding.OUT=dest
        encoding.write_csv(f'{n}_personal.csv',result)
        report[n]=dict(alpha=chosen[0],mix=chosen[1],validation=float(np.mean(choices[chosen])),
            test_window=float(np.mean([r['window'] for r in result])),test_trial=float(np.mean([r['trial'] for r in result])))
    (dest/'summary.json').write_text(json.dumps(dict(epoch=state['epoch'],tasks=report,
        adapter_epochs=state.get('adapter_epochs'),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        protocol='All listeners early windows in joint training; 48 early windows in personal classifier; middle validation; late development test.'),indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
