"""Select personal readouts on middle windows of one frozen joint model."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

import instrument_encoding as encoding
from joint_known_listeners import DESTINATION, KnownListenerDecoder, normalize_listeners, checkpoint_splits, native_features
from joint_adaptation import prepare_residual
from joint_four_train import DATA, DEVICE, MUSIC, NAMES, features
from probe_joint_calibration import classify


def extract(model,name,feat,grouped=False):
    representations=defaultdict(list)
    with torch.no_grad():
        for start in range(0,len(feat[name][0]),128):
            inputs=[a[start:start+128] for a in feat[name]]
            _,z=model(name,*inputs)
            band,space,time,audio,route=inputs[:5]
            token=model.encoder.encode_tokens(band).flatten(1)
            if name in MUSIC:
                spectral=torch.cat((band.flatten(1),inputs[5]),dim=1)
                rawtime=time.flatten(1)
                representations['spectral'].append(spectral.cpu().numpy())
                representations['spectral_token'].append(torch.cat((spectral,token),dim=1).cpu().numpy())
                rich=torch.cat((spectral,token,space,rawtime,z),dim=1)
            else:
                spectral=band.flatten(1)
                space=space*route[:,None]
                rawtime=torch.cat((time[:,1]-time[:,0],time[:,1]+time[:,0]),dim=1)
                rich=torch.cat((spectral,token,space,rawtime,z),dim=1)
            spatial=space
            if getattr(model,'complete_spatial',False):
                full=inputs[6] if name in MUSIC else inputs[5]*route[:,None]
                representations['complete_spatial'].append(full.cpu().numpy())
                rich=torch.cat((rich,full),dim=1)
                spatial=torch.cat((spatial,full),dim=1)
            if getattr(model,'waveform_temporal',False):
                wave=model.encode_wave(inputs[-1])
                representations['waveform'].append(wave.cpu().numpy())
                rich=torch.cat((rich,wave),dim=1)
                rawtime=torch.cat((rawtime,wave),dim=1)
            representations['all_branches'].append(rich.cpu().numpy())
            representations['learned'].append(z.cpu().numpy())
            if grouped:
                for key,block in zip(('spectrum','token','spatial','timing','embedding'),
                                     (spectral,token,spatial,rawtime,z)):
                    representations[key].append(block.cpu().numpy())
    return {k:np.concatenate(v).astype('float64') for k,v in representations.items()}


def scores(prediction,truth,trial):
    window=float(np.mean([np.mean(prediction.argmax(1)[truth==c]==c) for c in np.unique(truth)]))
    recording=float(np.mean([prediction[trial==t].mean(0).argmax()==truth[trial==t][0] for t in np.unique(trial)]))
    return window,recording


def classify_grid(support,labels,query,classes,bandwidths,alphas=(.01,.1,1.,10.)):
    """Reuse a support kernel for all ridge penalties without changing the search."""
    mean=support.mean(0)
    variance=support.var(0)
    scale=np.sqrt(variance+.1*variance.mean()+1e-8)
    x=(support-mean)/scale
    q=(query-mean)/scale
    size=max(float(np.mean(np.sum(x*x,axis=1))),1e-8)**.5
    x,q=x/size,q/size
    target=np.eye(classes)[labels]
    bias=target.mean(0)
    linear=x@x.T
    cross=q@x.T
    distance=cdist(x,x,'sqeuclidean') if any(bandwidths) else None
    qdistance=cdist(q,x,'sqeuclidean') if any(bandwidths) else None
    for bandwidth in bandwidths:
        gram=np.exp(-distance/bandwidth) if bandwidth else linear
        query_kernel=np.exp(-qdistance/bandwidth) if bandwidth else cross
        eigen,basis=eigh(gram,check_finite=False)
        left=query_kernel@basis
        right=basis.T@(target-bias)
        for alpha in alphas:
            yield bandwidth,alpha,left@(right/(eigen[:,None]+alpha))+bias


BLOCKS=('spectrum','token','spatial','timing','embedding')
MIXTURES={
    'equal_branches': (1,1,2,2,2),
    'embedding_emphasis': (1,1,1,1,8),
    'spatial_emphasis': (1,1,8,1,2),
    'spectrum_emphasis': (4,4,1,1,2),
    'timing_emphasis': (1,1,1,8,2),
    'embedding_spatial': (0,0,1,0,1),
}


def balanced_grid(features,support,labels,query,classes,mixtures,bandwidths,alphas):
    """Give each feature block a unit mean training-kernel diagonal."""
    kernels={}
    for name in BLOCKS:
        train=features[name][support]
        test=features[name][query]
        mean=train.mean(0)
        var=train.var(0)
        scale=np.sqrt(var+.1*var.mean()+1e-8)
        train,test=(train-mean)/scale,(test-mean)/scale
        energy=max(float(np.sum(train**2,axis=1).mean()),1e-8)
        kernels[name]=(train@train.T/energy,test@train.T/energy,np.sum(test**2,axis=1)/energy)
    target=np.eye(classes)[labels]
    bias=target.mean(0)
    for mixture in mixtures:
        weights=np.asarray(MIXTURES[mixture],dtype=float)
        weights/=weights.sum()
        gram,cross,query_energy=(sum(weight*kernels[name][index] for name,weight in zip(BLOCKS,weights) if weight)
                                 for index in range(3))
        diagonal=gram.diagonal()
        for bandwidth in bandwidths:
            if bandwidth:
                distance=np.maximum(diagonal[:,None]+diagonal[None,:]-2*gram,0.)
                cross_distance=np.maximum(query_energy[:,None]+diagonal[None,:]-2*cross,0.)
                matrix=np.exp(-distance/bandwidth)
                query_kernel=np.exp(-cross_distance/bandwidth)
            else:
                matrix,query_kernel=gram,cross
            eigen,basis=eigh(matrix,check_finite=False)
            left=query_kernel@basis
            right=basis.T@(target-bias)
            for alpha in alphas:
                yield mixture,bandwidth,alpha,left@(right/(eigen[:,None]+alpha))+bias


def aligned_duet_covariance(name,data):
    """Align full log covariances by permuting channels for the reversed mapping."""
    from attention_data import CHANNELS
    from instrument_spatial import BROAD,MIRROR
    from probe_full_spatial import prepare

    order=np.arange(len(CHANNELS))
    for left,right in MIRROR:
        i,j=CHANNELS.index(left),CHANNELS.index(right)
        order[i],order[j]=j,i
    row,col=np.triu_indices(len(order))
    lookup=np.zeros((len(order),len(order)),dtype=int)
    lookup[row,col]=lookup[col,row]=np.arange(len(row))
    mirrored=lookup[order[row],order[col]]
    assert np.array_equal(mirrored[mirrored],np.arange(len(mirrored)))
    full=prepare(name,data).astype('float64').reshape(-1,len(BROAD),len(mirrored))
    flipped=data['route']==-1
    full[flipped]=full[flipped][:,:,mirrored]
    return full.reshape(len(full),-1)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--subject-normalize',action='store_true')
    parser.add_argument('--native-pioneer',action='store_true')
    parser.add_argument('--nonlinear',action='store_true')
    parser.add_argument('--checkpoint-directory',type=Path)
    parser.add_argument('--datasets',nargs='+',choices=NAMES,default=list(NAMES))
    parser.add_argument('--pooled-selection',action='store_true')
    parser.add_argument('--balanced-blocks',action='store_true')
    parser.add_argument('--native-spatial',action='store_true')
    parser.add_argument('--aligned-duet-spatial',action='store_true')
    args=parser.parse_args()
    destination=DESTINATION/'subject_normalized' if args.subject_normalize else DESTINATION
    if args.native_pioneer:
        assert not args.subject_normalize
        destination=DESTINATION/'native_pioneer_finite'
    if args.checkpoint_directory:
        destination=args.checkpoint_directory
    torch.set_num_threads(2)
    state=torch.load(destination/'model.pt',map_location=DEVICE,weights_only=True)
    assert bool(state.get('native_pioneer',False))==args.native_pioneer
    data={}
    # Attention bands use statistics pooled across all training datasets before
    # the native music inputs replace the common-montage bands.
    for name in NAMES:
        with np.load(DATA/f'{name}.npz') as f:
            data[name]={k:f[k] for k in f.files}
    splits=checkpoint_splits(state,data)
    decoder=KnownListenerDecoder
    extra=dict(separate_attention=state.get('separate_attention',False))
    if state.get('complete_spatial',False):
        from complete_spatial_model import CompleteSpatialDecoder, prepare_full_features
        decoder=CompleteSpatialDecoder
    if state.get('source_personal',False):
        from source_personal_model import SourcePersonalDecoder
        decoder=SourcePersonalDecoder
        extra['listener_counts']=state['listener_counts']
    if state.get('waveform_temporal',False):
        from waveform_temporal_model import WaveformTemporalDecoder, prepare_wave_features
        decoder=WaveformTemporalDecoder
    if state.get('native_geometry',False):
        from native_geometry_model import NativeGeometryDecoder, prepare_native_geometry
        decoder=NativeGeometryDecoder
    model=decoder(state['model']['encoder.spatial_filters'],native=args.native_pioneer,**extra).to(DEVICE)
    feature_data=data
    if state.get('canonical_ear',False):
        from joint_cross_ear_training import canonical_ear_data
        feature_data=canonical_ear_data(data)
    feat=features(model,feature_data,splits)
    prepare_residual(data,feat,splits,model)
    if args.native_pioneer:
        native_features(model,feat)
    if state.get('complete_spatial',False):
        prepare_full_features(data,feat,splits,model)
    if state.get('waveform_temporal',False):
        prepare_wave_features(data,feat)
    if state.get('native_geometry',False):
        prepare_native_geometry(data,feat,splits,model)
    if args.subject_normalize:
        normalize_listeners(data,feat,splits,model,destination/'readout_preprocessing')
    model.load_state_dict(state['model'])
    model.eval().requires_grad_(False)
    rows=[]
    summary={}
    for name in args.datasets:
        d=data[name]
        x=extract(model,name,feat,grouped=args.balanced_blocks)
        if args.native_spatial and name in (*MUSIC,'dtu'):
            from probe_native_spatial import prepare
            native=prepare(name,d)['native_csp' if name in MUSIC else 'native_full']
            if args.balanced_blocks:
                x['spatial']=np.column_stack((x['spatial'],native))
            else:
                x['native_covariance']=native
                x['native_spatial_fusion']=np.column_stack((x['all_branches'],native))
        if args.aligned_duet_spatial and name in ('NH','CI'):
            aligned=aligned_duet_covariance(name,d)
            if args.balanced_blocks:
                x['spatial']=np.column_stack((x['spatial'],aligned))
            else:
                x['aligned_covariance']=aligned
                x['aligned_spatial_fusion']=np.column_stack((x['learned'],aligned))
        train,valid,test=splits[name]
        y=d['label']
        cases=[]
        pooled=defaultdict(list)
        directions=(0,1) if state.get('duet_both_sides',False) and name in ('NH','CI') else (-1,)
        for p,half in ((p,h) for p in np.unique(d['person']) for h in directions):
            early=train[d['person'][train]==p]
            validation=valid[d['person'][valid]==p]
            query=test[d['person'][test]==p]
            if half!=-1:
                early=early[d['trial'][early]//8==half]
                validation=validation[d['trial'][validation]//8!=half]
                query=query[d['trial'][query]//8!=half]
                assert not set(d['trial'][early])&set(d['trial'][query])
            for draw in [-1,*range(10)]:
                if draw==-1:
                    support=early
                else:
                    rng=np.random.default_rng(3127+draw)
                    labels=rng.permutation(np.unique(y[early]))
                    support=np.concatenate([rng.choice(early[y[early]==c],48//len(labels)+int(i<48%len(labels)),False)
                                            for i,c in enumerate(labels)])
                best=None
                local={}
                bandwidths=(0.,.5,2.) if args.nonlinear else (0.,)
                if args.balanced_blocks:
                    grid=balanced_grid(x,support,y[support],validation,int(y.max())+1,MIXTURES,bandwidths,(.01,.1,1.,10.))
                else:
                    grid=((kind,bandwidth,alpha,prediction) for kind,values in x.items()
                          for bandwidth,alpha,prediction in classify_grid(values[support],y[support],values[validation],
                                                                          int(y.max())+1,bandwidths))
                for kind,bandwidth,alpha,probability in grid:
                    performance=scores(probability,y[validation],d['trial'][validation])
                    local[kind,alpha,bandwidth]=performance
                    pooled[draw==-1,kind,alpha,bandwidth].append(performance)
                    if best is None or performance>best[0]:
                        best=(performance,kind,alpha,bandwidth)
                cases.append((p,half,draw,support,validation,query,best,local))
        pooled_choices={full:max((key for key in pooled if key[0]==full),
            key=lambda k:tuple(np.mean(pooled[k],axis=0))) for full in (False,True)}
        for p,half,draw,support,validation,query,best,local in cases:
            performance,kind,alpha,bandwidth=best
            if args.pooled_selection:
                _,kind,alpha,bandwidth=pooled_choices[draw==-1]
                performance=local[kind,alpha,bandwidth]
            if args.balanced_blocks:
                _,_,_,prediction=next(balanced_grid(x,support,y[support],query,int(y.max())+1,(kind,),(bandwidth,),(alpha,)))
            else:
                prediction=classify(x[kind][support],y[support],x[kind][query],int(y.max())+1,True,bandwidth,alpha)
            window,trial=scores(prediction,y[query],d['trial'][query])
            rows.append(dict(dataset=name,person=p,draw=draw,cal_windows=len(support),
                             source_half=half,
                             calibration_rows=hashlib.sha256(support.astype('<i8').tobytes()).hexdigest(),
                             query_rows=hashlib.sha256(query.astype('<i8').tobytes()).hexdigest(),
                             validation_windows=len(validation),kind=kind,alpha=alpha,bandwidth=bandwidth,
                             validation=performance[0],window=window,trial=trial))
        for budget,full in (('four_minute',False),('full_early',True)):
            selected=[r for r in rows if r['dataset']==name and (r['draw']==-1)==full]
            summary[name+'_'+budget]={metric:float(np.mean([r[metric] for r in selected]))
                                      for metric in ('validation','window','trial','cal_windows','validation_windows')}
        print(name,{k:v for k,v in summary.items() if k.startswith(name)},flush=True)
        encoding.OUT=destination
        prefix='nonlinear' if args.nonlinear else 'rich'
        if args.pooled_selection:
            prefix='pooled_'+prefix
        if args.balanced_blocks:
            prefix='balanced_'+prefix
        if args.native_spatial:
            prefix='native_spatial_'+prefix
        if args.aligned_duet_spatial:
            prefix='aligned_duet_'+prefix
        encoding.write_csv(f'{prefix}_readouts.csv',rows)
        (destination/f'{prefix}_summary.json').write_text(json.dumps(
            dict(epoch=state['epoch'],note='Validation labels additionally select the readout.',
                 checkpoint_sha256=hashlib.sha256((destination/'model.pt').read_bytes()).hexdigest(),
                 block_weights=MIXTURES if args.balanced_blocks else None,
                 selection='Pooled over all listeners per dataset and budget.' if args.pooled_selection else 'Per listener and draw.',tasks=summary),indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
