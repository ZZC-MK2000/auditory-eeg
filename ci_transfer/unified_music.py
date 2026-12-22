"""Single-stream music heads. Candidate comparisons never use the query clip ID as input."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from scipy import signal

from attention_data import CHANNELS, bandpass
from evaluate import REPO, DEVICE, MusicCaptionEncoder, montage, _make_interpolation_matrix
from instrument_attacks import attacks
from instrument_encoding import AttentionHypotheses, LAGS, Structure, write_csv
from train_music_caption_alignment import make_splits
from eval_nmedt_trial_baselines import log_bandpower
from unified_benchmark import OUT, TMP, spatial, weights


def locate(name):
    run = REPO/f'results/music_caption_pilot/{name}_5s_block_moe_audio_3seed'
    config = json.loads((run/'summary.json').read_text())
    cache = REPO / config['configuration']['cache']
    raw = (cache/'manifest.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == config['manifest_sha256']
    if name=='musin' and os.environ.get('AUDITORY_EEG_MUSIN_FULL')=='1':
        cache=TMP/'full_musin'/'music_caption'
        extended=(cache/'manifest.json').read_bytes()
        metadata=json.loads(extended)
        assert metadata['original_manifest_sha256']==hashlib.sha256(raw).hexdigest()
        assert len(metadata['subjects'])==20
        return run,cache,metadata
    return run, cache, json.loads(raw)


def acoustic_bank(manifest, dataset=REPO/'raw/dataset'):
    if manifest["dataset"] == "NMED-T" and not os.getenv("REBUILD_REFERENCE_FLUX"):
        audio = np.load(REPO/"protocol/nmedt/flux.npy")
        lagged = audio[:,:,np.arange(12,113)[:,None]-LAGS].transpose(0,2,3,1)
        lagged = lagged.reshape(len(audio),101,-1)
        return lagged-lagged.mean(1,keepdims=True)
    songs = {}
    windows = []
    for clip in manifest['clips']:
        song = clip['song']
        if song not in songs:
            if manifest['dataset']=='NMED-T':
                mapping = json.loads((dataset/'NMED-T/song_mapping.json').read_text(encoding='utf8'))
                path = dataset/'NMED-T/Music'/mapping[str(song-21)]['file']
            else:
                path = Path(os.environ['MUSIN_SONGS'])/f'{song}.esh.wav'
            songs[song] = attacks(path,None)[4:]
        start = int(25*clip['start_s'])
        windows.append(songs[song][:,start:start+125])
    audio = np.array(windows,dtype='f4')
    lagged = audio[:,:,np.arange(12,113)[:,None]-LAGS].transpose(0,2,3,1)
    lagged = lagged.reshape(len(audio),101,-1)
    return lagged-lagged.mean(1,keepdims=True)


def scalp_features(eeg, manifest):
    egi = montage('GSN-HydroCel-128')
    standard = montage('standard_1005')
    order = manifest.get('electrode_order',[f'E{j}' for j in range(1,129)])
    mapping = _make_interpolation_matrix(np.array([egi[k] for k in order]),
                                          np.array([standard[k] for k in CHANNELS])).astype('f4')
    features, slow = [], []
    for start in range(0,len(eeg),96):
        x = mapping @ eeg[start:start+96]
        features.append(spatial(x,200,0,5))
        wave = bandpass(signal.resample_poly(x,1,8,axis=-1),25,(1,4))
        wave -= wave.mean(1,keepdims=True)
        wave /= np.maximum(wave.std((1,2),keepdims=True),1e-6)
        slow.append(wave[:,:,12:113].transpose(0,2,1).astype('f4'))
    return np.concatenate(features),np.concatenate(slow)


def temporal(eeg,bank,clip,train):
    # Single stimulus: the common forward-response block alone is identifiable.
    x = bank[clip[train]].reshape(-1,bank.shape[-1])
    y = eeg[train].reshape(-1,19)
    from types import SimpleNamespace
    spec = SimpleNamespace(n_common=x.shape[1], structure=Structure())
    w,_,p = AttentionHypotheses.fit(spec,(x.T@x/len(x),x.T@y/len(x),y.T@y/len(x)))
    expected = bank @ w
    norm = np.sqrt(np.maximum(((expected@p)*expected).sum((1,2)),1e-8))
    templates = ((expected @ p)/norm[:,None,None]).reshape(len(bank),-1).astype('f4')
    aligned = eeg.reshape(len(eeg),-1) @ templates.T
    shifted = np.roll(eeg,50,axis=1).reshape(len(eeg),-1) @ templates.T
    return aligned, shifted


@torch.inference_mode()
def pioneer(eeg,checkpoint,project=None):
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    model = MusicCaptionEncoder(state['state_dict']['spatial_filters'],**state['model'])
    model.load_state_dict(state['state_dict'])
    model.to(DEVICE).eval()
    parts = []
    for start in range(0,len(eeg),64):
        wave = torch.from_numpy(eeg[start:start+64].copy()).to(DEVICE)
        if project is not None:
            wave = project @ wave
        f = model.band_features(wave)
        outputs = model.forward_tasks(f,('song','caption'))
        parts.append(torch.cat([outputs[k][2] for k in ('song','caption')],dim=1).cpu().numpy())
    return np.concatenate(parts)


def ridge(x,y,train,queries):
    def tensor(a):
        return torch.as_tensor(a,device=DEVICE,dtype=torch.float32)
    ref = tensor(x[train])
    mu = ref.mean(0)
    var = ref.var(0,unbiased=False)
    scale = var.clamp(min=.05*var.mean()+1e-8).sqrt()
    a = (ref-mu)/scale
    b = tensor(y[train])
    ym = b.mean(0)
    if len(a)<a.shape[1]:
        gram = a @ a.T
        gram.diagonal().add_(.5*len(a))
        w = a.T @ torch.linalg.solve(gram,b-ym)
    else:
        gram = a.T @ a
        gram.diagonal().add_(.5*len(a))
        w = torch.linalg.solve(gram,a.T@(b-ym))
    return [(((tensor(q)-mu)/scale) @ w + ym).cpu().numpy() for q in queries]


def pair_scores(scores, clips, songs, descriptions=None, within=True):
    candidates = np.unique(clips)
    matrix = scores[:,candidates]
    valid = songs[clips,None] == songs[candidates]
    if not within:
        valid = ~valid
    valid &= clips[:,None]!=candidates
    if descriptions is not None:
        valid &= descriptions[clips,None]!=descriptions[candidates]
    delta = scores[np.arange(len(clips)),clips,None]-matrix
    return delta, valid


def credit(delta):
    return (delta>1e-7)+.5*(np.abs(delta)<=1e-7)


def top1(x,truth):
    best = x==x.max(-1,keepdims=True)
    return best[np.arange(len(x)),truth]/best.sum(-1)


def generalization(name, manifest, eeg, slow, bank, space, person, clip, label, truth):
    # A checkpoint fitted on the other corpus keeps both holdouts clean.
    other = 'musin' if name=='nmedt' else 'nmedt'
    checkpoint,_,destination = locate(other)
    egi = montage('GSN-HydroCel-128')
    default = [f'E{k}' for k in range(1,129)]
    source = manifest.get('electrode_order',default)
    target = destination.get('electrode_order',default)
    matrix = _make_interpolation_matrix(np.array([egi[k] for k in source]),np.array([egi[k] for k in target]))
    for i,k in enumerate(target):
        if k in source:
            matrix[i] = np.eye(len(source))[source.index(k)]
    semantic = pioneer(eeg,checkpoint/'regional_csp_s0.pt',torch.as_tensor(matrix,device=DEVICE,dtype=torch.float32))
    result = []
    for protocol,groups in [('listener',person),('song',label)]:
        for fold in range(5):
            test = np.flatnonzero(groups%5==fold)
            val = np.flatnonzero(groups%5==(fold+1)%5)
            train = np.setdiff1d(np.arange(len(eeg)),np.r_[val,test])
            query = np.r_[val,test]
            count = label.max()+1
            y = np.column_stack((truth,np.eye(count)[label]))
            real,_ = temporal(slow,bank,clip,train)
            features = (real[:,np.unique(clip[train])],space,semantic)
            scores = np.stack([ridge(x,y,train,[x[query]])[0] for x in features],axis=-1)
            v,z = scores[:len(val)],scores[len(val):]
            tags,group = np.unique(np.column_stack((person[test],label[test])),axis=0,return_inverse=True)
            def save(arm,metric,values):
                for (subject,song),value in zip(tags,values):
                    result.append(dict(dataset=name,split=protocol,fold=fold,person=manifest['subjects'][subject],
                                       song=int(song),variant=arm,metric=metric,value=value))
            def pooled(x):
                return np.stack([x[group==j].mean(0) for j in range(len(tags))])
            for arm,w in weights(v[:,:5]*truth[val,:,None]).items():
                save(arm,'attributes',pooled(credit((z[:,:5]@w)*truth[test]).mean(1)))
            save('constant','attributes',pooled(credit(truth[train].mean(0)*truth[test]).mean(1)))
            if protocol=='listener':
                margin = v[np.arange(len(val)),label[val]+5,None,:]-v[:,5:]
                for arm,w in weights(margin).items():
                    s = z[:,5:]@w
                    save(arm,'song_window',pooled(top1(s,label[test])))
                    save(arm,'song_trial',top1(pooled(s),tags[:,1]))
        print(name,protocol,'holdout completed',flush=True)
    write_csv(name+'_generalization.csv',result)


def run(name):
    run_dir,cache,manifest = locate(name)
    trial_dir = TMP/name
    if not (trial_dir/'regional_csp_s0.pt').exists():
        subprocess.run([sys.executable,str(REPO/'code/auditory_encoder/train_music_caption_alignment.py'),
                        '--cache',str(cache),'--out',str(trial_dir),'--split','trial','--tasks','both',
                        '--architecture','moe','--song-target','audio','--arms','regional_csp',
                        '--rank-loss','correlation','--batch','96','--seeds','0'],check=True)
    config = json.loads((trial_dir/'summary.json').read_text())
    assert config['configuration']['split']=='trial'
    assert config['manifest_sha256']==hashlib.sha256((cache/'manifest.json').read_bytes()).hexdigest()
    targets = np.load(cache/'targets.npz')
    rows = targets['rows']
    person,clip = rows[:,0],rows[:,1]
    songs = np.array([c['song'] for c in manifest['clips']])
    desc = np.unique([' '.join(c['caption'].lower().split()) for c in manifest['clips']],return_inverse=True)[1]
    label = np.searchsorted(np.unique(songs),songs[clip])
    count = len(np.unique(songs))
    attrs = np.load(cache/'attributes.npz')
    truth = attrs['labels'][clip].astype(float)*2-1
    text = targets['text']
    audio = np.load(cache/'audio.npy')
    y = np.column_stack((np.eye(count)[label],truth,text[clip],audio[clip]))
    eeg = np.load(cache/'eeg.npy',mmap_mode='r')
    bank = acoustic_bank(manifest)
    space,slow = scalp_features(eeg,manifest)
    generalization(name,manifest,eeg,slow,bank,space,person,clip,label,truth)
    power = np.concatenate([log_bandpower(eeg[k:k+64]) for k in range(0,len(eeg),64)])
    report, gates = [], []
    for split in ('block','trial'):
        indices = make_splits(manifest,rows,songs,split)
        train,val,test = (indices[k] for k in ('train','val','test_'+split))
        assert len(set(np.r_[train,val,test]))==len(eeg)
        if split=='trial':
            assert not set(zip(person[train],label[train])) & set(zip(person[test],label[test]))
        model_dir = run_dir if split=='block' else TMP/name
        semantic = pioneer(eeg,model_dir/'regional_csp_s0.pt')
        query = np.r_[val,test]
        v = slice(None,len(val))
        t = slice(len(val),None)
        pred = np.empty((len(query),y.shape[1],5),dtype='f4')
        match = np.empty((len(query),len(songs),2),dtype='f4')
        # In trial holdout the person's training set omits the test songs, so fit a pooled head.
        for sid in (np.unique(person) if split=='block' else [None]):
            tr = train if sid is None else train[person[train]==sid]
            sel = np.arange(len(query)) if sid is None else np.flatnonzero(person[query]==sid)
            q = query[sel]
            ids = np.r_[tr,q]
            real,null = temporal(slow[ids],bank,clip[ids],np.arange(len(tr)))
            match[sel,:,0],match[sel,:,1] = real[len(tr):],null[len(tr):]
            known = np.unique(clip[tr])
            a,b = ridge(real[:,known],y[ids],np.arange(len(tr)),[z[len(tr):,known] for z in (real,null)])
            pred[sel,:,0],pred[sel,:,3] = a,b
            for j,x in ((1,space),(2,semantic),(4,power)):
                pred[sel,:,j] = ridge(x,y,tr,[x[q]])[0]

        def add(arm,metric,values,people=person[test]):
            for sid in np.unique(people):
                scores = values[people==sid]
                scores = scores[np.isfinite(scores)]
                if len(scores):
                    report.append(dict(dataset=name,split=split,person=manifest['subjects'][sid],
                                       variant=arm,metric=metric,n=len(scores),value=scores.mean()))

        def fused(x,margin,task):
            for arm,w in weights(margin).items():
                gates.append(dict(split=split,task=task,variant=arm,temporal=w[0],spatial=w[1],pioneer=w[2]))
                yield arm,x[t,:,:3]@w
                if arm in ('hybrid_pioneer','acoustic_only'):
                    yield arm+'_shifted',x[t][:,:,[3,1,2]]@w
            yield 'bandpower',x[t,:,4]

        z = pred[:,:count]
        margins = z[v][np.arange(len(val)),label[val],None,:3]-z[v,:,:3]
        tags,group = np.unique(np.column_stack((person[test],label[test])),axis=0,return_inverse=True)
        def pooled(a):
            return np.stack([a[group==k].mean(0) for k in range(len(tags))])
        for arm,s in fused(z,margins,'song'):
            add(arm,'song_window',top1(s,label[test]))
            add(arm,'song_trial',top1(pooled(s),tags[:,1]),tags[:,0])

        z = pred[:,count:count+5]
        saved = {}
        for arm,s in fused(z,z[v,:,:3]*truth[val,:,None],'attributes'):
            saved[arm] = s
            acc = credit(s*truth[test])
            add(arm,'attributes',acc.mean(1))
            for j,key in enumerate(attrs['names']):
                add(arm,key,acc[:,j])
            tt = np.where(pooled(truth[test])>=0,1,-1)
            add(arm,'trial_attributes',credit(pooled(s)*tt).mean(1),tags[:,0])
            add(arm,'trial_at_least_three',(credit(pooled(s)*tt).sum(1)>=3),tags[:,0])
        np.savez_compressed(TMP/f'{name}_{split}_attributes.npz',test=test,**saved)
        add('constant','attributes',credit(truth[train].mean(0)*truth[test]).mean(1))
        for mode,target,offset in [('caption',text,count+5),('audio',audio,count+5+512)]:
            z = pred[:,offset:offset+512]
            scores = np.stack([z[:,:,j]@target.T for j in range(5)],axis=-1)
            if mode=='audio':
                scores[:,:,0],scores[:,:,3] = match[:,:,0],match[:,:,1]
            for within in (True,False):
                desc_id = desc if mode=='caption' else None
                delta,mask = pair_scores(scores[v,:,:3],clip[val],songs,desc_id,within)
                margins = delta[mask]
                if not len(margins):
                    raise ValueError('Empty validation candidate set')
                for arm,s in fused(scores,margins,mode+('_same' if within else '_cross')):
                    diff,valid = pair_scores(s,clip[test],songs,desc_id,within)
                    acc = (credit(diff)*valid).sum(1)/np.maximum(valid.sum(1),1)
                    acc[~valid.any(1)] = np.nan
                    add(arm,mode+('_same' if within else '_cross'),acc)
                    if mode=='audio':
                        candidates = np.unique(clip[test])
                        if within:
                            allowed = songs[clip[test],None]==songs[candidates]
                            restrict = np.where(allowed,s[:,candidates],-np.inf)
                            add(arm,'audio_same_top1',top1(restrict,np.searchsorted(candidates,clip[test])))
                        else:
                            add(arm,'audio_catalog_top1',top1(s[:,candidates],np.searchsorted(candidates,clip[test])))
                            # An offline task: one complete ordered sequence per query.
                            # Compare every song at the same relative slot, never restrict to the true song.
                            panel = np.stack([candidates[songs[candidates]==j] for j in np.unique(songs)])
                            totals = []
                            for j in range(len(tags)):
                                ids = np.flatnonzero(group==j)
                                ids = ids[np.argsort(clip[test[ids]])]
                                assert len(ids)==panel.shape[1]
                                totals.append(s[ids[None,:],panel].mean(1))
                            add(arm,'audio_ordered_song_trial',top1(np.array(totals),tags[:,1]),tags[:,0])
        write_csv(name+'_listeners.csv',report)
        write_csv(name+'_gates.csv',gates)
        print(name,split,'completed',flush=True)
