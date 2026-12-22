"""Frozen feature interventions for the four-dataset paper model."""
from argparse import Namespace
from collections import defaultdict
from itertools import combinations

import numpy as np
import torch
from scipy import signal
from threadpoolctl import threadpool_limits

from attention_data import CHANNELS, bandpass, scalp_map
from instrument_attacks import prepare as flux_bank
from instrument_encoding import LAGS
from instrument_spatial import BROAD, FULL, cov_features
from joint_four_train import MUSIC, NAMES, DEVICE, tensor
from known_listener_rich_readout import extract
from personal_readout_v2 import load_model
from unified_benchmark import spatial
from unified_personal_attention import MUSIC_STARTS
from p0_bart import MODEL, TMP, sha

ARMS = [''.join(c) for n in (1,2,3) for c in combinations('PTS',n)]


def tracking(raw,trial,slot,shift=0,speech=None):
    # Keep the EEG fixed. Advance BOTH stems in physical time (including
    # the last 5 s of each minute), never across trials or across listeners.
    flux=flux_bank()[:,:,4:] if speech is None else speech
    starts=((MUSIC_STARTS[slot] if speech is None else 2+5*slot)+shift)*25
    assert min(starts)>=0 and max(starts)+125<=flux.shape[-1]
    result=[]
    for i in range(0,len(raw),64):
        idx=slice(i,i+64)
        times=starts[idx,None,None]+np.arange(12,113)[None,:,None]-LAGS
        lag=flux.transpose(0,3,1,2)[trial[idx,None,None],times].transpose(0,3,1,2,4)
        lag=lag.reshape(len(times),2,101,36)
        lag-=lag.mean(2,keepdims=True)
        slow=bandpass(signal.resample_poly(raw[idx],1,4,axis=-1),25,(1,4))[:,:,12:113]
        slow-=slow.mean(-1,keepdims=True)
        slow/=np.maximum(slow.std((1,2),keepdims=True),1e-6)
        result.append(np.einsum('nct,nktl->nkcl',slow.astype('f4'),lag,optimize=True)/101)
    return np.concatenate(result).reshape(len(raw),2,684)


def covariances(raw):
    lateral,full=[],[]
    for i in range(0,len(raw),64):
        b=raw[i:i+64]
        lateral.append(spatial(b,100,0,5))
        blocks=[]
        for band in BROAD:
            x=bandpass(b,100,band)
            x-=x.mean(1,keepdims=True)
            x-=x.mean(-1,keepdims=True)
            cov=x@x.transpose(0,2,1)
            cov/=np.maximum(np.trace(cov,axis1=-2,axis2=-1)/19,1e-12)[:,None,None]
            blocks.append(cov_features(cov,FULL,'tangent'))
        full.append(np.column_stack(blocks))
    return np.vstack(lateral),np.vstack(full)


def proxy_residual(raw,hf,d,train):
    clean=raw.copy()
    for person in np.unique(d['person']):
        who=np.flatnonzero(d['person']==person)
        early=np.intersect1d(who,train)
        x=np.log1p(hf[who]).astype(float)
        # Remove slow DC power of each 5 s window. Fit only on early windows.
        x-=x.mean(-1,keepdims=True)
        a=x[np.isin(who,early)].transpose(0,2,1).reshape(-1,x.shape[1])
        b=raw[early].transpose(0,2,1).reshape(-1,19)
        beta=np.linalg.lstsq(a,b,rcond=1e-6)[0]
        clean[who]-=beta.T@x
    return clean


def logpower(raw):
    psd=abs(np.fft.rfft(raw*np.hanning(500),axis=2))**2
    freq=np.fft.rfftfreq(500,.01)
    return np.column_stack([np.log(psd[:,:,(freq>=l)&(freq<h)].mean(-1)+1e-12)
                            for l,h in BROAD])


@torch.inference_mode()
def blocks(model,name,inputs,arms,flip=False):
    """Remove all routes of an ablated branch, including inside the fused embedding."""
    out=defaultdict(list)
    music=name in MUSIC
    for start in range(0,len(inputs[0]),128):
        batch=[a[start:start+128] for a in inputs]
        band,space,time,audio,route=batch[:5]
        token=model.encoder.encode_tokens(band)
        rep=model.representation(name,*batch[:6 if music else 5])
        spectral=torch.cat([band.flatten(1),batch[5]],1) if music else band.flatten(1)
        rawtime=time.flatten(1) if music else torch.cat((time[:,1]-time[:,0],time[:,1]+time[:,0]),1)
        # AdaptationDecoder (four blocks) then ResidualAdaptationDecoder (three).
        dims=[128,640 if music else 128,64,32*time.shape[1] if music else 32,
              batch[5].shape[1] if music else 800,950,rawtime.shape[1]]
        parts=rep.split(dims,dim=1)
        if not music:
            space=space*route[:,None]
            if flip:
                space=-space
                parts=[-p if tag=='S' else p for tag,p in zip('PPSTPST',parts)]
        complete=getattr(model,'complete_spatial',False)
        if complete:
            full=batch[-1] if music else batch[-1]*route[:,None]*(-1 if flip else 1)
        if 'Pioneer' in arms:
            task='song' if music else 'attention'
            routed,_=model.encoder.moe.route(token,task)
            out['Pioneer'].append(torch.cat((token.flatten(1),routed.flatten(1)),1).cpu().numpy())
        for arm in arms:
            if arm=='Pioneer':
                continue
            masked=torch.cat([p if tag in arm else torch.zeros_like(p)
                              for tag,p in zip('PPSTPST',parts)],1)
            z=model.embeddings[model.task_for(name)](masked)
            # The selected complete_spatial checkpoint's added MLP is identically zero.
            rich=[spectral,token.flatten(1),space,rawtime,z]+([full] if complete else [])
            out[arm].append(torch.cat([p for tag,p in zip('PPSTZS' if complete else 'PPSTZ',rich,strict=True)
                                      if tag=='Z' or tag in arm],1).cpu().numpy())
    return {key:np.vstack(v) for key,v in out.items()}


def save(folder,key,x):
    assert np.isfinite(x).all(),key
    np.save(folder/(key+'.npy'),x.astype('f4'))


@torch.no_grad()
def main():
    state,data,splits,model,feat=load_model(MODEL.parent,Namespace(native_pioneer=True))
    assert state['epoch']==0 and not model.full_space[-1].weight.any() and not model.full_space[-1].bias.any()
    # Reconstruct the exact pre-native attention normalizer of load_model.
    initial=[]
    for n in NAMES:
        a=data[n]['raw'][splits[n][0]]
        initial.append(torch.cat([model.encoder.band_features(tensor(a[i:i+128])) for i in range(0,len(a),128)]))
    mean=torch.stack([b.mean((0,1)) for b in initial]).mean(0)
    std=torch.stack([((b-mean)**2).mean((0,1)) for b in initial]).mean(0).clamp_min(1e-5).sqrt()
    def bands(x):
        return torch.cat([((model.encoder.band_features(tensor(x[i:i+128]))-mean)/std).clamp(-8,8)
                          for i in range(0,len(x),128)])
    for name in ['musin','nmedt','dtu','NH','CI']:
        folder=TMP/name
        folder.mkdir(parents=True,exist_ok=True)
        d=data[name]
        ins=feat[name]
        tr,va,te=splits[name]
        raw=d['raw']
        trial,slot=d['trial'],d['slot']
        print(name,'start',flush=True)
        x=blocks(model,name,ins,ARMS+['Pioneer'])
        for k,v in x.items():
            save(folder,k,v)
        del x
        check=extract(model,name,feat)
        np.testing.assert_allclose(np.load(folder/'PTS.npy',mmap_mode='r'),check['all_branches'],atol=2e-6)
        for k in ['complete_spatial','spectral_token']:
            if k in check:
                save(folder,k,check[k])
        del check
        save(folder,'power',logpower(raw))
        if name in MUSIC:
            save(folder,'caption',torch.cat([model.describe(b) for b in ins[0].split(128)]).cpu().numpy())
        if name=='dtu':
            import json
            from unified_personal_attention import dtu_audio, SPEECH_STARTS, REPO
            meta=json.loads((REPO/'results/p16_dtu_tracking/data/metadata.json').read_text())
            _,speech=dtu_audio(meta,np.r_[SPEECH_STARTS,42])
            order={(r['subject'],r['trial']):j for j,r in enumerate(meta)}
            ids=np.array([order[p,t] for p,t in zip(d['person'],trial)])
            np.testing.assert_allclose(tracking(raw,ids,slot,speech=speech),d['timing'],atol=2e-6)
            for offset in (5,-5):
                alt=[a[te] for a in ins]
                alt[2]=tensor(tracking(raw[te],ids[te],slot[te],offset,speech))
                for k,v in blocks(model,name,alt,['PTS','T']).items():
                    save(folder,f'{k}_shift{offset}',v)
        if name in ('NH','CI'):
            np.testing.assert_allclose(bands(raw[:64]).cpu(),ins[0][:64].cpu(),atol=2e-5)
            np.testing.assert_allclose(tracking(raw,trial,slot),d['timing'],atol=2e-6)
            for offset in (5,-5):
                # Late slots never fall in the first five seconds.
                alt=[a[te] for a in ins]
                alt[2]=tensor(tracking(raw[te],trial[te],slot[te],offset))
                for k,v in blocks(model,name,alt,['PTS','T']).items():
                    save(folder,f'{k}_shift{offset}',v)
            save(folder,'PTS_flip',blocks(model,name,[a[te] for a in ins],['PTS'],flip=True)['PTS'])
        (folder/'sha').write_text(sha(MODEL))
        print(name,'done',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
