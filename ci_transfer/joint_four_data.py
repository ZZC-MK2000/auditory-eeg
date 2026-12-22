"""Five-second EEG windows in a common montage and role-independent candidate order."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy import signal

from attention_data import CHANNELS, RATE, bandpass
from evaluate import CACHE, INSTRUMENTS, REPO, montage, _make_interpolation_matrix
from instrument_encoding import LAGS
from unified_benchmark import TMP, spatial
from unified_music import acoustic_bank, locate
from unified_personal_attention import MUSIC_STARTS, SPEECH_STARTS, dtu_audio, music_listeners, speech_listeners, windows

DATA = TMP / 'joint_four_v1'
if os.environ.get('AUDITORY_EEG_MUSIN_FULL')=='1':
    DATA=TMP/'full_musin'/'joint_four_v1'


def extract(raw, rate, take, audio, lagged):
    """take contains candidate row indices, based only on the stimulus schedule."""
    resampled = signal.resample_poly(raw,100,rate,axis=-1).astype('f4')
    resampled -= resampled.mean(axis=1,keepdims=True)
    scalp = spatial(resampled,100,0,5)
    slow = bandpass(signal.resample_poly(resampled,1,4,axis=-1),25,(1,4))[:,:,12:113]
    slow -= slow.mean(-1,keepdims=True)
    slow /= np.maximum(slow.std((1,2),keepdims=True),1e-6)
    timing = np.einsum('nct,nktl->nkcl',slow.astype('f4'),lagged[take],optimize=True)/101
    return dict(raw=resampled,space=scalp.astype('f4'),timing=timing.reshape(*take.shape,-1).astype('f4'),
                audio=audio[take].astype('f4'))


def prepare_music(name):
    _,cache,manifest = locate(name)
    eeg = np.load(cache/'eeg.npy',mmap_mode='r')
    rows = np.load(cache/'targets.npz')['rows']
    clips = manifest['clips']
    songs = np.array([c['song'] for c in clips])
    catalog = [np.flatnonzero(songs==s) for s in np.unique(songs)]
    slots = np.zeros(len(songs),int)
    for indices in catalog:
        assert np.all(np.diff([clips[i]['start_s'] for i in indices])>=5)
        slots[indices] = np.arange(len(indices))
    people, clip = rows.T
    labels = np.searchsorted(np.unique(songs),songs[clip])
    take = np.array(catalog).T[slots[clip]]
    assert np.all(take[np.arange(len(rows)),labels]==clip)
    egi, standard = montage('GSN-HydroCel-128'),montage('standard_1005')
    names = manifest.get('electrode_order',[f'E{k}' for k in range(1,129)])
    projection = _make_interpolation_matrix(np.array([egi[n] for n in names]),np.array([standard[n] for n in CHANNELS])).astype('f4')
    audio, lagged = np.load(cache/'audio.npy'), acoustic_bank(manifest)
    chunks = [extract(projection @ eeg[i:i+48],200,take[i:i+48],audio,lagged) for i in range(0,len(rows),48)]
    return chunks,dict(person=np.array(manifest['subjects'])[people],trial=labels,label=labels,slot=slots[clip],
                       pulse=np.array([c['pulse_proxy'] for c in clips])[clip],route=np.ones(len(rows)))


def prepare_attention(name):
    chunks, meta = [], []
    if name=='dtu':
        entries = json.loads((REPO/'results/p16_dtu_tracking/data/metadata.json').read_text())
        starts = SPEECH_STARTS
        embeddings,_ = dtu_audio(entries,np.r_[starts,starts[-1]+5])
        people = speech_listeners()
    else:
        starts = MUSIC_STARTS
        embeddings = np.stack([[np.load(CACHE/f'{inst}_{k+1:02}.npz')['embeddings'][starts//5]
                                for inst in INSTRUMENTS] for k in range(16)])
        people = music_listeners(name)
    for p in people:
        selected = ([i for i,r in enumerate(entries) if r['subject']==p.name] if name=='dtu' else p.trials)
        audio = embeddings[selected,:,:len(starts)].transpose(0,2,1,3).reshape(-1,512)
        flux = windows(p.flux,starts,RATE).reshape(-1,4,125)
        lags = flux[:,:,np.arange(12,113)[:,None]-LAGS].transpose(0,2,3,1).reshape(-1,101,36)
        lags -= lags.mean(1,keepdims=True)
        raw = windows(p.eeg,starts,p.sample_rate).reshape(-1,19,5*p.sample_rate)
        take = np.arange(len(raw)*2).reshape(-1,2)
        chunks.extend(extract(raw[i:i+48],p.sample_rate,take[i:i+48],audio,lags) for i in range(0,len(raw),48))
        meta.append(dict(person=np.repeat(p.name,len(raw)),trial=np.repeat(p.trials,len(starts)),
                         label=np.repeat(p.labels,len(starts)),slot=np.tile(np.arange(len(starts)),len(p.labels)),
                         pulse=np.zeros(len(raw)),route=np.repeat(p.route,len(starts))))
    return chunks,{k:np.concatenate([m[k] for m in meta]) for k in meta[0]}


def prepare(name):
    chunks,meta = prepare_music(name) if name in ('musin','nmedt') else prepare_attention(name)
    DATA.mkdir(parents=True,exist_ok=True)
    path=DATA/f'{name}.npz'
    temporary=path.with_suffix('.partial.npz')
    np.savez(temporary,**meta,**{k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]})
    temporary.replace(path)
    print(name,len(meta['label']),'windows',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('datasets',nargs='+')
    for name in parser.parse_args().datasets:
        prepare(name)
