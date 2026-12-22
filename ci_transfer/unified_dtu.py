"""DTU speaker identity, with candidate order independent of attention."""
import json
from dataclasses import replace

import numpy as np
import soundfile as sf
import torch
from scipy.io import loadmat
from scipy import signal

from attention_data import CHANNELS, bandpass, load_dtu
from evaluate import DEVICE, CLAP_ID, REPO, mapping, models, save_features
from instrument_attacks import attacks
from instrument_encoding import AttentionHypotheses, Structure, write_csv
from instrument_spatial import fit
from linear_attention import SHIFT, LinearTask, fit as fit_linear
from unified_benchmark import TMP, spatial, weights

ROOT = REPO/'raw/DTU'


@torch.inference_mode()
def prepare(meta):
    dest = TMP/'dtu.npz'
    if dest.exists():
        return np.load(dest)
    from transformers import ClapProcessor, ClapModel
    path = REPO/'models/hf/hub/models--laion--clap-htsat-unfused/snapshots'/CLAP_ID
    clap = ClapModel.from_pretrained(path, local_files_only=True).to(DEVICE).eval()
    processor = ClapProcessor.from_pretrained(path, local_files_only=True)
    features, audio = {}, {}
    pairs = [sorted((item['attended'], item['unattended'])) for item in meta]
    for name in sorted(set(sum(pairs, []))):
        wav = ROOT/'AUDIO'/name
        features[name] = attacks(wav, 50)[4:]
        wave, rate = sf.read(wav, always_2d=True, dtype='float32')
        wave = signal.resample_poly(wave.mean(1), 48000, rate)
        clips = wave[2*48000:47*48000].reshape(9, -1)
        batch = processor(audio=list(clips), sampling_rate=48000, return_tensors='pt', padding=True).to(DEVICE)
        audio[name] = torch.nn.functional.normalize(clap.get_audio_features(**batch).pooler_output).cpu().numpy()
    model = models()['trained']
    spatial_rows, semantic = [], []
    for sid in range(1, 19):
        person = f'S{sid}'
        d = loadmat(ROOT/f'DATA_preproc/{person}_data_preproc.mat', squeeze_me=True, struct_as_record=False)['data']
        channels = [str(v).upper() for v in d.dim.chan.eeg[0]]
        included, project = mapping(channels)
        indices = [channels.index(v) for v in included]
        scalp = np.stack(d.eeg).transpose(0, 2, 1)
        spatial_rows.extend(spatial(scalp[:, [channels.index(v) for v in CHANNELS]], 64, 2, 40))
        for trial, raw in enumerate(scalp):
            i = len(semantic)
            assert meta[i]['subject']==person and meta[i]['trial']==trial
            y = signal.resample_poly(bandpass(raw[indices], 64, (.75, 30)), 25, 8, axis=-1)
            y = np.clip(project @ y[:,400:8400], -200, 200)
            y -= y.mean(0)
            x = torch.from_numpy(y.reshape(128,8,1000).transpose(1,0,2).astype('f4')).to(DEVICE)
            embedding = model(model.band_features(x), task='song')[2].cpu().numpy()
            contrast = audio[pairs[i][1]]-audio[pairs[i][0]]
            semantic.append([np.sum(embedding*contrast[j:j+8])/8 for j in (0,1)])
        print('Prepared DTU',person,flush=True)
    save_features(dest, spatial=np.array(spatial_rows), semantic=np.array(semantic),
                  flux=np.array([[features[k] for k in pair] for pair in pairs],dtype='f4'))
    return np.load(dest)


def run():
    data = load_dtu()
    meta = json.loads((REPO/'results/p16_dtu_tracking/data/metadata.json').read_text())
    cache = prepare(meta)
    space, semantic, flux = [cache[k] for k in ('spatial','semantic','flux')]
    data.labels = np.array([int(item['attended'] > item['unattended']) for item in meta])
    flipped = data.labels.astype(bool)
    data.audio[flipped] = data.audio[flipped, ::-1]
    baseline = LinearTask(data)
    y = 2*data.labels-1
    # Keep only sufficient statistics. Prediction statistics contain no target labels.
    moments, actual, shifted = [], [], []
    for idx in np.array_split(np.arange(len(meta)), 36):
        local = replace(data, eeg=bandpass(data.eeg[idx],25,(1,4)).astype('f4'),
                        labels=data.labels[idx], trials=data.trials[idx])
        task = AttentionHypotheses(local, Structure(bands=4,instrument=True), acoustic=flux[idx])
        moments.append((task.xx,task.xy,task.yy))
        for shift, values in ((0,actual),(SHIFT,shifted)):
            common, diff = task.designs[shift]
            dt = diff[:,0].transpose(0,2,1)/diff.shape[-2]
            values.append((dt @ task.eeg[:,0], dt @ common[:,0]))
    def join(chunks):
        return tuple(np.concatenate(parts) for parts in zip(*chunks))
    moments, actual, shifted = map(join,(moments,actual,shifted))

    def score(train,test,control=False):
        a,b,p = task.fit(tuple(v[train].mean(0,dtype=float) for v in moments))
        w,m,c = fit(space[train],y[train],len(train))
        s = (space[test]-m) @ w + c
        def combine(stat,j):
            xy,xx = stat
            t = ((xy[test]-xx[test] @ a)*(b @ p)).sum(axis=(1,2))
            return np.column_stack((t,s,semantic[test,j]))
        return (combine(actual,0),combine(shifted,1)) if control else combine(actual,0)

    folds = data.groups % 4
    people = np.array([int(s[1:]) for s in data.people])
    rows = []
    for person in range(1,19):
        for fold in range(4):
            train = np.flatnonzero((people!=person)&(folds!=fold))
            test = np.flatnonzero((people==person)&(folds==fold))
            oof = []
            for k,g in enumerate(np.unique(folds[train])):
                valid = train[(people[train]%3==k)&(folds[train]==g)]
                inner = train[(people[train]%3!=k)&(folds[train]!=g)]
                oof.append(score(inner,valid)*y[valid,None])
            true, null = score(train,test,True)
            outputs = {arm:(true @ w,null @ w) for arm,w in weights(np.vstack(oof)).items()}
            model = fit_linear('ridge',baseline.moments.average(train),.1)
            outputs['envelope_ridge'] = [np.diff(baseline.score(test,model,shift=s),axis=-1).ravel()
                                         for s in (0,SHIFT)]
            for arm,(z,n) in outputs.items():
                for i,m,u in zip(test,z*y[test],n*y[test]):
                    rows.append(dict(person=data.people[i],trial=data.trials[i],fold=fold,label=data.labels[i],
                                     variant=arm,correct=float(m>0)+.5*(m==0),shifted_correct=float(u>0)+.5*(u==0)))
        print('Held out DTU',person,flush=True)
    write_csv('dtu_predictions.csv',rows)
